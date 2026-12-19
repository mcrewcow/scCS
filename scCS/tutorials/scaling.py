"""Full, in-memory synthetic workloads and reporting for tutorial 12."""

from __future__ import annotations

from dataclasses import dataclass
import gc
import json
import os
from pathlib import Path
import platform
import sys
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

import scCS


def _memory():
    """Read available and total bytes. Support systems without Linux procfs."""
    if hasattr(os, "sysconf") and "SC_AVPHYS_PAGES" in os.sysconf_names:
        page_size = os.sysconf("SC_PAGE_SIZE")
        return os.sysconf("SC_AVPHYS_PAGES") * page_size, os.sysconf("SC_PHYS_PAGES") * page_size
    import psutil

    memory = psutil.virtual_memory()
    return memory.available, memory.total


def _rss_gb():
    statm = Path("/proc/self/statm")
    if statm.is_file():
        return int(statm.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e9
    import psutil

    return psutil.Process().memory_info().rss / 1e9


def metric_transform_bytes(n_cells, n_fates):
    # selected probabilities, normalized affinities, an entropy temporary,
    # seven cellwise vectors, a validity mask, and temporary-allocation headroom.
    return int(
        1.15
        * (
            3 * n_cells * n_fates * np.dtype(np.float32).itemsize
            + 7 * n_cells * np.dtype(np.float32).itemsize
            + n_cells * np.dtype(bool).itemsize
        )
    )


def graph_solve_bytes(n_cells, degree, n_outcomes):
    n_edges = int(n_cells) * int(degree)
    csr = (
        n_edges * np.dtype(np.float64).itemsize
        + n_edges * np.dtype(np.int32).itemsize
        + (n_cells + 1) * np.dtype(np.int64).itemsize
    )
    # probability, next iterate, anchors/boundary, unresolved, and overhead
    state = (
        3 * n_cells * n_outcomes * np.dtype(np.float64).itemsize
        + 5 * n_cells * np.dtype(np.float64).itemsize
    )
    # canonicalization and sparse products can temporarily duplicate storage.
    return int(2.2 * csr + 1.4 * state)


def build_benchmark_transition(n_cells, degree, n_outcomes):
    """Build a well-conditioned complete CSR benchmark graph.

    Every transient state has one local forward edge and one edge to each
    outcome anchor. Additional degree slots, when requested, are local forward
    edges. This is a performance graph, not a biological trajectory model.
    """
    if degree < n_outcomes + 1:
        raise ValueError("degree must be at least n_outcomes + 1.")

    row = np.arange(n_cells, dtype=np.int64)
    indices_2d = np.empty((n_cells, degree), dtype=np.int32)
    indices_2d[:, 0] = ((row + 1) % n_cells).astype(np.int32)
    for outcome in range(n_outcomes):
        indices_2d[:, outcome + 1] = np.int32(outcome)
    for column in range(n_outcomes + 1, degree):
        indices_2d[:, column] = ((row + column) % n_cells).astype(np.int32)

    # Anchor rows remain self-loops in the source matrix.
    for outcome in range(n_outcomes):
        indices_2d[outcome, :] = np.int32(outcome)

    indices = indices_2d.ravel()
    indptr = np.arange(
        0,
        n_cells * degree + 1,
        degree,
        dtype=np.int64,
    )
    data = np.full(n_cells * degree, 1.0 / degree, dtype=np.float64)
    return sparse.csr_matrix((data, indices, indptr), shape=(n_cells, n_cells))


def build_anchor_matrix(n_cells, n_outcomes):
    anchors = np.zeros((n_cells, n_outcomes), dtype=bool)
    for outcome in range(n_outcomes):
        anchors[outcome, outcome] = True
    return anchors


def add_loglog_extrapolation(table, value_column, targets):
    measured = table[
        table["status"].eq("MEASURED") & table[value_column].notna() & table["n_cells"].gt(0)
    ]
    output = pd.DataFrame({"n_cells": targets})
    output["predicted"] = np.nan
    if len(measured) >= 2:
        coefficient = np.polyfit(
            np.log10(measured["n_cells"].to_numpy(float)),
            np.log10(measured[value_column].to_numpy(float)),
            deg=1,
        )
        output["predicted"] = 10 ** np.polyval(
            coefficient,
            np.log10(output["n_cells"].to_numpy(float)),
        )
        output["scaling_exponent"] = coefficient[0]
    return output


def _metric_transform(n_cells, n_fates, seed, min_reach):
    """Generate probabilities and compute all metrics in one vectorized pass."""
    rng = np.random.default_rng(seed)

    selected_probability = rng.random(
        (n_cells, n_fates),
        dtype=np.float32,
    )
    target_reach = rng.random(n_cells, dtype=np.float32)
    row_sum = selected_probability.sum(axis=1, dtype=np.float32)
    selected_probability *= (target_reach / np.maximum(row_sum, np.finfo(np.float32).tiny))[:, None]

    reach = selected_probability.sum(axis=1, dtype=np.float32)
    defined = reach >= min_reach
    affinity = np.full_like(selected_probability, np.nan)
    np.divide(
        selected_probability,
        reach[:, None],
        out=affinity,
        where=defined[:, None],
    )
    entropy_terms = affinity * np.log(
        np.maximum(affinity, np.finfo(np.float32).tiny),
        dtype=np.float32,
    )
    entropy = -entropy_terms.sum(axis=1, dtype=np.float32) / np.log(n_fates)
    specificity = np.clip(1.0 - entropy, 0.0, 1.0)
    resolved_commitment = np.where(defined, reach * specificity, 0.0)
    unresolved = 1.0 - reach

    stop = time.perf_counter()
    end_rss = _rss_gb()
    checksum = float(
        reach.mean() + np.nanmean(specificity) + resolved_commitment.mean() + unresolved.mean()
    )
    return (
        {
            "min_reach": min_reach,
            "n_defined_affinity": int(defined.sum()),
            "n_undefined_affinity": int((~defined).sum()),
            "checksum": checksum,
        },
        stop,
        end_rss,
    )


def _graph_solve(n_cells, degree, n_outcomes, horizon):
    """Build the entire graph and solve with an explicit convergence check."""

    transition_matrix = build_benchmark_transition(
        n_cells,
        degree,
        n_outcomes,
    )
    anchor_matrix = build_anchor_matrix(n_cells, n_outcomes)
    solution = scCS.solve_discounted_outcomes(
        transition_matrix,
        anchor_matrix,
        tuple(f"fate_{index + 1}" for index in range(n_outcomes)),
        effective_horizon=horizon,
        solver="iterative",
        tolerance=1e-6,
        max_iter=500,
    )

    if not solution.converged:
        raise RuntimeError(f"DFFP solver did not converge; residual={solution.residual:g}")

    stop = time.perf_counter()
    end_rss = _rss_gb()
    return (
        {
            "solver_iterations": solution.iterations,
            "solver_converged": solution.converged,
            "solver_residual": solution.residual,
            "checksum": float(solution.probability.mean() + solution.unresolved_probability.mean()),
        },
        stop,
        end_rss,
    )


@dataclass
class Benchmark:
    """Configuration for the two numerical workloads in tutorial 12.

    The standard profile adds a smaller degree-30 comparison. The extended and
    exact profiles report that separate ladder as unrequested. The exact
    profile requires a successful 200M full graph solve.
    """

    profile: str = "standard"
    n_fates: int = 4
    graph_degree: int = 4
    n_outcomes: int = 3
    horizon: int = 64
    min_reach: float = 1e-6
    seed: int = 20260714
    memory_fraction: float | None = None

    def __post_init__(self):
        if self.profile not in {"standard", "extended", "exact_200m"}:
            raise ValueError("Choose 'standard', 'extended' or 'exact_200m'.")
        if self.memory_fraction is None:
            self.memory_fraction = 0.97 if self.profile == "exact_200m" else 0.80
        if not 0 <= self.memory_fraction <= 1:
            raise ValueError("The memory fraction must be between zero and one.")
        self.targets = [10_000, 100_000, 1_000_000]
        self.dense_targets = [100_000, 250_000]
        if self.profile != "standard":
            self.targets.extend([10_000_000, 50_000_000, 100_000_000, 200_000_000])
            self.dense_targets.extend([500_000, 1_000_000])
        if self.profile == "exact_200m":
            self.targets = [200_000_000]
        available, total = _memory()
        self.hardware = {
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "processor": platform.processor(),
            "logical_cpus": os.cpu_count(),
            "total_memory_gb": total / 1e9,
            "available_memory_gb_at_start": available / 1e9,
            "scCS": scCS.__version__,
            "no_chunking": True,
            "scalability_profile": self.profile,
        }

    def estimates(self):
        """Estimate allocations for both graph degrees and the metric transform."""
        return pd.DataFrame(
            [
                {
                    "n_cells": n,
                    "metric_transform_estimated_gb": metric_transform_bytes(n, self.n_fates) / 1e9,
                    f"graph_solve_degree_{self.graph_degree}_estimated_gb": graph_solve_bytes(
                        n, self.graph_degree, self.n_outcomes
                    )
                    / 1e9,
                    "graph_degree_30_estimated_gb": graph_solve_bytes(n, 30, self.n_outcomes) / 1e9,
                }
                for n in self.targets
            ]
        )

    def _measure(self, n, *, degree=None, requested=True, required=False):
        graph = degree is not None
        estimate = (
            graph_solve_bytes(n, degree, self.n_outcomes)
            if graph
            else metric_transform_bytes(n, self.n_fates)
        )
        row = {
            "n_cells": int(n),
            "workload": "full_DFFP_graph_solve" if graph else "cellwise_DFFP_metrics",
            "status": "NOT_REQUESTED",
            "elapsed_seconds": np.nan,
            "cells_per_second": np.nan,
            "rss_before_gb": np.nan,
            "rss_after_gb": np.nan,
            "estimated_gb": estimate / 1e9,
            "checksum": np.nan,
        }
        if graph:
            row.update(
                degree=degree,
                n_outcomes=self.n_outcomes,
                solver_iterations=np.nan,
                solver_converged=False,
                solver_residual=np.nan,
            )
        if not requested:
            return row
        available, _ = _memory()
        if estimate > self.memory_fraction * available:
            if required:
                raise MemoryError(
                    f"The complete {n:,}-cell solve requires an estimated "
                    f"{estimate / 1e9:.1f} GB with {available / 1e9:.1f} GB available."
                )
            row.update(
                status="SKIPPED_INSUFFICIENT_MEMORY",
                rss_before_gb=_rss_gb(),
                rss_after_gb=_rss_gb(),
            )
            return row

        row["rss_before_gb"] = _rss_gb()
        try:
            start = time.perf_counter()
            if graph:
                details, stop, rss = _graph_solve(n, degree, self.n_outcomes, self.horizon)
            else:
                seed = self.seed + int(np.log10(n))
                details, stop, rss = _metric_transform(n, self.n_fates, seed, self.min_reach)
            elapsed = stop - start
            row.update(
                details,
                status="MEASURED",
                elapsed_seconds=elapsed,
                cells_per_second=n / elapsed,
                rss_after_gb=rss,
            )
        except Exception as exc:
            if required:
                raise RuntimeError("The exact 200M full graph solve did not complete.") from exc
            row.update(status="FAILED", error=f"{type(exc).__name__}: {exc}")
        finally:
            gc.collect()
        return row

    def run_metrics(self):
        """Measure generation of selected probabilities and the cellwise transform."""
        return pd.DataFrame([self._measure(n) for n in self.targets])

    def run_graph(self):
        """Measure full graph construction and propagation at the selected degree."""
        return pd.DataFrame(
            [
                self._measure(n, degree=self.graph_degree, required=self.profile == "exact_200m")
                for n in self.targets
            ]
        )

    def run_degree30(self):
        """Measure the separate degree-30 ladder under the standard profile."""
        return pd.DataFrame(
            [
                self._measure(n, degree=30, requested=self.profile == "standard")
                for n in self.dense_targets
            ]
        )

    def plot(self, metric_results, graph_results):
        """Return the runtime and memory figure, fitting only measured rows."""
        memory_estimates = self.estimates()
        fig, (runtime, memory) = plt.subplots(1, 2, figsize=(14, 5.2))
        for table, label in (
            (metric_results, "Cellwise DFFP metrics"),
            (graph_results, "Full DFFP graph solve"),
        ):
            measured = table.loc[table["status"].eq("MEASURED")]
            if measured.empty:
                continue
            (line,) = runtime.plot(
                measured["n_cells"],
                measured["elapsed_seconds"],
                marker="o",
                linewidth=2,
                label=f"{label}, measured",
            )
            prediction = add_loglog_extrapolation(table, "elapsed_seconds", self.targets)
            if prediction["predicted"].notna().any():
                runtime.plot(
                    prediction["n_cells"],
                    prediction["predicted"],
                    linestyle="--",
                    color=line.get_color(),
                    label=f"{label}, log–log fit",
                )
        if runtime.lines:
            runtime.set(xscale="log", yscale="log")
            runtime.legend(frameon=False)
        else:
            runtime.text(0.5, 0.5, "No completed measurements", ha="center", va="center")
        runtime.set(xlabel="Cells", ylabel="Elapsed seconds", title="Measured runtime")

        for column, label in (
            ("metric_transform_estimated_gb", "Cellwise DFFP metrics"),
            (
                f"graph_solve_degree_{self.graph_degree}_estimated_gb",
                f"Full DFFP solve, degree {self.graph_degree}",
            ),
            ("graph_degree_30_estimated_gb", "Full DFFP solve, degree 30"),
        ):
            memory.plot(
                memory_estimates["n_cells"], memory_estimates[column], marker="o", label=label
            )
        memory.axhline(
            self.hardware["total_memory_gb"],
            linestyle="--",
            linewidth=1.5,
            label="Host total memory",
        )
        memory.set(
            xlabel="Cells",
            ylabel="Estimated GB",
            title="Analytic full-problem memory",
            xscale="log",
            yscale="log",
        )
        memory.legend(frameon=False)
        fig.tight_layout()
        return fig

    def export(self, output_dir, metric_results, graph_results, degree30_results):
        """Save the two primary workloads, separate comparison and provenance."""
        directory = Path(output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        tables = {
            "metric_transform_results": metric_results,
            "graph_solve_results": graph_results,
            "graph_solve_degree30_results": degree30_results,
            "analytic_memory_estimates": self.estimates(),
            "all_scalability_results": pd.concat(
                [metric_results, graph_results], ignore_index=True
            ),
            "status_200m": status_200m(metric_results, graph_results),
        }
        for name, table in tables.items():
            table.to_csv(directory / f"{name}.csv", index=False)
        provenance = {
            **self.hardware,
            "target_cells": self.targets,
            "n_fates_metric_transform": self.n_fates,
            "graph_degree": self.graph_degree,
            "realistic_graph_degree": 30,
            "realistic_target_cells": self.dense_targets,
            "graph_outcomes": self.n_outcomes,
            "effective_horizon": self.horizon,
            "memory_safety_fraction": self.memory_fraction,
            "scientific_scoring_chunked": False,
            "plotting_subsampling_used": False,
            "seed": self.seed,
            "min_reach": self.min_reach,
            "metric_dtype": "float32",
            "graph_dtype": "float64",
            "solver": "iterative",
            "tolerance": 1e-6,
            "max_iter": 500,
        }
        (directory / "scalability_provenance.json").write_text(json.dumps(provenance, indent=2))


def status_200m(metric_results, graph_results):
    """Always report one status per primary workload, even in the standard profile."""
    rows = []
    for table, workload in zip(
        [metric_results, graph_results], ["cellwise_DFFP_metrics", "full_DFFP_graph_solve"]
    ):
        matches = table.loc[table["n_cells"].eq(200_000_000)]
        row = dict(
            workload=workload,
            n_cells=200_000_000,
            status="NOT_REQUESTED",
            elapsed_seconds=np.nan,
            estimated_gb=np.nan,
        )
        if not matches.empty:
            row.update(matches.iloc[0][list(row)].to_dict())
        rows.append(row)
    return pd.DataFrame(rows)
