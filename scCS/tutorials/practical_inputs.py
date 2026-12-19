"""Rebuild or load pre-scoring inputs for practical PairScorer tutorials.

The prepared files store measured-data velocity fits, the transition matrix
and original input QC. Supervised scoring is performed in the notebooks.
"""

from io import StringIO
import json
from importlib.metadata import version
from pathlib import Path
import platform
from tempfile import TemporaryDirectory

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

import scCS
from .validation import checkout_root

_CASES = {
    "aml": ("aml_pair_velocity", {"day0", "day2"}),
    "larry": ("larry_pair_velocity", {"day2", "day4"}),
    "chromaffin": ("chromaffin", {"E12.5-E14.5", "E16.5"}),
    "bcell": ("bcell", {"WT", "CAG-sHBs"}),
}
_SEED = 19


def _blood_counts(case, data, info):
    from benchmarks.validation.data import load_aml
    from benchmarks.validation.velocity_inputs import (
        audit_counts,
        load_larry_counts,
        write_verified_loom,
    )

    audit = info["audit"]
    if case == "aml":
        raw = load_aml(data, n_genes=2000)
        composition = pd.crosstab(raw.obs.cell_type, raw.obs["sample"])
        audit["source_composition"] = composition.to_csv()
        labels = {
            "Blasts and Immature Eryth": "Root",
            "Monocytes": "Monocytic",
            "Early Erythroids": "Erythroid",
            "Mature Erythroids": "Erythroid",
            "Macrophages": "Outside",
        }
        keep = raw.obs.cell_type.isin(labels) & raw.obs["sample"].isin(["day0", "day2"])
        raw = raw[keep].copy()
        raw.obs["source_state"] = raw.obs.cell_type.astype(str)
        raw.obs["condition"] = raw.obs["sample"].astype(str)
        raw.obs["clusters"] = raw.obs.cell_type.map(labels).astype(str)
        name = "aml_day0_day2_counts_g2000.loom"
    else:
        raw, composition, manifest = load_larry_counts(
            data, max_per_stratum=600, n_genes=2000, seed=_SEED
        )
        info["count_provenance"] = json.dumps(manifest, indent=2)
        audit["full_eligible_composition"] = composition.to_csv()
        raw.obs["clusters"] = raw.obs.source_state.map(
            {"Undifferentiated": "Root", "Monocyte": "Monocytic", "Neutrophil": "Neutrophil"}
        ).fillna("Outside")
        name = "larry_LSK_day2_day4_cap600_g2000_seed19.loom"
    path = write_verified_loom(raw, data / name)
    counts = ad.read_loom(path, obs_names="CellID", var_names="Gene", sparse=True)
    audit["count_audit"] = audit_counts(counts).to_csv(index=False)
    return counts


def _geo_counts(case, data, info):
    from benchmarks.validation.real_pair_cases import (
        HELD_OUT,
        chromaffin_metadata,
        load_case,
        model_genes,
    )

    raw, inventory, full = load_case(case, data)
    if int(inventory.eligible.sum()) != len(full) or int(inventory.modeled.sum()) != raw.n_obs:
        raise ValueError("Input inventory does not match the selected cells.")
    audit = info["audit"]
    audit["input_inventory"] = inventory.to_csv(index=False)
    audit["modeled_cell_metadata"] = raw.obs.to_csv()
    for name, table in [("eligible", full), ("modeled", raw.obs)]:
        audit[name + "_state_counts"] = pd.crosstab(
            [table.condition, table.library], table.state
        ).to_csv()
    if case == "chromaffin":
        meta = chromaffin_metadata(data)
        audit["annotations"] = pd.crosstab([meta.location, meta.devtime], meta.annot).to_csv()
    else:
        full["broad_plasma"] = full.state.eq("Plasma-like")
        full["pre_plasma"] = full.state.eq("Pre-plasma-like")
        full["depth_bin"] = pd.qcut(full.spliced_depth, 4, duplicates="drop")
        proxies = ["broad_plasma", "strict_plasma", "pre_plasma"]
        for group, cols, key in [
            ("library", ["spliced_depth", *proxies], "proxy_rates"),
            ("depth_bin", proxies, "depth_check"),
            ("state", HELD_OUT, "held_out_detection"),
        ]:
            grouped = full.groupby(["condition", group], observed=True)
            rates = grouped[cols].mean()
            rates.insert(0, "cells", grouped.size())
            audit[key] = rates.to_csv()
    return model_genes(raw, n_genes=1500)


def _fit_velocity(adata, case):
    import scanpy as sc
    import scvelo as scv

    blood = case in ("aml", "larry")
    scv.pp.filter_genes(adata, min_shared_counts=10)
    scv.pp.normalize_per_cell(adata)
    sc.pp.log1p(adata)
    sc.pp.pca(adata, n_comps=30, random_state=_SEED)
    sc.pp.neighbors(adata, n_neighbors=30, n_pcs=30, random_state=_SEED)
    sc.tl.umap(adata, random_state=_SEED)
    scv.pp.moments(adata, n_neighbors=None, n_pcs=None)
    options = {} if blood else {"n_top_genes": 250}
    scv.tl.recover_dynamics(adata, max_iter=20, n_jobs=1, show_progress_bar=False, **options)
    scv.tl.velocity(adata, mode="dynamical")
    scv.tl.velocity_graph(adata, n_jobs=1, show_progress_bar=False)
    scv.tl.velocity_confidence(adata)
    if blood:
        scv.tl.terminal_states(adata)
        early = "day0" if case == "aml" else "day2"
        adata.obs["early_root_hint"] = (
            adata.obs.clusters.eq("Root") & adata.obs.condition.eq(early)
        ).astype(float)
        scv.tl.latent_time(adata, root_key="early_root_hint", end_key="end_points")
        scv.tl.velocity_pseudotime(adata, root_key="early_root_hint")
    elif case == "bcell":
        # Equal library weights when choosing the activated B root nearest the centroid.
        pcs = adata.obsm["X_pca"][:, :30]
        roots = np.flatnonzero(adata.obs.state.eq("Activated B"))
        libraries = adata.obs.library.iloc[roots]
        centers = [
            pcs[roots[libraries.eq(k).to_numpy()]].mean(0)
            for k in sorted(adata.obs.library.unique())
        ]
        start = roots[np.argmin(((pcs[roots] - np.mean(centers, axis=0)) ** 2).sum(axis=1))]
        scv.tl.velocity_pseudotime(adata, root_key=str(adata.obs_names[start]))
    adata.obsp["T_velocity"] = scCS.get_scvelo_transition_matrix(adata)


def _check_fit(adata, case):
    info = adata.uns.get("tutorial_input", {})
    if info.get("case") != case or info.get("schema") != 1:
        raise ValueError(f"Expected the prepared {case} input. Use refit=True to rebuild it.")
    if not adata.obs_names.is_unique or set(adata.obs.condition) != _CASES[case][1]:
        raise ValueError("Unexpected conditions or duplicate cell IDs.")
    if not {"spliced", "unspliced", "velocity"}.issubset(adata.layers):
        raise ValueError("The prepared fit is missing splicing or velocity layers.")
    if case != "aml":
        key = "CytoTRACE" if case == "chromaffin" else "velocity_pseudotime"
        if not np.isfinite(adata.obs[key]).all():
            raise ValueError(f"Incomplete {key} ordering. Inspect the fitted input.")
    fit = adata.var.velocity_genes.to_numpy(bool)
    if not fit.any() or not np.isfinite(adata.layers["velocity"][:, fit]).all():
        raise ValueError("Missing or nonfinite velocity estimates in the fitted gene panel.")
    graph = sparse.csr_matrix(adata.obsp["T_velocity"])
    if not np.isfinite(graph.data).all() or (graph.data < 0).any():
        raise ValueError("Expected finite nonnegative velocity transition weights.")
    np.testing.assert_allclose(np.asarray(graph.sum(axis=1)).ravel(), 1, atol=1e-6, rtol=0)


def environment():
    """Record the current environment separately from the original kinetic fit."""
    libs = ["scCS-py", "scanpy", "scvelo", "anndata", "numpy", "pandas", "scipy", "h5py", "numba"]
    return {"python": platform.python_version(), "packages": {p: version(p) for p in libs}}


def load_velocity(case, *, refit=False):
    """Read an unscored tutorial fit or build it from the public inputs on first use.

    Pass refit=True after changing the preprocessing recipe. Rebuilding requires
    the benchmarks directory of the source checkout and the tutorial dependencies.
    No new scores or modifications are written to the input on subsequent loads.
    """
    if case not in _CASES:
        raise ValueError(f"Select a case from {list(_CASES)}.")
    data = checkout_root() / "data"
    path = data / "practical" / f"{case}.h5ad"
    if path.is_file() and not refit:
        adata = ad.read_h5ad(path)
        _check_fit(adata, case)
        return adata

    np.random.seed(_SEED)
    info = {"schema": 1, "case": case, "audit": {}}
    info["fit_environment"] = json.dumps(
        dict(environment(), seed=_SEED, velocity_mode="dynamical", recover_dynamics_max_iter=20),
        indent=2,
    )
    if case in ("aml", "larry"):
        adata = _blood_counts(case, data / "validation", info)
    else:
        adata = _geo_counts(case, data / "scored_cases", info)
    _fit_velocity(adata, case)
    adata.uns["tutorial_input"] = info
    _check_fit(adata, case)
    path.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / path.name
        adata.write_h5ad(temp, compression="gzip")
        temp.replace(path)
    return adata


def input_tables(adata):
    """Export the input audit and return the case output directory and QC tables."""
    info = adata.uns["tutorial_input"]
    out = checkout_root() / "tutorial_outputs" / _CASES[info["case"]][0]
    out.mkdir(parents=True, exist_ok=True)
    tables = {}
    for key, csv in info["audit"].items():
        if not key.isidentifier():
            raise ValueError("Invalid QC table name.")
        (out / f"{key}.csv").write_text(csv, encoding="utf-8")
        tables[key] = pd.read_csv(StringIO(csv))
    for key in ["fit_environment", "count_provenance"]:
        if key in info:
            (out / f"{key}.json").write_text(info[key], encoding="utf-8")
    return out, tables


def marker_score(adata, genes):
    """Average expression across available markers after per-gene standardization."""
    present = [gene for gene in genes if gene in adata.var_names]
    if not present:
        raise ValueError("Required maturation markers are absent.")
    x = adata[:, present].X
    x = x.toarray() if sparse.issparse(x) else np.asarray(x)
    return ((x - x.mean(0)) / (x.std(0) + 1e-8)).mean(1)
