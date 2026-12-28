"""Descriptive summaries and independent first-hit checks for AML and LARRY."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

from .practical import refit_pair


def summary(pair, results):
    """Align roots to the pooled result and separate the defined and all-root means."""
    pooled = pair.result
    rows = []
    for condition, result in results.items():
        locations = pd.Index(pooled.cell_ids).get_indexer(result.cell_ids)
        assert (locations >= 0).all()
        defined = pooled.affinity_defined[locations]
        row = {
            "condition": condition,
            "n_root_cells": len(locations),
            "n_defined_CFA": int(defined.sum()),
            "defined_fraction": float(defined.mean()),
            "DFR": float(pooled.discounted_fate_reach[locations].mean()),
            "UFP": float(pooled.unresolved_probability[locations].mean()),
            "SOF": float(pooled.signed_progression[locations].mean()),
        }
        for j, fate in enumerate(pooled.fate_names):
            row["CFA_" + fate] = (
                float(pooled.conditional_fate_affinity[locations[defined], j].mean())
                if defined.any()
                else np.nan
            )
        rows.append(row)
    return pd.DataFrame(rows)


def plot_summary(summary, fates):
    """Show affinity beside all-root reach and coverage."""
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    summary.set_index("condition")[["CFA_" + f for f in fates]].plot.bar(ax=axes[0], ylim=(0, 1))
    summary.set_index("condition")[["DFR", "UFP"]].plot.bar(ax=axes[1], ylim=(0, 1))
    summary.set_index("condition")[["defined_fraction"]].plot.bar(ax=axes[2], ylim=(0, 1))
    axes[0].set_title("Root CFA among defined cells")
    axes[1].set_title("Root discounted reach and unresolved mass")
    axes[2].set_title("Defined-affinity coverage")
    for axis in axes:
        axis.tick_params(axis="x", rotation=0)
    fig.tight_layout()
    plt.show()


def scope_summary(pair, results, ordering, options):
    """Compare the pooled fit with a within-day fit on the same velocity field."""
    rows = []
    for scope in ["pooled", "condition"]:
        if scope == "condition":
            _, results = refit_pair(pair, ordering, scope=scope, options=options, min_cells=5)
        for name, r in results.items():
            rows.append(
                dict(
                    scope=scope,
                    condition=name,
                    DFR=r.commitment_strength.mean(),
                    UFP=r.unresolved_probability.mean(),
                    defined_fraction=r.affinity_defined.mean(),
                )
            )
    return pd.DataFrame(rows)


def outcomes(adata, results, ordering):
    """Export one row per root and compute per-metric means and finite counts."""
    cell_tables = []
    for condition, result in results.items():
        table = pd.DataFrame(
            {
                "condition": condition,
                "cell_id": result.cell_ids,
                "ordering": adata.obs.loc[result.cell_ids, ordering].to_numpy(),
                "DFR": result.commitment_strength,
                "UFP": result.unresolved_probability,
                "conditional_entropy": result.directional_entropy,
                "conditional_specificity": result.directional_specificity,
                "reach_supported_specificity": result.specific_commitment,
                "SOF": result.progression_velocity,
                "path_coverage": result.transition_coverage,
            }
        )
        for j, fate in enumerate(result.fate_names):
            table["CFA_" + fate] = result.directional_affinity[:, j]
            table["contribution_" + fate] = result.commitment_contribution[:, j]
        cell_tables.append(table)
    cell_table = pd.concat(cell_tables, ignore_index=True)
    metric_columns = [c for c in cell_table if c not in ["condition", "cell_id", "ordering"]]
    outcomes = cell_table.groupby("condition", observed=True)[metric_columns].agg(["mean", "count"])
    return cell_table, outcomes


def plot_composition(cell_table, results, fates):
    """Compare conditional preferences with reach-weighted contributions and flux."""
    means = cell_table.groupby("condition", observed=True).mean(numeric_only=True).reindex(results)
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    means[["contribution_" + f for f in fates]].rename(
        columns={"contribution_" + f: f for f in fates}
    ).plot.bar(ax=axes[0])
    axes[0].set_title("Mean root fate contributions (descriptive)")
    axes[0].set_ylabel("Discounted contribution")
    for axis, columns, title in [
        (axes[1], ["CFA_" + f for f in fates], "Mean defined-root CFA"),
        (axes[2], ["contribution_" + f for f in fates], "Mean root fate contributions"),
    ]:
        values = means[columns].to_numpy()
        image = axis.imshow(values, vmin=0, vmax=1, cmap="viridis", aspect="auto")
        axis.set(
            xticks=np.arange(len(fates)),
            xticklabels=fates,
            yticks=np.arange(len(means)),
            yticklabels=means.index,
            title=title,
        )
        for row in range(len(means)):
            for column in range(len(fates)):
                value = values[row, column]
                axis.text(
                    column,
                    row,
                    f"{value:.3f}" if np.isfinite(value) else "undefined",
                    ha="center",
                    va="center",
                    color="white" if value < 0.5 else "black",
                )
        fig.colorbar(image, ax=axis, fraction=0.05)
    fig.tight_layout()
    plt.show()

    fig = plt.figure(figsize=(11, 4.5))
    radar = fig.add_subplot(121, projection="polar")
    hist = fig.add_subplot(122)
    angles = np.linspace(0, 2 * np.pi, len(fates), endpoint=False)
    for condition in results:
        values = means.loc[condition, ["contribution_" + f for f in fates]].to_numpy(float)
        if values.sum() > 0:
            values /= values.sum()
            radar.plot(
                np.r_[angles, angles[0]], np.r_[values, values[0]], marker="o", label=condition
            )
        values = cell_table.loc[cell_table.condition.eq(condition), "SOF"]
        hist.hist(values[np.isfinite(values)], bins=25, density=True, alpha=0.4, label=condition)
    radar.set_xticks(angles, fates)
    radar.set_ylim(0, 1)
    radar.set_title("Reach-weighted fate composition")
    radar.legend(loc="lower center", bbox_to_anchor=(0.5, -0.25))
    hist.axvline(0, color="0.5", linestyle="--")
    hist.set(
        xlabel="Signed Ordering Flux",
        ylabel="Cell density",
        title="Root progression distribution (descriptive)",
    )
    hist.legend()
    fig.tight_layout()
    plt.show()


def plot_trends(trends, ordering, conditions, fate):
    """Plot descriptive trends, keeping empty bins undefined."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for condition in conditions:
        curve = trends.loc[condition]
        for axis, metric in zip(axes, ["CFA_" + fate, "DFR", "SOF"]):
            axis.plot(
                curve[("ordering", "mean")], curve[(metric, "mean")], marker="o", label=condition
            )
            axis.set(xlabel=ordering, ylabel=metric, title="Observed-cell trend")
    for axis in axes:
        axis.legend()
    fig.tight_layout()
    plt.show()


def inference_audit(pair, results):
    """Verify that the two unreplicated designs cannot produce treatment p-values."""
    try:
        pair.compare_conditions(results, metric="future_fate_reach", verbose=False)
    except ValueError as error:
        print("Formal inference is unavailable for this design:", error)
        if "replicate" not in str(error).lower():
            raise
    else:
        raise AssertionError("This descriptive design must not produce a treatment p-value.")
    inference_audit = pd.DataFrame(
        [
            {
                "analysis": name,
                "status": "not estimable for this experimental design",
                "reason": "one patient per condition"
                if pair.replicate_obs_key
                else "no independent-replicate metadata",
            }
            for name in [
                "replicate permutation test",
                "biological-replicate bootstrap",
                "replicate mixed model",
            ]
        ]
    )
    return inference_audit


def discounted_hits(matrix, endpoints, discount):
    """Iterate the discounted walk with fixed one-hot absorbing boundaries."""
    values = endpoints.astype(float)
    transient = ~endpoints.any(axis=1)
    for _ in range(4000):
        updated = discount * (matrix @ values)
        updated[~transient] = endpoints[~transient]
        if np.max(np.abs(updated - values)) < 1e-14:
            return updated
        values = updated
    raise RuntimeError("Independent discounted-walk calculation did not converge.")


def endpoint_check(adata, cell_table, scope_summary, ordering, root):
    """Verify late-anchor scores independently, then use all annotated destinations."""
    model = adata.uns["sccs_v08"]["future_fate"]
    fates = list(model["fate_names"])
    days = adata.obs["condition"].astype(str).to_numpy()
    labels = adata.obs["clusters"].astype(str).to_numpy()
    order = adata.obs[ordering].to_numpy()
    late = np.zeros((adata.n_obs, len(fates)), dtype=bool)
    for j, fate in enumerate(fates):
        candidates = np.flatnonzero(labels == fate)
        values = order[candidates]
        chosen = candidates[values >= np.quantile(values, model["anchor_quantile"])]
        minimum = min(int(model["min_anchor_cells"]), len(candidates))
        if len(chosen) < minimum:
            # Independently rank by latest ordering, then ascending cell ID.
            chosen = sorted(candidates, key=lambda i: (-float(order[i]), str(adata.obs_names[i])))
            chosen = np.asarray(chosen[:minimum])
        assert set(adata.obs_names[chosen]) == set(model["anchor_cell_ids"][fate])
        late[chosen, j] = True

    graph = adata.obsp["T_velocity"].astype(float).tocoo()
    assert np.isfinite(graph.data).all() and (graph.data >= 0).all()
    np.testing.assert_allclose(np.asarray(graph.sum(axis=1)).ravel(), 1, atol=1e-6, rtol=0)
    all_labelled = np.column_stack([labels == fate for fate in fates])
    diagnostics = []
    for scope in ["pooled", "condition"]:
        keep = (
            np.ones(graph.nnz, dtype=bool)
            if scope == "pooled"
            else days[graph.row] == days[graph.col]
        )
        matrix = sparse.csr_matrix(
            (graph.data[keep], (graph.row[keep], graph.col[keep])), shape=graph.shape
        )
        totals = np.asarray(matrix.sum(axis=1)).ravel()
        empty = totals <= 1e-12
        matrix = sparse.diags(1 / np.where(empty, 1, totals)) @ matrix + sparse.diags(
            empty.astype(float)
        )
        for definition, endpoints in [
            ("late anchors", late),
            ("any annotated fate cell", all_labelled),
        ]:
            hits = discounted_hits(matrix, endpoints, float(model["gamma"]))
            reach = hits.sum(axis=1)
            defined = reach >= model["min_reach"]
            cfa = np.full_like(hits, np.nan)
            cfa[defined] = hits[defined] / reach[defined, None]
            for day in sorted(set(days)):
                roots = (labels == root) & (days == day)
                covered = roots & defined
                if definition == "late anchors":
                    target = scope_summary.set_index(["scope", "condition"]).loc[(scope, day)]
                    np.testing.assert_allclose(
                        [reach[roots].mean(), 1 - reach[roots].mean(), defined[roots].mean()],
                        target[["DFR", "UFP", "defined_fraction"]].to_numpy(float),
                        atol=1e-9,
                        rtol=0,
                    )
                    if scope == "pooled":
                        csv_rows = cell_table.set_index("cell_id").loc[adata.obs_names[roots]]
                        np.testing.assert_allclose(
                            hits[roots],
                            csv_rows[["contribution_" + f for f in fates]],
                            atol=1e-9,
                            rtol=0,
                        )
                        np.testing.assert_allclose(
                            cfa[roots],
                            csv_rows[["CFA_" + f for f in fates]],
                            atol=1e-8,
                            rtol=0,
                            equal_nan=True,
                        )
                diagnostics.append(
                    {
                        "graph": scope,
                        "endpoint definition": definition,
                        "day": day,
                        **{
                            f + " endpoints": int(endpoints[days == day, j].sum())
                            for j, f in enumerate(fates)
                        },
                        "roots": int(roots.sum()),
                        "defined roots": int(covered.sum()),
                        "mean DFR": reach[roots].mean(),
                        "mean monocytic CFA among defined": cfa[covered, 0].mean()
                        if covered.any()
                        else np.nan,
                    }
                )
    return pd.DataFrame(diagnostics)
