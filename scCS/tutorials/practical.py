"""Shared diagnostics and sensitivity analyses for the four practical PairScorer cases."""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import scCS
from .practical_inputs import environment


def phase_portraits(adata):
    """Show two velocity genes chosen only by fit likelihood."""
    import scvelo as scv

    genes = adata.var.loc[adata.var.velocity_genes].nlargest(2, "fit_likelihood").index.tolist()
    if genes:
        scv.pl.velocity(adata, var_names=genes, ncols=2, show=False)
        plt.show()


def check_design(pair, ordering):
    """Allow the expected low replication in AML/LARRY only, retaining all warnings."""
    report = pair.preflight(ordering_metric=ordering, check_velocity=True)
    report.display()
    design = {f"condition_{name}_replicates" for name in pair.conditions}
    errors = [d.message for d in report.errors if d.code not in design]
    if errors:
        raise ValueError("Structural preflight failure. " + " ".join(errors))
    if report.errors:
        print("Insufficient replication. Only descriptive scores are available.")
    return report


def contrast(cells, arms, fates, *, unit="cell", separator=" "):
    """Second arm minus first, preserving undefined library means with equal weighting."""
    if unit not in {"cell", "library"}:
        raise ValueError("Choose cell or library as the unit.")
    affinities = ["CFA" + separator + f for f in fates]
    contributions = ["contribution" + separator + f for f in fates]
    comp = cells.copy()
    comp["defined fraction"] = comp[affinities].notna().all(axis=1)
    metrics = ["DFR", "UFP", "defined fraction"] + contributions + affinities
    if unit == "library":
        libraries = comp.groupby(["condition", "library"], observed=True)[metrics].mean()
        means = libraries.groupby(level="condition").agg(lambda x: x.mean(skipna=False))
    else:
        means = comp.groupby("condition", observed=True)[metrics].mean()
    effect = means.reindex(arms).T
    effect["change"] = effect[arms[1]] - effect[arms[0]]
    np.testing.assert_allclose(
        effect.loc[contributions, "change"].sum(), effect.loc["DFR", "change"], atol=1e-9
    )
    counts = comp.groupby("condition", observed=True)["defined fraction"].agg(["size", "sum"])
    return counts.reindex(arms).rename(columns={"size": "roots", "sum": "defined roots"}), effect


def plot_contrast(effect):
    """Display changes in reach, endpoint contributions, and conditional affinities."""
    panel = effect.drop(index=["UFP", "defined fraction"])["change"]
    ax = panel.plot.barh(figsize=(7, 3.6), color=np.where(panel >= 0, "#287867", "#af6035"))
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(effect.columns[1] + " minus " + effect.columns[0] + " (score units)")
    plt.tight_layout()
    plt.show()


def refit_pair(pair, ordering, *, scope="pooled", options=None, min_cells=1, state=None):
    """Fit a separate scorer to the same velocity graph without replacing the primary fit.

    Omitting the future-fate options requests an instantaneous display fit.
    """
    other = scCS.PairScorer(
        pair.adata,
        root=pair.root,
        branches=pair.branches,
        obs_key=state or pair.obs_key,
        condition_obs_key=pair.condition_obs_key,
        condition_order=pair.conditions,
        replicate_obs_key=pair.replicate_obs_key,
    )
    other.build_embedding(ordering_metric=ordering, cache_subset=False, verbose=False)
    other.fit(
        transition_matrix=pair.adata.obsp["T_velocity"],
        transition_scope=scope,
        scoring_mode="instantaneous" if options is None else "future_fate",
        future_fate_options=options,
        verbose=False,
    )
    results = other.score_all_conditions(
        population="root",
        min_cells=min_cells,
        min_replicates=1,
        write_to_adata=False,
        verbose=False,
    )
    return other, results


def root_table(pair, results):
    """Check and collect the root scores for the chromaffin and B-cell examples."""
    frames = []
    for condition, r in results.items():
        assert list(r.fate_names) == pair.branches
        t = pair.adata.obs.loc[r.cell_ids, ["library", pair.obs_key]].copy()
        assert t[pair.obs_key].eq(pair.root).all()
        t["condition"] = condition
        t["defined"] = r.affinity_defined
        t["DFR"] = r.commitment_strength
        t["UFP"] = r.unresolved_probability
        t["coverage"] = r.transition_coverage
        for j, fate in enumerate(r.fate_names):
            t["CFA " + fate] = r.directional_affinity[:, j]
            t["contribution " + fate] = r.commitment_contribution[:, j]
        finite = r.affinity_defined
        assert np.isnan(r.directional_affinity[~finite]).all()
        np.testing.assert_allclose(r.directional_affinity[finite].sum(axis=1), 1)
        np.testing.assert_allclose(r.commitment_contribution.sum(axis=1), t.DFR, atol=1e-9)
        np.testing.assert_allclose(t.DFR + t.UFP, 1, atol=1e-9)
        frames.append(t)
    cells = pd.concat(frames)
    assert set(cells.index) == set(pair.adata.obs_names[pair.adata.obs[pair.obs_key].eq(pair.root)])
    return cells


def summarize(frame, keys):
    """Retain all roots for reach and only defined roots for CFA."""
    grouped = frame.groupby(keys, observed=True)
    metrics = ["defined", "DFR", "UFP", "coverage"]
    for prefix in ("CFA ", "contribution "):
        metrics.extend(c for c in frame if c.startswith(prefix))
    out = grouped[metrics].mean()
    out.insert(0, "defined_roots", grouped.defined.sum())
    out.insert(0, "roots", grouped.size())
    return out


def anchor_sensitivity(pair, options, *, scopes, quantiles):
    """Count pooled anchors and contrast graph restrictions under the same ordering."""
    checks, anchors = [], []
    for scope in scopes:
        for q in quantiles:
            scorer, res = refit_pair(
                pair, "ordering", scope=scope, options=dict(options, anchor_quantile=q)
            )
            summ = summarize(root_table(scorer, res), ["condition"])
            checks.append(summ.assign(scope=scope, anchor_quantile=q).reset_index())
            if scope == "pooled":
                for j, fate in enumerate(scorer.result.outcome_names):
                    ids = pair.adata.obs_names[scorer.result.outcome_anchor_mask[:, j]]
                    for cond in pair.conditions:
                        names = pair.adata.obs_names[pair.adata.obs.condition.eq(cond)]
                        anchors.append((q, fate, cond, len(names.intersection(ids))))
    return (
        pd.DataFrame(anchors, columns=["quantile", "endpoint", "condition", "anchors"]),
        pd.concat(checks, ignore_index=True),
    )


def strict_plasma(pair, options):
    """Score the nested, stricter plasma-like RNA definition on the original graph."""
    obs = pair.adata.obs
    obs["strict_state"] = obs.state.astype(str)
    obs.loc[obs.state.eq("Plasma-like") & ~obs.strict_plasma.eq(True), "strict_state"] = "Other B"
    strict, res = refit_pair(pair, "ordering", options=options, state="strict_state")
    check = summarize(root_table(strict, res), ["condition"]).reindex(pair.conditions)
    check["strict_plasma_candidates"] = (
        obs.strict_plasma.eq(True).groupby(obs.condition, observed=True).sum()
    )
    return check[
        [
            "roots",
            "defined_roots",
            "strict_plasma_candidates",
            "DFR",
            "CFA Plasma-like",
            "contribution Plasma-like",
        ]
    ]


def export_fit(pair, out, *, ordering=None):
    """Save scored data and QC separately from the unscored velocity input."""
    a = pair.adata
    pair.result.write_to_adata(a)
    genes = a.var.filter(regex=r"^fit_|^velocity_genes$")
    if ordering is None:
        name, versions = "fitted.h5ad", "versions.json"
        genes.to_csv(out / "gene_fits.csv")
    else:
        name, versions = "pair_scorer_velocity_analysis.h5ad", "execution_environment.json"
        genes.to_csv(out / "dynamical_gene_fits.csv")
        a.obs[["condition", "source_state", "latent_time", "velocity_pseudotime"]].to_csv(
            out / "dynamical_time_qc.csv"
        )
        a.obs[
            ["condition", "source_state", "velocity_length", "velocity_confidence", ordering]
        ].to_csv(out / "velocity_and_ordering_qc.csv")
    a.write_h5ad(out / name, compression="gzip")
    (out / versions).write_text(json.dumps(environment(), indent=2), encoding="utf-8")
    print(f"Saved scores and QC tables in tutorial_outputs/{out.name}/")
