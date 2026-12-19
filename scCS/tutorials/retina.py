"""Clark embryonic retina inputs and library-level summaries for tutorial 25.

The reference input is the GRCm39 precursor analysis from scCS v1.0.1.
Library and stage definitions here refer to that particular study.
"""

from __future__ import annotations

import hashlib
from importlib.metadata import version
from itertools import combinations
import os
from pathlib import Path
import shutil
from urllib.parse import unquote
from urllib.request import urlopen
from uuid import uuid4

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

import scCS
from scCS.inference import holm_adjust, two_group_permutation_test
from scCS.population import summarize_commitment

FITTED_FILE = "Clark_retina_velocity_fitted.h5ad"
FITTED_URL = "https://github.com/mcrewcow/scCS/releases/download/v1.0.1/" + FITTED_FILE
FITTED_SHA256 = "48f1e97df013eef153881937a43297bf4c26246f21e8c911c0564754f0bdb992"
AGES = ["E12", "E14", "E16", "E18"]
LIB_AGE = {
    "E12": "E12",
    "E14_rep1": "E14",
    "E14_rep2": "E14",
    "E16": "E16",
    "E18_rep2": "E18",
    "E18_rep3": "E18",
}


def data_directory(directory=None):
    """Use a supplied directory, SCCS_CLARK_DIR or ~/scCS-data/clark-retina."""
    if directory is None:
        directory = os.environ.get("SCCS_CLARK_DIR", "~/scCS-data/clark-retina")
    return Path(directory).expanduser()


def _verify(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    if digest.hexdigest() != FITTED_SHA256:
        raise ValueError(
            f"SHA-256 mismatch for {path}. Use the complete Clark v1.0.1 checkpoint. "
            "Move an existing file before retrying, or read your own refit with anndata."
        )


def load(directory=None, *, download=False, compact=True):
    """Read the verified 1.27 GB fitted input, fetching it only when requested and absent.

    An existing file is always verified and never automatically replaced.
    A partial transfer cannot leave a truncated checkpoint at the final path.
    By default leave fit_tau, fit_tau_ and velocity_u on disk. Pass compact=False
    to include those additional kinetic arrays in memory and in the scored export.
    """
    path = data_directory(directory) / FITTED_FILE
    if path.exists():
        _verify(path)
    elif not download:
        raise FileNotFoundError(f"Place {FITTED_FILE} in {path.parent} or use download=True.")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{uuid4().hex}.part")
        try:
            with urlopen(FITTED_URL, timeout=120) as source, tmp.open("xb") as target:
                shutil.copyfileobj(source, target, length=1024 * 1024)
            _verify(tmp)
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
    if not compact:
        return ad.read_h5ad(path)
    # The verified release has no raw group. Retain every cell, feature and
    # graph exactly, without decompressing three unused cell-by-gene arrays.
    import h5py
    from anndata.io import read_elem

    with h5py.File(path, "r") as f:
        keys = ("X", "obs", "var", "obsm", "varm", "obsp", "varp", "uns")
        fields = {k: read_elem(f[k]) for k in keys if k in f}
        layers = {
            k: read_elem(v)
            for k, v in f["layers"].items()
            if k not in {"fit_tau", "fit_tau_", "velocity_u"}
        }
    return ad.AnnData(**fields, layers=layers)


def save_versions(directory):
    """Record the environment used to produce the tables and figures."""
    names = ("scvelo", "scanpy", "anndata", "pandas", "numpy", "scipy")
    versions = {"scCS-py": scCS.__version__, **{key: version(key) for key in names}}
    pd.Series(versions).to_csv(Path(directory) / "analysis_versions.csv", header=["version"])


def _safe_write(obj, path):
    tmp = path.with_name(f".{path.stem}.{uuid4().hex}.h5ad")
    try:
        obj.write_h5ad(tmp, compression="lzf")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def refit(directory=None, *, n_hvg=1200, n_fit=150, n_neighbors=30, n_jobs=1, seed=19):
    """Refit from the annotated GRCm39 velocity-ready object, separate from the release.

    Save the result under Clark_retina_velocity_refitted.h5ad and return it.
    The velocity-ready input must include the original eligibility flags,
    spliced and unspliced counts, scVI coordinates and retinal annotations.
    """
    import scanpy as sc
    import scvelo as scv

    out = data_directory(directory)
    path = out / "Clark_retina_annotated_velocity_ready.h5ad"
    if not path.is_file():
        raise FileNotFoundError(f"Refitting requires the annotated input {path}.")
    np.random.seed(seed)
    ready = ad.read_h5ad(path, backed="r")
    try:
        rows = np.flatnonzero(ready.obs["velocity_eligible"].to_numpy())
        cols = np.flatnonzero(ready.var["velocity_feature"].to_numpy())
        # Slice sparse layers before constructing the smaller working object.
        S = ready.layers["spliced"][rows][:, cols].astype(np.float32).tocsr()
        U = ready.layers["unspliced"][rows][:, cols].astype(np.float32).tocsr()
        v = ad.AnnData(
            X=S + U,
            layers={"spliced": S, "unspliced": U},
            obs=ready.obs.iloc[rows].copy(),
            var=ready.var.iloc[cols].copy(),
            obsm={k: np.asarray(ready.obsm[k])[rows].copy() for k in ["X_scVI", "X_umap"]},
        )
        del S, U
    finally:
        ready.file.close()
        del ready
    scv.pp.filter_genes(v, min_shared_counts=20)
    for layer in ["spliced", "unspliced"]:
        sc.pp.normalize_total(v, target_sum=1e4, layer=layer)
    sc.pp.normalize_total(v, target_sum=1e4)
    sc.pp.log1p(v)
    if v.n_vars > n_hvg:
        sc.pp.highly_variable_genes(v, flavor="seurat", n_top_genes=n_hvg)
        sentinels = ["Atoh7", "Neurog2", "Pou4f2", "Isl1", "Otx2", "Crx", "Foxn4", "Ptf1a"]
        keep = v.var["highly_variable"] | v.var["velocity_gene_symbol"].isin(sentinels)
        v = v[:, keep].copy()
    sc.pp.neighbors(v, use_rep="X_scVI", n_neighbors=n_neighbors, random_state=seed)
    scv.pp.moments(v, n_neighbors=None, n_pcs=None)
    scv.tl.recover_dynamics(
        v, n_top_genes=n_fit, max_iter=20, n_jobs=n_jobs, show_progress_bar=False
    )
    scv.tl.velocity(v, mode="dynamical")
    scv.tl.velocity_graph(v, n_jobs=n_jobs, show_progress_bar=False)
    scv.tl.velocity_confidence(v)
    scv.tl.velocity_pseudotime(v)
    scv.tl.velocity_embedding(v, basis="umap")
    T = scCS.get_scvelo_transition_matrix(v).tocsr()
    if T.shape != (v.n_obs, v.n_obs) or not np.isfinite(T.data).all() or (T.data < 0).any():
        raise ValueError("Velocity transition matrix has invalid values or shape.")
    sums = np.asarray(T.sum(axis=1)).ravel()
    np.testing.assert_allclose(sums[sums > 0], 1, atol=1e-5)
    if (T - sparse.diags(T.diagonal())).count_nonzero() == 0:
        raise ValueError("The graph has no directed transitions between distinct cells.")
    print(f"{np.count_nonzero(sums == 0)} empty transition rows before scCS normalization.")
    v.obsp["T_sccs_velocity"] = T
    _safe_write(v, out / "Clark_retina_velocity_refitted.h5ad")
    return v


def compute_ordering(v):
    """Compute missing latent time and its accompanying velocity pseudotime.

    scVelo makes an internal copy during pseudotime estimation. Give it the
    fitted time columns and graphs it uses, without duplicating unrelated layers.
    Both ordering columns are written back, just as in the full-object call.
    """
    import scvelo as scv

    if not {"root_cells", "end_points"}.issubset(v.obs):
        scv.tl.terminal_states(v, vkey="velocity")
    if "latent_time" in v.obs:
        return

    # scVelo 0.3.4 also drops genes with missing fitted times.
    keep = ~np.isnan(v.layers["fit_t"].sum(axis=0))
    timing = ad.AnnData(
        X=v.X[:, keep],
        obs=v.obs.copy(),
        var=v.var.loc[keep].copy(),
        layers={"fit_t": v.layers["fit_t"][:, keep]},
        obsp={k: v.obsp[k] for k in ["connectivities", "distances"]},
        uns={k: v.uns[k] for k in ["neighbors", "velocity_graph", "velocity_graph_neg"]},
    )
    scv.tl.latent_time(timing, vkey="velocity", root_key="root_cells", end_key="end_points")
    for key in ["velocity_pseudotime", "latent_time"]:
        v.obs[key] = timing.obs[key]


def check_preflight(model, report):
    """Allow one-library stages for descriptive scoring only."""
    obs = model.adata.obs
    expected = {
        f"condition_{age}_replicates"
        for age in model.conditions
        if obs.loc[obs["timepoint"].eq(age), "sample"].nunique() == 1
    }
    errors = [d.message for d in report.errors if d.code not in expected or d.value != 1]
    if errors:
        raise ValueError(" | ".join(errors))


def score_roots(model):
    """Compute descriptive summaries only when every active age contains roots."""
    result = model.result
    ids = result.cell_ids[result.root_mask]
    observed = model.adata.obs.loc[ids, "timepoint"]
    if not set(model.conditions).issubset(observed):
        return None
    return model.score_all_conditions(
        population="root", min_cells=1, min_replicates=1, write_to_adata=False, verbose=False
    )


def root_table(model):
    """Return one row per root cell and fate, preserving undefined affinities."""
    r = model.result
    mask = np.asarray(r.root_mask, dtype=bool)
    ids = pd.Index(r.cell_ids[mask])
    meta = model.adata.obs.loc[ids]
    defined = r.affinity_defined[mask]
    frames = []
    for j, fate in enumerate(r.fate_names):
        frames.append(
            pd.DataFrame(
                {
                    "cell_id": ids,
                    "sample": meta["sample"].astype(str).to_numpy(),
                    "timepoint": meta["timepoint"].astype(str).to_numpy(),
                    "fate": fate,
                    "defined": defined,
                    "DFR": r.future_fate_reach[mask],
                    "contribution": r.future_fate_contribution[mask, j],
                    "CFA": np.where(defined, r.future_fate_affinity[mask, j], np.nan),
                    "specificity": np.where(defined, r.future_fate_specificity[mask], np.nan),
                    "resolved_commitment": r.reach_supported_specificity[mask],
                    "transition_coverage": r.selected_path_coverage[mask],
                    "entropy": np.where(defined, r.future_fate_entropy[mask], np.nan),
                    "unresolved": r.unresolved_probability[mask],
                    "signed_flux": r.signed_ordering_flux[mask],
                    "status": np.asarray(r.status)[mask],
                    "ordering": meta["velocity_pseudotime"].to_numpy(),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


METRICS = [
    "DFR",
    "contribution",
    "CFA",
    "specificity",
    "resolved_commitment",
    "defined_fraction",
    "transition_coverage",
    "entropy",
    "unresolved",
    "signed_flux",
]


def library_scores(cell_scores, support, fates):
    """Keep all six expected libraries, including missing root or endpoint groups."""
    keys = ["scope", "sample", "fate"]
    grid = pd.MultiIndex.from_product([["pooled", "within_age"], list(LIB_AGE), fates], names=keys)
    per_lib = (
        cell_scores.groupby(keys, observed=True)
        .agg(
            n_root=("cell_id", "size"),
            n_defined=("defined", "sum"),
            DFR=("DFR", "mean"),
            contribution=("contribution", "mean"),
            CFA=("CFA", "mean"),
            specificity=("specificity", "mean"),
            resolved_commitment=("resolved_commitment", "mean"),
            entropy=("entropy", "mean"),
            unresolved=("unresolved", "mean"),
            signed_flux=("signed_flux", "mean"),
            transition_coverage=("transition_coverage", "mean"),
        )
        .reindex(grid)
        .reset_index()
    )
    for k in ["n_root", "n_defined"]:
        per_lib[k] = per_lib[k].fillna(0).astype(int)
    per_lib["defined_fraction"] = per_lib.n_defined.div(per_lib.n_root.replace(0, np.nan))
    per_lib["timepoint"] = per_lib["sample"].map(LIB_AGE)
    per_lib["n_endpoint_in_library"] = [
        support.at[s, f] for s, f in zip(per_lib["sample"], per_lib.fate)
    ]
    return per_lib


def age_summary(per_lib):
    """Average expected libraries equally, leaving incomplete outcomes undefined."""
    group = per_lib.groupby(["scope", "timepoint", "fate"], observed=True)
    age = group[METRICS].agg(lambda x: x.mean(skipna=False))
    age["n_libraries"] = group.size()
    age["n_roots"] = group.n_root.sum()
    age["n_defined"] = group.n_defined.sum()
    age["n_endpoint"] = group.n_endpoint_in_library.sum()
    return age


def age_differences(age):
    """Evaluate all later-minus-earlier differences on the original age grid."""
    contrasts = []
    for earlier, later in combinations(AGES, 2):
        change = (
            age.xs(later, level="timepoint")[METRICS] - age.xs(earlier, level="timepoint")[METRICS]
        )
        contrasts.append(change.reset_index().assign(earlier=earlier, later=later))
    return pd.concat(contrasts, ignore_index=True)


def population_summary(pooled_cells, fates):
    """Calculate population mass and its balance across branches for each age."""
    population_rows = []
    for t in AGES:
        part = pooled_cells.loc[pooled_cells.timepoint.eq(t)]
        row = {
            "timepoint": t,
            "n_roots": part.cell_id.nunique(),
            "total_future_fate_mass": np.nan,
            "population_balance_entropy": np.nan,
        }
        if not part.empty:
            matrix = part.pivot(index="cell_id", columns="fate", values="contribution")[fates]
            pop = summarize_commitment(matrix.to_numpy())
            row.update(
                total_future_fate_mass=pop.total_mass,
                population_balance_entropy=pop.population_balance_entropy,
            )
        population_rows.append(row)
    return pd.DataFrame(population_rows).set_index("timepoint")


METRIC_COLUMNS = {
    "future_fate_affinity": "CFA",
    "future_fate_contribution": "contribution",
    "future_fate_reach": "DFR",
    "future_fate_specificity": "specificity",
    "reach_supported_specificity": "resolved_commitment",
    "future_fate_entropy": "entropy",
    "signed_progression": "signed_flux",
    "selected_path_coverage": "transition_coverage",
}


def ineligible_reason(pooled_lib, stages, column, fate):
    """Report singleton ages and undefined library outcomes before inference."""
    selected = pooled_lib.loc[pooled_lib.fate.eq(fate) & pooled_lib.timepoint.isin(stages)]
    sizes = selected.groupby("timepoint").size().reindex(stages, fill_value=0)
    issues = [f"{t} has {n} library" for t, n in sizes.items() if n < 2]
    missing = selected.loc[~np.isfinite(selected[column]), "sample"].tolist()
    if missing:
        issues.append(f"{column} undefined in {', '.join(missing)}")
    return " | ".join(issues)


def pairwise_affinity(pooled_lib, stage, fates, *, seed=19):
    """Compare library CFA for each age pair and adjust only eligible tests by Holm."""
    effects_rows = []
    for a, b in combinations(AGES, 2):
        for fate in fates:
            subset = pooled_lib.loc[pooled_lib.fate.eq(fate) & pooled_lib.timepoint.isin([a, b])]
            reason = ineligible_reason(pooled_lib, [a, b], "CFA", fate)
            row = {
                "condition_a": a,
                "condition_b": b,
                "fate": fate,
                "effect_b_minus_a": stage.at[(b, fate), "CFA"] - stage.at[(a, fate), "CFA"],
                "n_a": subset.timepoint.eq(a).sum(),
                "n_b": subset.timepoint.eq(b).sum(),
                "pvalue": np.nan,
                "minimum_attainable_pvalue": np.nan,
                "status": reason or "eligible",
            }
            if not reason:
                test = two_group_permutation_test(
                    subset.CFA, subset.timepoint, a, b, random_state=seed
                )
                row.update(
                    pvalue=test.pvalue,
                    minimum_attainable_pvalue=test.minimum_attainable_pvalue,
                    status=test.method,
                )
            effects_rows.append(row)
    effects = pd.DataFrame(effects_rows)
    effects["pvalue_adj"] = np.nan
    tested = effects.pvalue.notna()
    if tested.any():
        effects.loc[tested, "pvalue_adj"] = holm_adjust(effects.loc[tested, "pvalue"])
    return effects


def scope_sensitivity(per_lib, rep_cells, fates):
    """Compute library and age summaries for the third, within-library graph."""
    scope_metrics = ["contribution", "CFA", "DFR", "signed_flux", "transition_coverage"]
    rep_lib = (
        rep_cells.groupby(["sample", "fate"])[scope_metrics]
        .mean()
        .reindex(pd.MultiIndex.from_product([list(LIB_AGE), fates], names=["sample", "fate"]))
        .reset_index()
    )
    rep_lib = rep_lib.assign(scope="within_library", timepoint=rep_lib["sample"].map(LIB_AGE))
    scope_lib = pd.concat(
        [per_lib[["scope", "sample", "timepoint", "fate", *scope_metrics]], rep_lib],
        ignore_index=True,
    )

    scope_age = scope_lib.groupby(["scope", "timepoint", "fate"])[scope_metrics].agg(
        lambda a: a.mean(skipna=False)
    )
    return scope_lib, scope_age


def marker_table(v, programs):
    """Identify unambiguous marker features and retain reasons for omissions."""
    marker_rows = []
    for program, symbols in programs.items():
        for symbol in symbols:
            matches = v.var_names[v.var["velocity_gene_symbol"].eq(symbol)].tolist()
            marker_rows.append(
                {
                    "program": program,
                    "symbol": symbol,
                    "feature_ids": "|".join(matches),
                    "status": "plotted"
                    if len(matches) == 1
                    else ("absent" if not matches else "ambiguous"),
                }
            )
    return pd.DataFrame(marker_rows)


def _hdf_keys(mapping):
    # HDF5 interprets slashes in dictionary keys as group separators.
    return {
        key.replace("%", "%25").replace("/", "%2F"): _hdf_keys(value)
        if isinstance(value, dict)
        else value
        for key, value in mapping.items()
    }


def save_scored(pooled_model, directory, *, horizon):
    """Export the pooled model, including escaped HDF5 keys, and check its identity."""
    import h5py
    from anndata.io import read_elem

    v = pooled_model.adata
    fates = list(pooled_model.result.fate_names)
    pooled_model.result.write_to_adata(v, metadata_key="sccs_retina", compact_metadata=True)
    v.uns["sccs_retina"] = _hdf_keys(v.uns["sccs_retina"])
    v.uns["retina_analysis"] = {
        "root": pooled_model.root,
        "fates": fates,
        "ages": list(AGES),
        "scope": "pooled",
        "effective_horizon": horizon,
        "metadata_keys": "percent-escaped / and %",
    }
    scored_path = Path(directory) / "Clark_retina_MultiScorer_scored.h5ad"
    _safe_write(v, scored_path)
    # Reading the entire backed object would reload several GB of kinetic layers.
    with h5py.File(scored_path, "r") as saved:
        obs = read_elem(saved["obs"])
        metadata = read_elem(saved["uns/sccs_retina"])
        anchors = metadata["future_fate"]["anchor_state_indices"]
        if (
            not obs.index.equals(v.obs_names)
            or len(read_elem(saved["var"])) != v.n_vars
            or list(metadata["fate_names"]) != fates
            or saved["obsm/sccs_future_fate_affinity"].shape != (v.n_obs, len(fates))
            or {unquote(key) for key in anchors} != set(fates)
        ):
            raise ValueError("The saved cell order, feature count or fate metadata changed.")
    return scored_path
