"""Synthetic sample labels and controlled effects for tutorials 03–06 only."""

import numpy as np
import pandas as pd

from ..future_fate import canonicalize_transition_matrix
from ..single import SingleScorer
from ..transitions import get_scvelo_transition_matrix


def _stratified_labels(annotations, ordering, conditions, replicates, seed):
    """Assign each shuffled state × ordering stratum cyclically to technical samples."""
    ordering = pd.to_numeric(ordering, errors="coerce")
    if not np.isfinite(ordering).all():
        raise ValueError("Simulation requires a finite ordering for every cell.")
    strata = pd.Series(index=annotations.index, dtype=object)
    for label, ids in annotations.groupby(annotations).groups.items():
        values = ordering.loc[ids]
        bins = min(5, values.nunique())
        groups = (
            "0"
            if bins == 1
            else pd.qcut(
                values.rank(method="first"), q=bins, labels=False, duplicates="drop"
            ).astype(str)
        )
        strata.loc[ids] = label + "::" + groups

    samples = [(c, f"{c}_R{i + 1}") for c in conditions for i in range(replicates)]
    assigned = pd.DataFrame(index=annotations.index, columns=["condition", "sample_id"])
    rng = np.random.default_rng(seed)
    for ids in strata.groupby(strata, sort=True).groups.values():
        ids = np.array(ids, dtype=object, copy=True)
        rng.shuffle(ids)
        assigned.loc[ids, :] = [samples[i % len(samples)] for i in range(len(ids))]
    assigned["condition"] = pd.Categorical(assigned["condition"], conditions, ordered=True)
    assigned["sample_id"] = assigned["sample_id"].astype("category")
    return assigned


def _tilt(matrix, root_mask, labels, destination, shifts, replicate_sd, seed):
    """Change weights only on existing outgoing root edges and normalize each row."""
    transition = canonicalize_transition_matrix(matrix).matrix.tocsr(copy=True)
    rng = np.random.default_rng(seed)
    noise = {s: rng.normal(0.0, replicate_sd) for s in np.unique(labels.sample_id)}
    condition = labels.condition.to_numpy()
    sample = labels.sample_id.to_numpy()
    affected = 0
    for row in np.flatnonzero(root_mask):
        start, stop = transition.indptr[row : row + 2]
        if start == stop:
            continue
        shift = shifts[condition[row]] + noise[sample[row]]
        factors = np.exp(shift * destination[transition.indices[start:stop]])
        if not np.isfinite(factors).all() or (factors == 0).any():
            raise ValueError("Choose smaller log shifts to preserve transition support.")
        affected += int(np.any(np.abs(factors - 1.0) > 1e-12))
        weights = transition.data[start:stop]
        weights *= factors
        weights /= weights.sum()
    audit = {
        "affected_root_fraction": float(affected / root_mask.sum()),
        "max_row_sum_error": float(np.max(np.abs(transition.sum(axis=1).A1 - 1.0))),
        "replicate_shift_sd": replicate_sd,
        "log_shift_by_condition": dict(shifts),
    }
    return transition, audit


def simulate_conditions(
    adata,
    *,
    root,
    branches,
    obs_key,
    ordering_key,
    target_fate,
    log_shifts,
    replicates,
    replicate_sd,
    future_fate_options,
    destination_metric="contribution",
    seed=20260714,
):
    """Add synthetic condition and sample_id columns and return a separate demo graph.

    This creates a software check, never biological replicates. The input must
    have unique cell IDs and no existing sample or condition columns. The
    original velocity graph is retained. Reload the clean input to start over.

    Use the baseline target's absolute contribution for pancreas and
    conditional affinity for Schwann, as in the original demonstrations.
    A target terminal gets weight 1, a cell outside the fork gets weight 0.
    For each root edge i to j, multiply its probability by exp(shift_i * weight_j)
    and renormalize the row. The shift includes a seeded sample-specific offset.
    The simulated graph and audit travel with the exported AnnData.
    """
    if (
        {"condition", "sample_id"} & set(adata.obs)
        or "sccs_demo" in adata.uns
        or "sccs_demo_transition" in adata.obsp
    ):
        raise ValueError("Refusing to overwrite metadata. Start with a fresh tutorial input.")
    if not adata.obs_names.is_unique or adata.obs[obs_key].isna().any():
        raise ValueError("Unique cell IDs and complete annotations are required.")
    if destination_metric not in ("affinity", "contribution"):
        raise ValueError("Choose affinity or contribution for destination_metric.")
    if target_fate not in branches:
        raise ValueError("target_fate must be one of the supplied branches.")
    if len(log_shifts) < 2 or not isinstance(replicates, int) or replicates < 1:
        raise ValueError("Supply at least two conditions and a positive replicate count.")
    if not np.isfinite([*log_shifts.values(), replicate_sd]).all() or replicate_sd < 0:
        raise ValueError("Use finite shifts and a nonnegative replicate_sd.")
    annotations = adata.obs[obs_key].astype(str)
    labels = _stratified_labels(
        annotations, adata.obs[ordering_key], list(log_shifts), replicates, seed
    )
    original = get_scvelo_transition_matrix(adata)
    baseline = SingleScorer(adata, root=root, branches=branches, obs_key=obs_key)
    baseline.build_embedding(
        cache_subset=False, ordering_metric=ordering_key, write_to_adata=False, verbose=False
    )
    baseline.fit(
        transition_matrix=original,
        scoring_mode="future_fate",
        future_fate_options=future_fate_options,
        verbose=False,
    )
    result = baseline.score(write_to_adata=False, verbose=False)
    ids = adata.obs_names.get_indexer(result.cell_ids)
    if (ids < 0).any():
        raise ValueError("Baseline cells could not be aligned to the input.")
    destination = np.zeros(adata.n_obs)
    values = (
        result.conditional_fate_affinity
        if destination_metric == "affinity"
        else result.future_fate_contribution
    )
    destination[ids] = values[:, result.fate_names.index(target_fate)]
    destination[annotations.eq(target_fate).to_numpy()] = 1.0
    root_mask = annotations.isin([root] if isinstance(root, str) else root).to_numpy()
    transition, audit = _tilt(
        original, root_mask, labels, destination.clip(0, 1), log_shifts, replicate_sd, seed + 1
    )
    adata.obs[["condition", "sample_id"]] = labels
    adata.obsp["sccs_demo_transition"] = transition
    adata.uns["sccs_demo"] = {
        "synthetic": True,
        "destination_metric": destination_metric,
        "target_fate": target_fate,
        "seed": seed,
        "replicates_per_condition": replicates,
        **audit,
    }
    return transition
