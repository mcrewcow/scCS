"""Offline Quick start with known outcomes, also run outside the checkout in CI."""

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

import scCS
from scCS import tutorials


def test_installed_example():
    assert callable(tutorials.pancreas)
    obs = pd.DataFrame(
        {"label": ["root"] * 3 + ["A"] * 2 + ["B"] * 2, "time": [0, 1, 2, 3, 4, 3, 4]},
        index=["r2", "r0", "r1", "a1", "a2", "b1", "b2"],
    )
    adata = ad.AnnData(np.zeros((7, 1)), obs=obs)
    transition = np.eye(7)
    transition[:2] = 0
    transition[:2, [4, 6]] = [0.8, 0.2]
    scorer = scCS.SingleScorer(adata, root="root", branches=["A", "B"], obs_key="label")
    scorer.build_embedding(ordering_metric="time", verbose=False)
    scorer.fit(
        transition_matrix=sparse.csr_matrix(transition),
        scoring_mode="future_fate",
        future_fate_options={"min_anchor_cells": 1, "effective_horizon": 64},
        verbose=False,
    )
    result = scorer.score(write_to_adata=False, verbose=False)
    np.testing.assert_array_equal(result.cell_ids, obs.index)
    np.testing.assert_array_equal(result.root_mask, [True] * 3 + [False] * 4)
    np.testing.assert_array_equal(result.affinity_defined[:3], [True, True, False])
    np.testing.assert_array_equal(result.outcome_anchor_mask.sum(axis=0), [1, 1])
    np.testing.assert_allclose(result.future_fate_affinity[:2], [[0.8, 0.2]] * 2)
    np.testing.assert_allclose(result.future_fate_reach[:3], [64 / 65, 64 / 65, 0])
    mass = result.future_fate_contribution.sum(axis=1) + result.unresolved_probability
    np.testing.assert_allclose(mass, 1.0, rtol=0, atol=1e-10)
