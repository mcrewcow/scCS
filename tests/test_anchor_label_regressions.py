"""Regression checks for order-independent anchors and distinct replicate columns."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from scCS import PairScorer, SingleScorer


def _fit_anchors(data, transition):
    scorer = SingleScorer(data, root="Root", branches=["A", "B"], obs_key="kind")
    scorer.build_embedding(ordering_metric="t", write_to_adata=False, verbose=False)
    scorer.fit_future_fate(transition_matrix=sparse.csr_matrix(transition), verbose=False)
    scorer.score(write_to_adata=False, verbose=False)
    return scorer


@pytest.mark.parametrize(
    "a_times, omitted, expected",
    [
        ([1.0, 1.0] + list(range(2, 11)), {"a1"}, [1, 0]),
        ([1.0, 1.001] + list(range(2, 11)), {"a0"}, [0, 1]),
        ([1.0] * 11, set(), [1, 0]),  # Keep all ties at the ordinary quantile.
    ],
)
def test_anchor_identity_and_sensitivity_survive_row_swap(
    tmp_path, a_times, omitted, expected
):
    a_ids = [f"a{i}" for i in range(11)]
    obs = pd.DataFrame(
        {
            "kind": ["Root"] * 2 + ["A"] * 11 + ["B"] * 2,
            "t": [0, 0.1] + a_times + [3, 4],
        },
        index=["r0", "r1"] + a_ids + ["b0", "b1"],
    )
    data = ad.AnnData(np.ones((len(obs), 1)), obs=obs)
    # Roots reach a0, which leads to B unless a0 itself is an absorbing anchor.
    transition = np.eye(len(obs))
    transition[:3] = 0
    transition[:2, 2] = 1
    transition[2, -2] = 1
    order = np.arange(len(obs))
    order[[2, 3]] = [3, 2]
    swapped = data[order].copy()
    original = _fit_anchors(data, transition)
    refit = _fit_anchors(swapped, transition[np.ix_(order, order)])
    for result in (original.result, refit.result):
        anchors = result.cell_ids[result.outcome_anchor_mask[:, 0]]
        assert set(anchors) == set(a_ids) - omitted
        np.testing.assert_allclose(
            result.conditional_fate_affinity[result.root_mask], [expected] * 2
        )

    path = str(tmp_path / "fitted.pkl")
    original.save(path)
    restored = SingleScorer.load(path, swapped)
    check = restored.sensitivity_analysis(
        effective_horizons=[64], anchor_quantiles=[0.9]
    )
    assert check.loc[0, "n_jointly_defined"] == 2
    assert check.loc[0, "median_cfa_js_bits_vs_fitted"] == pytest.approx(0)


def _pair(branches):
    groups = ["control", "treated"]
    obs = pd.DataFrame(
        {
            "kind": ["Root"] * 8 + np.repeat(branches, 2).tolist(),
            "t": [0.1] * 8 + [1.0] * (2 * len(branches)),
            "condition": np.repeat(groups, 4).tolist() + groups * len(branches),
            "donor": [f"d{i}" for i in range(8)] + ["d0", "d4"] * len(branches),
        },
        index=[f"cell{i}" for i in range(8 + 2 * len(branches))],
    )
    return PairScorer(
        ad.AnnData(np.ones((len(obs), 1)), obs=obs),
        root="Root",
        branches=branches,
        obs_key="kind",
        replicate_obs_key="donor",
    )


@pytest.mark.parametrize("branches", [["a::b", "a__b"], ["a:", "b", "a", ":b"]])
def test_replicate_columns_reject_colliding_fates_or_ordered_pairs(branches):
    with pytest.raises(ValueError, match="collide") as error:
        _pair(branches)
    for name in branches:
        assert repr(name) in str(error.value)


@pytest.mark.parametrize("branches", [["A", "B"], ["a::b", "c"]])
def test_distinct_fate_columns_preserve_opposite_effects(branches):
    scorer = _pair(branches)
    transition = np.eye(scorer.adata.n_obs)
    transition[:8] = 0
    transition[:8, 8] = [0.2] * 4 + [0.8] * 4
    transition[:8, 10] = 1 - transition[:8, 8]
    scorer.build_embedding(ordering_metric="t", cache_subset=False, verbose=False)
    scorer.fit(
        transition_matrix=sparse.csr_matrix(transition),
        scoring_mode="future_fate",
        verbose=False,
    )
    scorer.score_all_conditions(min_cells=1, verbose=False)
    comparisons = scorer.compare_conditions(metric="future_fate_affinity", verbose=False)
    effects = comparisons.set_index("fate")["effect_b_minus_a"]
    np.testing.assert_allclose(effects.loc[branches], [0.6, -0.6])
