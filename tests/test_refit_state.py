"""Projection settings and graph identity when reusing a fitted scorer."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from scCS import PairScorer, SingleScorer


def _scorer(cls=SingleScorer):
    obs = pd.DataFrame(
        {
            "type": ["root", "root", "A", "A", "B", "B", "outside"],
            "time": [0, 0.1, 0.9, 1, 0.9, 1, 0.1],
            "condition": ["x", "y", "x", "y", "x", "y", "x"],
        },
        index=list("abcdefg"),
    )
    data = ad.AnnData(np.ones((7, 2)), obs=obs)
    scorer = cls(data, root="root", branches=["A", "B"], obs_key="type")
    scorer.build_embedding(ordering_metric="time", verbose=False)
    return scorer


@pytest.fixture(params=[np.asarray, sparse.csr_matrix], ids=["dense", "csr"])
def graph(request):
    matrix = np.eye(7)
    matrix[:2] = 0
    matrix[:2, 2] = [0.1, 0.6]
    matrix[:2, 4] = [0.1, 0.3]
    matrix[:2, 6] = [0.8, 0.1]
    matrix[6] = matrix[2]
    return request.param(matrix)


def test_refit_applies_changed_coverage_and_renormalization(graph):
    scorer = _scorer()
    scorer.fit(graph, min_transition_coverage=0.05, verbose=False)
    initial = scorer.result.projection
    assert initial.transition_coverage[0] == pytest.approx(0.2)
    assert initial.velocity_defined[0]
    scorer.fit(min_transition_coverage=0.5, verbose=False)
    assert scorer.result.projection.min_coverage == 0.5
    assert not scorer.result.projection.velocity_defined[0]
    assert np.isnan(scorer.result.projection.velocity[0]).all()

    scorer.fit(min_transition_coverage=0.05, verbose=False)
    np.testing.assert_allclose(scorer.result.projection.velocity, initial.velocity)
    scorer.fit(renormalize_retained=False, verbose=False)
    updated = scorer.result.projection
    assert not updated.renormalized
    np.testing.assert_allclose(updated.velocity[0], 0.2 * initial.velocity[0])


def test_project_then_fit_preserves_omitted_options(graph):
    scorer = _scorer()
    scorer.project_velocity(
        graph, min_transition_coverage=0.5, renormalize_retained=False, verbose=False
    )
    scorer.fit(verbose=False)
    assert scorer.result.projection.min_coverage == 0.5
    scorer.fit(min_transition_coverage=0, verbose=False)
    assert not scorer.result.projection.renormalized
    scorer.fit(graph, verbose=False)
    assert scorer.result.projection.renormalized
    assert scorer.result.projection.min_coverage == 0.05


def test_failed_projection_keeps_previous_graph(graph):
    scorer = _scorer()
    scorer.fit(graph, verbose=False)
    with pytest.raises(ValueError, match="min_coverage"):
        scorer.fit(np.eye(7), min_transition_coverage=1.2, verbose=False)
    scorer.fit(min_transition_coverage=0.5, verbose=False)
    assert not scorer.result.projection.velocity_defined[0]


def test_sensitivity_stays_on_fitted_graph_after_edit_and_reload(graph, tmp_path):
    scorer = _scorer()
    graph[:2, 2], graph[:2, 4] = 0.99, 0.01
    graph[:2, 6] = 0
    scorer.fit(graph, scoring_mode="future_fate", verbose=False)
    original = scorer.result.conditional_fate_affinity.copy()
    graph[:2, 2], graph[:2, 4] = 0.01, 0.99
    saved = tmp_path / "fit.pkl"
    scorer.save(saved)
    for model in (scorer, SingleScorer.load(saved, scorer.adata)):
        table = model.sensitivity_analysis(
            effective_horizons=[64], anchor_quantiles=[0.9]
        )
        assert table.loc[0, "median_cfa_js_bits_vs_fitted"] == pytest.approx(0)
        model.fit_future_fate(verbose=False)
        np.testing.assert_allclose(model.result.conditional_fate_affinity, original)
    scorer.fit_future_fate(graph, verbose=False)
    np.testing.assert_allclose(scorer.result.conditional_fate_affinity[0], [0.01, 0.99])


def test_direct_vectors_after_future_fit_are_reused(graph):
    scorer = _scorer()
    scorer.fit_future_fate(graph, verbose=False)
    vectors = np.ones_like(scorer.embedding)
    scorer.load_velocity_vectors(vectors)
    scorer.fit(min_transition_coverage=0.5, verbose=False)
    np.testing.assert_array_equal(scorer.result.projection.velocity, vectors)


@pytest.mark.parametrize("scope", ["pooled", "condition"])
def test_condition_refit_keeps_original_unblocked_graph(graph, scope):
    scorer = _scorer(PairScorer)
    graph[:2, 2], graph[:2, 4] = 0.99, 0.01
    graph[:2, 6] = 0
    scorer.fit(graph, transition_scope=scope, scoring_mode="future_fate", verbose=False)
    graph[:2, 2], graph[:2, 4] = 0.01, 0.99
    scorer.fit(transition_scope="pooled", scoring_mode="future_fate", verbose=False)
    np.testing.assert_allclose(
        scorer.result.conditional_fate_affinity[:2], [[0.99, 0.01]] * 2
    )
