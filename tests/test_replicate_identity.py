"""Regression tests for distinct biological units with overlapping label text."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from scCS import MultiScorer, PairScorer, get_commitment_associated_genes


def _scorer(units):
    obs = pd.DataFrame(
        {
            "type": ["root", "root", "a", "b"] * len(units),
            "time": [0, 0.1, 0.9, 1] * len(units),
            "condition": pd.Categorical(np.repeat([c for c, _ in units], 4)),
            "donor": np.repeat([r for _, r in units], 4),
        },
        index=[f"cell_{i}" for i in range(len(units) * 4)],
    )
    cls = PairScorer if obs.condition.nunique() == 2 else MultiScorer
    scorer = cls(
        ad.AnnData(X=np.arange(len(obs) * 2).reshape(-1, 2), obs=obs),
        root="root",
        branches=["a", "b"],
        obs_key="type",
        condition_obs_key="condition",
        replicate_obs_key="donor",
    )
    scorer.build_embedding(ordering_metric="time", verbose=False)
    return scorer


@pytest.mark.parametrize("csr", [False, True])
@pytest.mark.parametrize(
    "units", [[("A::B", "C"), ("A", "B::C")], [("A:", "C"), ("A", ":C")]]
)
def test_replicate_blocking_keeps_only_within_unit_edges(csr, units):
    scorer = _scorer(units)
    scorer.adata.obs.index.name = "condition"  # Also a column name.
    graph = np.eye(8)
    graph[:2] = graph[6:8]  # First pair of roots points across conditions.
    graph[4:6] = graph[6:8]  # Second pair points to its own terminal cells.
    scorer.fit(
        sparse.csr_matrix(graph) if csr else graph,
        scoring_mode="future_fate",
        transition_scope="replicate",
        verbose=False,
    )
    np.testing.assert_allclose(scorer.result.future_fate_reach[:2], 0, atol=1e-12)
    np.testing.assert_allclose(scorer.result.future_fate_reach[4:6], 64 / 65)
    summary = scorer.transition_scope_summary().set_index("condition")
    assert summary.replicate_id.is_unique
    assert summary.loc[units[0][0], "mean_scope_coverage"] == 0
    assert summary.loc[units[1][0], "mean_scope_coverage"] == 1


@pytest.mark.parametrize("scope", ["condition", "replicate"])
def test_blocked_refit_preserves_omitted_projection_settings(scope):
    scorer = _scorer([("A::B", "C"), ("A", "B::C")])
    graph = np.eye(8)
    graph[:2] = 0.6 * graph[2:4] + 0.4 * graph[6:8]
    graph[4:6] = graph[6:8]
    scorer.fit(
        graph,
        transition_scope=scope,
        min_transition_coverage=0.4,
        renormalize_retained=False,
        verbose=False,
    )
    scorer.fit(transition_scope=scope, min_transition_coverage=0.6, verbose=False)
    assert not scorer.result.projection.renormalized
    scorer.fit(transition_scope=scope, renormalize_retained=True, verbose=False)
    assert scorer.result.projection.min_coverage == 0.6
    scorer.fit(graph, transition_scope=scope, verbose=False)
    assert scorer.result.projection.min_coverage == 0.05
    assert scorer.result.projection.renormalized


def _comparison(multi=False):
    units = [
        ("A::B", "C"),
        ("A::B", "C|D"),
        ("A::B", "C%7CD"),
        ("A::B", "R1"),
        ("A", "B::C"),
        ("A", "R1"),
        ("A", "R:2"),
        ("A", "R3"),
    ]
    if multi:
        units.extend([("A%3A%3AB", f"R{i}") for i in range(4)])
    scorer = _scorer(units)
    graph = np.eye(len(units) * 4)
    for i, (condition, _) in enumerate(units):
        start = 4 * i
        graph[start : start + 2] = graph[start + (2 if condition == "A" else 3)]
    scorer.fit(
        graph, scoring_mode="future_fate", transition_scope="replicate", verbose=False
    )
    scorer.score_all_conditions(write_to_adata=False, verbose=False)
    return scorer


def test_replicate_tables_and_inference_share_distinct_identifiers():
    scorer = _comparison()
    table = scorer.replicate_table()
    assert table.replicate_id.nunique() == len(table) == 8
    assert {"A::R1", "A::R:2", "A::R3"} <= set(table.replicate_id)
    assert set(table.loc[table.condition == "A::B", "replicate_label"]) == {
        "C",
        "C|D",
        "C%7CD",
        "R1",
    }
    assert set(scorer.transition_scope_summary().replicate_id) == set(
        table.replicate_id
    )
    result = scorer.compare_conditions(
        metric="directional_affinity",
        fate="a",
        condition_a="A::B",
        condition_b="A",
        n_bootstrap=20,
        verbose=False,
    ).iloc[0]
    assert {r["replicate_id"] for r in result.replicate_diagnostics} == set(
        table.replicate_id
    )
    assert result.ci_lower == result.ci_upper == result.effect_b_minus_a == 1


@pytest.mark.parametrize("multi", [False, True])
def test_mixed_models_receive_distinct_replicate_groups(monkeypatch, multi):
    sm = pytest.importorskip("statsmodels.api")
    scorer = _comparison(multi)
    expected = scorer.replicate_table().replicate_id

    class Inspected(Exception):
        pass

    def inspect_groups(endog, exog, groups):
        names, counts = np.unique(groups, return_counts=True)
        assert set(names) == set(expected)
        assert (counts == 2).all()
        raise Inspected

    monkeypatch.setattr(sm, "MixedLM", inspect_groups)
    with pytest.raises(Inspected):
        scorer.fit_mixed_model(fate="a")


def test_gene_association_filters_before_condition_qualified_aggregation():
    scorer = _comparison()
    table = scorer.replicate_table()
    ids = set(table.replicate_id)
    first = table.loc[(table.condition == "A::B") & (table.replicate_label == "C")]
    excluded_id = first.replicate_id.item()
    roots = scorer.result.root_mask.copy()
    roots[0] = False  # Leave a single cell for A::B + C, but two for A + B::C.
    with pytest.warns(RuntimeWarning, match="Only 7 replicate units"):
        result = get_commitment_associated_genes(
            scorer.adata,
            scorer.result,
            population=roots,
            inference_unit="replicate",
            replicate_key="donor",
            condition_key="condition",
            pseudotime_key=None,
            min_cells=3,
            min_cells_per_replicate=2,
            verbose=False,
        )
    assert result.metadata["excluded_replicate_units"] == [
        {"replicate_unit": excluded_id, "n_cells": 1}
    ]
    assert {u["replicate_unit"] for u in result.metadata["replicate_units"]} == (
        ids - {excluded_id}
    )
