"""Replicate inference should be invariant to changes of measurement units."""

import numpy as np
import pytest

from scCS.inference import (
    one_way_f_statistic,
    one_way_permutation_test,
    two_group_permutation_test,
)
from test_v08_condition import make_multi_scorer


@pytest.mark.parametrize("max_exact", [70, 1])
def test_pair_test_preserves_pvalue_and_reports_original_units(max_exact):
    labels = np.repeat(["A", "B"], 4)
    values = np.arange(1, 9, dtype=float)
    # Only the two complementary extreme allocations tie the observation.
    expected = 2 / 70
    if max_exact == 1:
        rng = np.random.default_rng(19)
        ties = sum(len(set(rng.permutation(labels)[:4])) == 1 for _ in range(499))
        expected = (ties + 1) / 500
    for scale in (1, 1e-16, 1e-200, 1e200):
        result = two_group_permutation_test(
            values * scale,
            labels,
            "A",
            "B",
            max_exact=max_exact,
            n_permutations=499,
            random_state=19,
        )
        assert result.pvalue == expected
        assert result.effect == result.statistic
        assert result.effect / scale == pytest.approx(4.0)


def test_omnibus_statistic_and_permutations_are_scale_invariant():
    labels = np.repeat(["A", "B", "C"], 3)
    values = np.array([0.17, 0.23, 0.33, 0.31, 0.35, 0.43, 0.60, 0.63, 0.68])
    for scale in (1, 1e-8, 1e-200, 1e200):
        result = one_way_permutation_test(
            values * scale, labels, n_permutations=1999, random_state=19
        )
        assert result.statistic == pytest.approx(30.73389355742297)
        # Integer group sums in hundredths give 11 larger draws and 6 ties.
        assert result.pvalue == 18 / 2000


def test_zero_and_nonzero_within_group_variance():
    labels = np.repeat(["A", "B", "C"], 3)
    same = one_way_permutation_test(np.full(9, 0.1), labels, n_permutations=99)
    assert same.statistic == 0 and same.pvalue == 1
    distinct = np.repeat([0.1, 0.4, 0.6], 3) * 1e-18
    separated = one_way_permutation_test(distinct, labels, n_permutations=99)
    assert separated.statistic == np.inf and separated.pvalue < 1
    tiny_spread = [0, 1e-18, 1, 1, 2, 2]
    assert one_way_f_statistic(tiny_spread, list("AABBCC")) == pytest.approx(1.2e37)


def test_equal_means_count_roundoff_ties():
    values = np.array([1, 4, 7, 2, 4, 6, 3, 4, 5]) * 1e-16
    labels = np.repeat(["A", "B", "C"], 3)
    result = one_way_permutation_test(
        values, labels, n_permutations=199, random_state=17
    )
    assert result.pvalue == 1
    pair = two_group_permutation_test(
        np.array([1, 2, 7, 8, 3, 4, 5, 6]) * 1e-16, list("AAAABBBB"), "A", "B"
    )
    assert pair.pvalue == 1


def test_planned_contrast_is_invariant_to_outcome_and_weight_scale():
    scorer = make_multi_scorer()
    results = scorer.score_all_conditions(verbose=False)

    def contrast(weight):
        return scorer.compare_contrast(
            {"low": -weight, "middle": 0.0, "high": weight},
            results,
            metric="mean_commitment",
            fate="B",
            n_permutations=499,
            random_state=6,
        ).iloc[0]

    baseline = contrast(1.0)
    assert baseline.pvalue < 0.05
    tiny_weight = contrast(1e-16)
    for result in results.values():
        result.replicate_summary["mean_commitment_contribution::B"] *= 1e-16
    tiny_outcome = contrast(1.0)
    for row in (tiny_weight, tiny_outcome):
        assert row.pvalue == baseline.pvalue
        assert row.estimate / 1e-16 == pytest.approx(baseline.estimate)
