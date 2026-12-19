"""Small deterministic checks for the synthetic demonstrations and sensitivity plots."""

from types import SimpleNamespace

import numpy as np
import pytest

from scCS.tutorials import advanced, scaling


def test_schematic_flux_reversals():
    examples = advanced.branch_examples(np.linspace(0.0, 1.0, 120))
    for name, signs in {
        "clean forward": [1, 1, 1],
        "retrograde fate": [-1, -1, -1],
        "turning branch": [1, 0, -1],
        "loop-like branch": [1, -1, 1],
    }.items():
        means = examples[name]["flux"].reshape(3, -1).mean(axis=1)
        np.testing.assert_array_equal(np.sign(means.round(8)), signs)


def test_compare_root_cells_by_id_and_exclude_undefined_affinities():
    def result(order):
        return SimpleNamespace(
            cell_ids=np.array(["r0", "r1", "endpoint", "r2"])[order],
            fate_names=["A", "B"],
            root_mask=np.array([True, True, False, True])[order],
            future_fate_affinity=np.array([[1, 0], [0, 1], [1, 0], [np.nan, np.nan]])[order],
        )

    left = result([0, 1, 2, 3])
    right = result([2, 1, 3, 0])
    np.testing.assert_allclose(advanced.root_js(left, right), [0, 0, np.nan])
    right.fate_names.reverse()
    with pytest.raises(ValueError, match="ordered fates"):
        advanced.root_js(left, right)


def test_tiny_benchmark_measures_full_graph_and_retains_failures(monkeypatch):
    monkeypatch.setattr(scaling, "_memory", lambda: (10**9, 10**9))
    benchmark = scaling.Benchmark()
    benchmark.targets = [200]
    metrics = benchmark.run_metrics().iloc[0]
    graph = benchmark.run_graph().iloc[0]
    assert metrics.status == graph.status == "MEASURED"
    assert metrics.n_defined_affinity + metrics.n_undefined_affinity == 200
    assert graph.solver_converged and graph.solver_residual <= 1e-6

    def fail(*args):
        raise RuntimeError("solver failure")

    monkeypatch.setattr(scaling, "_graph_solve", fail)
    failed = benchmark.run_graph().iloc[0]
    assert failed.status == "FAILED" and "solver failure" in failed.error
    assert np.isnan(failed.elapsed_seconds)
    exact = scaling.Benchmark(profile="exact_200m")
    monkeypatch.setattr(scaling, "_memory", lambda: (10**12, 10**12))
    with pytest.raises(RuntimeError, match="exact 200M"):
        exact.run_graph()
