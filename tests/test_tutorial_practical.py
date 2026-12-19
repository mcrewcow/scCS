"""Regression checks for the practical examples, using tiny offline fixtures."""

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from scCS.tutorials import blood, neuroblastoma, practical, practical_inputs


def test_load_or_build_unscored_input(tmp_path, monkeypatch):
    calls = []

    def counts(case, data, info):
        calls.append(case)
        info["audit"]["count_audit"] = "layer,cells\nspliced,2\n"
        return ad.AnnData(
            np.ones((2, 1)),
            obs=pd.DataFrame({"condition": ["day0", "day2"]}, index=["a", "b"]),
            layers={"spliced": np.ones((2, 1)), "unspliced": np.ones((2, 1))},
        )

    def fit(a, case):
        a.var["velocity_genes"] = True
        a.layers["velocity"] = np.ones(a.shape)
        a.obsp["T_velocity"] = sparse.eye(2, format="csr")

    monkeypatch.setattr(practical_inputs, "checkout_root", lambda: tmp_path)
    monkeypatch.setattr(practical_inputs, "environment", dict)
    monkeypatch.setattr(practical_inputs, "_blood_counts", counts)
    monkeypatch.setattr(practical_inputs, "_fit_velocity", fit)
    state = np.random.get_state()
    try:
        a = practical_inputs.load_velocity("aml")
        a.obs["sccs_score"] = 0
        b = practical_inputs.load_velocity("aml")
        assert list(calls) == ["aml"] and "sccs_score" not in b.obs
        _, qc = practical_inputs.input_tables(b)
        assert qc["count_audit"].cells.tolist() == [2]
        with pytest.raises(ValueError, match="larry"):
            practical_inputs._check_fit(b, "larry")
        b.obsp["T_velocity"].data[0] = -1
        with pytest.raises(ValueError, match="finite nonnegative"):
            practical_inputs._check_fit(b, "aml")
        practical_inputs.load_velocity("aml", refit=True)
        assert list(calls) == ["aml", "aml"]
    finally:
        np.random.set_state(state)


def test_cell_contrast_and_equal_library_contrast_have_different_estimands():
    frame = pd.DataFrame(
        {
            "condition": ["A", "A", "A", "B"],
            "library": ["a1", "a1", "a2", "b"],
            "DFR": [1.0, 1.0, 0.0, 0.5],
            "UFP": [0.0, 0.0, 1.0, 0.5],
            "CFA x": [1.0, 1.0, np.nan, 1.0],
            "contribution x": [1.0, 1.0, 0.0, 0.5],
        }
    )
    counts, cell = practical.contrast(frame, ["A", "B"], ["x"], unit="cell")
    _, library = practical.contrast(frame, ["A", "B"], ["x"], unit="library")
    assert counts.loc["A"].tolist() == [3, 2]
    assert cell.loc["DFR", "change"] == pytest.approx(-1 / 6)
    assert library.loc["DFR", "change"] == 0
    assert np.isnan(library.loc["CFA x", "change"])


def test_walk_stops_at_first_endpoint_and_counts_each_step():
    graph = sparse.csr_matrix([[0, 1, 0], [0, 0, 1], [0, 0, 1]])
    endpoints = np.array([[0, 0], [1, 0], [0, 1]], dtype=bool)
    hits = blood.discounted_hits(graph, endpoints, discount=0.75)
    np.testing.assert_allclose(hits, [[0.75, 0], [1, 0], [0, 1]])


def test_neuroblastoma_matched_graph_reorders_both_axes(tmp_path, monkeypatch):
    a = ad.AnnData(np.ones((2, 1)), obs=pd.DataFrame(index=["a", "b"]))
    a.obsp["connectivities"] = sparse.csr_matrix([[0, 2], [1, 0]])
    v = a[::-1].copy()
    v.layers["spliced"] = v.layers["unspliced"] = np.ones(v.shape)
    v.obsp["T_velocity"] = sparse.csr_matrix([[0.75, 0.25], [0.0, 1.0]])
    path = tmp_path / "velocity.h5ad"
    v.write_h5ad(path)
    monkeypatch.setenv("SCCS_NEUROBLASTOMA_VELOCITY_H5AD", str(path))
    graphs = neuroblastoma.graphs(a)
    np.testing.assert_allclose(graphs["Expression neighborhood"].toarray(), [[0, 1], [1, 0]])
    np.testing.assert_allclose(graphs["RNA velocity"].toarray(), [[1, 0], [0.25, 0.75]])
    a.obs_names = ["x", "y"]
    with pytest.raises(ValueError, match="same unique cell IDs"):
        neuroblastoma.graphs(a)


def test_neuroblastoma_zero_evidence_stays_in_background():
    cells = pd.DataFrame(
        {
            "balance": [-2.0, 0.0, 0.0, 2.0],
            "neuronal_score": [0, 0, 1, 2],
            "cycling_score": [2, 0, 1, 0],
        }
    )
    state = neuroblastoma.state(cells, [-1, -0.1, 0.1, 1], ["C", "N"], "Root")
    assert list(state) == ["C", "Shoulder", "Root", "N"]
