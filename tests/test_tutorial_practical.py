"""Regression checks for the practical examples, using tiny offline fixtures."""

import hashlib
import json
import logging
import warnings

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from scCS.tutorials import blood, neuroblastoma, practical, practical_inputs


@pytest.fixture
def aml_fits(tmp_path, monkeypatch):
    calls = []
    versions = {"scCS-py": "1.0.1", "scanpy": "1.11.5", "numpy": "1.26.4"}

    def counts(case, data, info):
        calls.append(case)
        info["audit"]["count_audit"] = "layer,cells\nspliced,2\n"
        return ad.AnnData(
            np.ones((2, 1)),
            obs=pd.DataFrame({"condition": ["day0", "day2"]}, index=["a", "b"]),
            layers={"spliced": np.ones((2, 1)), "unspliced": np.ones((2, 1))},
        )

    def fit(a, case):
        np.random.random()
        a.var["velocity_genes"] = True
        a.layers["velocity"] = np.full(a.shape, float(len(calls)))
        a.obsp["T_velocity"] = sparse.eye(2, format="csr")

    monkeypatch.setattr(practical_inputs, "checkout_root", lambda: tmp_path)
    monkeypatch.setattr(practical_inputs, "environment", lambda: {"packages": versions})
    monkeypatch.setattr(practical_inputs, "_blood_counts", counts)
    monkeypatch.setattr(practical_inputs, "_fit_velocity", fit)
    return calls, versions


def test_load_or_build_unscored_input(aml_fits):
    calls, _ = aml_fits
    a = practical_inputs.load_velocity("aml")
    a.obs["sccs_score"] = 0
    b = practical_inputs.load_velocity("aml")
    assert calls == ["aml"] and "sccs_score" not in b.obs
    _, qc = practical_inputs.input_tables(b)
    assert qc["count_audit"].cells.tolist() == [2]
    with pytest.raises(ValueError, match="larry"):
        practical_inputs._check_fit(b, "larry")
    b.obsp["T_velocity"].data[0] = -1
    with pytest.raises(ValueError, match="finite nonnegative"):
        practical_inputs._check_fit(b, "aml")
    practical_inputs.load_velocity("aml", refit=True)
    assert calls == ["aml", "aml"]


def test_practical_fit_preserves_random_stream_on_success_and_failure(aml_fits, monkeypatch):
    def failure(*args):
        np.random.random()
        raise RuntimeError("Fitting failed")

    state = np.random.get_state()
    try:
        np.random.seed(73)
        expected = np.random.RandomState(73)
        practical_inputs.load_velocity("aml")
        assert np.random.random() == expected.random()
        monkeypatch.setattr(practical_inputs, "_fit_velocity", failure)
        with pytest.raises(RuntimeError, match="Fitting failed"):
            practical_inputs.load_velocity("aml", refit=True)
        assert np.random.random() == expected.random()
        np.testing.assert_array_equal(practical_inputs.load_velocity("aml").layers["velocity"], 1)
    finally:
        np.random.set_state(state)


def test_practical_fit_versions_warn_and_preserve_original(aml_fits, tmp_path, caplog):
    calls, versions = aml_fits
    caplog.set_level(logging.INFO, logger=practical_inputs.__name__)
    practical_inputs.load_velocity("aml")
    path = tmp_path / "data/practical/aml.h5ad"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    assert "Saved practical input" in caplog.text and digest in caplog.text
    versions["scCS-py"] = "1.0.2"
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        practical_inputs.load_velocity("aml")
    versions["scanpy"] = "1.12.6"
    caplog.clear()
    with pytest.warns(UserWarning, match="scanpy 1.11.5 -> 1.12.6"):
        a = practical_inputs.load_velocity("aml")
    assert calls == ["aml"] and digest == hashlib.sha256(path.read_bytes()).hexdigest()
    assert "Loaded practical input" in caplog.text and digest in caplog.text
    assert '"seed": 19' in caplog.text and str(tmp_path) not in caplog.text
    original = json.loads(a.uns["tutorial_input"]["fit_environment"])
    assert original["packages"]["scanpy"] == "1.11.5"


@pytest.mark.parametrize(
    "location,name",
    [
        ("data/practical", "aml.h5ad"),
        ("data/practical", "*data/practical/aml.h5ad"),
        (".", "./data/practical/aml.h5ad"),
    ],
)
def test_practical_archive_is_verified_and_preserved_on_refit(aml_fits, tmp_path, location, name):
    calls, _ = aml_fits
    practical_inputs.load_velocity("aml")
    path = tmp_path / "data/practical/aml.h5ad"
    contents = path.read_bytes()
    manifest = tmp_path / location / "SHA256SUMS"
    record = f"{hashlib.sha256(contents).hexdigest()}  {name}\n"
    manifest.write_text(record)
    practical_inputs.load_velocity("aml")
    path.write_bytes(b"truncated")
    with pytest.raises(ValueError, match="checksum"):
        practical_inputs.load_velocity("aml")
    assert calls == ["aml"] and path.read_bytes() == b"truncated"
    path.write_bytes(contents)
    practical_inputs.load_velocity("aml", refit=True)
    assert path.read_bytes() == contents and manifest.read_text() == record
    assert (path.parent / "refits/aml.h5ad").is_file()
    np.testing.assert_array_equal(practical_inputs.load_velocity("aml").layers["velocity"], 2)
    assert calls == ["aml", "aml"]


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


def test_reference_first_download_offline_reuse_and_refit_isolation(
    aml_fits, tmp_path, monkeypatch
):
    from io import BytesIO

    calls, _ = aml_fits
    practical_inputs.load_velocity("aml")
    folder = tmp_path / "data/practical"
    path = folder / "aml.h5ad"
    content = path.read_bytes()
    digest = hashlib.sha256(content).hexdigest()
    monkeypatch.setitem(practical_inputs._REFERENCE_SHA256, "aml", digest)
    downloads = []

    def download(url, timeout):
        downloads.append(url)
        return BytesIO(content)

    monkeypatch.setattr(practical_inputs, "urlopen", download)
    # Reuse an exact offline archive before making any requests.
    assert practical_inputs.load_reference("aml", download=False).n_obs == 2
    path.write_bytes(b"other local fit")
    refit = folder / "refits/aml.h5ad"
    refit.parent.mkdir()
    refit.write_bytes(b"separate refit")
    with pytest.raises(FileNotFoundError, match="download=True"):
        practical_inputs.load_reference("aml", download=False)
    obj = practical_inputs.load_reference("aml")
    obj.obs["sccs_score"] = 1
    assert "sccs_score" not in practical_inputs.load_reference("aml", download=False).obs
    assert downloads == ["https://github.com/mcrewcow/scCS/releases/download/v1.0.2/aml.h5ad"]
    assert path.read_bytes() == b"other local fit"
    assert refit.read_bytes() == b"separate refit"
    cached = folder / "v1.0.2/aml.h5ad"
    assert cached.read_bytes() == content
    cached.write_bytes(b"broken")
    with pytest.raises(ValueError, match="SHA-256"):
        practical_inputs.load_reference("aml")
    assert cached.read_bytes() == b"broken" and len(downloads) == 1
    assert calls == ["aml"]


@pytest.mark.parametrize("case", ["aml", "larry", "chromaffin", "bcell"])
def test_reference_failed_fetch_never_runs_a_refit(aml_fits, monkeypatch, tmp_path, case):
    from io import BytesIO
    from urllib.error import HTTPError

    calls, _ = aml_fits
    folder = tmp_path / "data/practical/v1.0.2"

    def missing(url, timeout):
        assert url.endswith(f"/v1.0.2/{case}.h5ad")
        raise HTTPError(url, 404, "Missing", {}, None)

    monkeypatch.setattr(practical_inputs, "urlopen", missing)
    with pytest.raises(OSError, match="Could not download"):
        practical_inputs.load_reference(case)
    monkeypatch.setattr(practical_inputs, "urlopen", lambda url, timeout: BytesIO(b"truncated"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        practical_inputs.load_reference(case)
    assert not list(folder.iterdir()) and not calls
