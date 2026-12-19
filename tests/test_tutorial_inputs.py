"""Portable inputs and synthetic samples must stay separate."""

import ast
import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from scCS import tutorials as tut
from scCS.tutorials import demo, inputs


def _example():
    data = ad.AnnData(np.ones((120, 3)))
    data.obs["clusters"] = ["root"] * 80 + ["A"] * 20 + ["B"] * 20
    data.obs["latent_time"] = np.r_[np.linspace(0, 0.5, 80), np.tile(np.linspace(0.6, 1, 20), 2)]
    t = np.eye(120)
    t[:80] = 0
    t[:80, [99, 119]] = 0.5
    data.uns["velocity_graph"] = sparse.csr_matrix(t)
    data.layers["velocity"] = np.ones(data.shape)
    data.layers["fit_t"] = np.zeros(data.shape)
    data.obsm["X_umap"] = np.ones((120, 2))
    return data


def test_portable_inputs(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SCCS_RECOMPUTE_VELOCITY", raising=False)
    monkeypatch.setenv("SCCS_N_JOBS", "2")
    calls = []
    expression = np.arange(120 * 3, dtype=float).reshape(120, 3)

    def fit(dataset, model, n_jobs):
        calls.append((dataset, model, n_jobs))
        data = _example()
        data.X = expression.copy()
        data.layers["Ms"] = np.full(data.shape, 2.0)
        if dataset == "schwann":
            data.obs["cell_type_new"] = data.obs["clusters"]
            data.obs["inverse_cytotrace_pseudotime"] = data.obs["latent_time"]
        return data

    monkeypatch.setattr(inputs, "_fit", fit)
    tut.prepare_inputs()
    assert len(calls) == 3 and calls[0] == ("pancreas", "dynamical", 2)
    assert "fit_t" in inputs.load_tutorial_cache("pancreas").layers
    (tmp_path / "scCS").mkdir()
    (tmp_path / "scCS/__init__.py").touch()
    (tmp_path / "pyproject.toml").touch()
    (tmp_path / "tutorials").mkdir()
    monkeypatch.chdir(tmp_path / "tutorials")
    a = tut.pancreas()
    schwann = tut.schwann(model="deterministic")
    for loaded in (a, schwann, tut.schwann(model="dynamical")):
        np.testing.assert_array_equal(loaded.X, expression)
        assert set(loaded.layers) - {None} == {"velocity", "Ms"}
    a.obs["condition"] = "test"
    assert "condition" not in tut.pancreas().obs
    assert "cell_type_new" in schwann.obs
    assert len(calls) == 3
    with pytest.raises(ValueError, match="model"):
        tut.schwann(model="invalid")
    checksum = tmp_path / inputs.READY_DIR / "pancreas_dynamical.sha256"
    checksum.write_text("abc")
    with pytest.raises(ValueError, match="checksum"):
        tut.pancreas()
    tut.pancreas(refit=True, n_jobs=1)
    assert calls[-1] == ("pancreas", "dynamical", 1) and len(calls) == 4


def test_demo_integrity(monkeypatch, tmp_path):
    a = _example()
    original = a.uns["velocity_graph"].copy()
    monkeypatch.setattr(demo, "get_scvelo_transition_matrix", lambda x: x.uns["velocity_graph"])
    settings = dict(
        root="root",
        branches=["A", "B"],
        obs_key="clusters",
        ordering_key="latent_time",
        target_fate="B",
        log_shifts={"control": 0.0, "treated": 1.25},
        replicates=2,
        replicate_sd=0,
        future_fate_options={"min_anchor_cells": 2},
    )
    transition = tut.simulate_conditions(a, **settings)
    assert (original != a.uns["velocity_graph"]).nnz == 0
    np.testing.assert_array_equal(transition.nonzero(), original.nonzero())
    np.testing.assert_allclose(transition.sum(axis=1), 1)
    np.testing.assert_allclose(transition[80:].toarray(), original[80:].toarray())
    treated = a.obs.condition.eq("treated").to_numpy()[:80]
    assert treated.sum() == 40
    target = transition[:80, 119].toarray().ravel()
    np.testing.assert_allclose(target[~treated], 0.5)
    np.testing.assert_allclose(target[treated], 1 / (1 + np.exp(-1.25)))
    assert a.obs.sample_id.value_counts().eq(30).all()
    b = _example()
    assert (tut.simulate_conditions(b, **settings) != transition).nnz == 0
    pd.testing.assert_frame_equal(a.obs, b.obs)
    a.write_h5ad(tmp_path / "demo.h5ad")
    fresh = ad.read_h5ad(tmp_path / "demo.h5ad")
    assert fresh.uns["sccs_demo"]["synthetic"]
    assert (fresh.obsp["sccs_demo_transition"] != transition).nnz == 0
    for key in ("sample_id", "condition"):
        study = _example()
        study.obs[key] = "observed"
        with pytest.raises(ValueError, match="overwrite"):
            tut.simulate_conditions(study, **settings)
        assert study.obs[key].eq("observed").all()


def test_tutorial_sources_stay_in_sync():
    root = Path(__file__).resolve().parents[1]
    folder = root / "tutorials"
    if not folder.is_dir():
        pytest.skip("The source distribution excludes notebooks.")
    for notebook in folder.glob("[0-9][0-9]_*.ipynb"):
        assert notebook.read_bytes() == (root / "docs/tutorials" / notebook.name).read_bytes()
        for cell in json.loads(notebook.read_text(encoding="utf-8"))["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                assert "Version(scCS.__version__)" not in source
                if "sccs-prep" in cell["metadata"].get("tags", []):
                    assert cell["metadata"]["jupyter"]["source_hidden"] is True
                assert "SCCS_N_JOBS" not in source
                assert not any(
                    isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    for node in ast.walk(ast.parse(source))
                ), notebook.name
                assert all(out["output_type"] != "error" for out in cell["outputs"])


def test_affinity_and_absolute_contribution_are_distinct_demo_targets(monkeypatch):
    """The Schwann demo uses conditional identity, the pancreas demo absolute reach."""
    monkeypatch.setattr(demo, "get_scvelo_transition_matrix", lambda x: x.uns["velocity_graph"])
    # Row 0 points equally to terminal A and to a cell reaching both fates.
    # That intermediate destination has affinity 1/2 but discounted contribution < 1/2.
    graphs = {}
    for metric in ("affinity", "contribution"):
        a = _example()
        t = a.uns["velocity_graph"].tolil()
        t[0, 119] = 0
        t[0, 1] = 0.5
        a.uns["velocity_graph"] = t.tocsr()
        graphs[metric] = tut.simulate_conditions(
            a,
            root="root",
            branches=["A", "B"],
            obs_key="clusters",
            ordering_key="latent_time",
            target_fate="B",
            log_shifts={"first": 1.0, "second": 1.0},
            replicates=2,
            replicate_sd=0,
            future_fate_options={"min_anchor_cells": 2, "effective_horizon": 4},
            destination_metric=metric,
        )
        assert a.uns["sccs_demo"]["destination_metric"] == metric
    assert graphs["affinity"][0, 1] == pytest.approx(1 / (1 + np.exp(-0.5)))
    assert graphs["affinity"][0, 1] > graphs["contribution"][0, 1] > 0.5


def test_release_download_checked_before_use(tmp_path, monkeypatch):
    import hashlib
    from io import BytesIO
    from urllib.error import HTTPError

    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SCCS_RECOMPUTE_VELOCITY", raising=False)
    path = tmp_path / inputs.READY_DIR / "pancreas_dynamical.h5ad"
    a = _example()
    a.uns["sccs_tutorial_cache"] = inputs.cache_signature("pancreas")
    a.write_h5ad("source.h5ad")
    payload = Path("source.h5ad").read_bytes()
    monkeypatch.setitem(inputs._ASSET_SHA256, path.name, hashlib.sha256(payload).hexdigest())
    calls = []

    def fetch(url, timeout):
        calls.append(url)
        return BytesIO(payload)

    monkeypatch.setattr(inputs, "urlopen", fetch)
    assert tut.pancreas().shape == a.shape
    assert path.read_bytes() == payload and path.with_suffix(".sha256").is_file()
    assert tut.pancreas().shape == a.shape
    assert calls == [inputs._RELEASE + "/" + path.name]

    path.unlink()
    path.with_suffix(".sha256").unlink()
    monkeypatch.setattr(inputs, "urlopen", lambda *args, **kwargs: BytesIO(b"truncated"))
    with pytest.raises(ValueError, match="checksum"):
        tut.pancreas()
    assert not path.exists() and not path.with_suffix(".sha256").exists()

    def missing(url, timeout):
        raise HTTPError(url, 404, "missing", {}, None)

    monkeypatch.setattr(inputs, "urlopen", missing)
    monkeypatch.setattr(inputs, "_fit", lambda *args: _example())
    assert tut.pancreas().shape == a.shape
    assert not path.exists()
