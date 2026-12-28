"""Portable inputs and synthetic samples must stay separate."""

import ast
import hashlib
import json
import logging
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
    data.layers["Ms"] = np.full(data.shape, 2.0)
    data.layers["fit_t"] = np.zeros(data.shape)
    data.obsm["X_umap"] = np.ones((120, 2))
    return data


def test_portable_inputs(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    caplog.set_level(logging.INFO, logger=inputs.__name__)
    monkeypatch.delenv("SCCS_RECOMPUTE_VELOCITY", raising=False)
    monkeypatch.setenv("SCCS_N_JOBS", "2")
    calls = []
    expression = np.arange(120 * 3, dtype=float).reshape(120, 3)

    def fit(dataset, model, n_jobs):
        calls.append((dataset, model, n_jobs))
        data = _example()
        data.X = expression.copy()
        if dataset == "schwann":
            data.obs["cell_type_new"] = data.obs["clusters"]
            data.obs["inverse_cytotrace_pseudotime"] = data.obs["latent_time"]
        return data

    monkeypatch.setattr(inputs, "_fit", fit)
    tut.prepare_inputs()
    assert len(calls) == 3 and calls[0] == ("pancreas", "dynamical", 2)
    assert "fit_t" in inputs.load_tutorial_cache("pancreas").layers
    assert "Saved full fit data/scCS_cache/pancreas_dynamical.h5ad" in caplog.text
    assert "Saved compact input data/scCS_ready/pancreas_dynamical.h5ad" in caplog.text
    assert "neighbors=20260714" in caplog.text and "Leiden=0" in caplog.text
    assert "dependencies=" in caplog.text and str(tmp_path) not in caplog.text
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
    # A valid compact pair must no longer hide a notebook refit, even from the CLI.
    expression += 10
    monkeypatch.setenv("SCCS_RECOMPUTE_VELOCITY", "1")
    tut.schwann(model="deterministic")
    monkeypatch.delenv("SCCS_RECOMPUTE_VELOCITY")
    assert calls[-1] == ("schwann", "deterministic", 2)
    monkeypatch.chdir(tmp_path)
    np.testing.assert_array_equal(tut.schwann(model="deterministic").X, expression)
    np.testing.assert_array_equal(tut.schwann().X, expression - 10)
    full = inputs.load_tutorial_cache("schwann", "deterministic")
    np.testing.assert_array_equal(full.X, expression)
    assert "fit_t" in full.layers
    monkeypatch.chdir(tmp_path / "tutorials")
    checksum = tmp_path / inputs.READY_DIR / "pancreas_dynamical.sha256"
    checksum.write_text("abc")
    with pytest.raises(ValueError, match="checksum"):
        tut.pancreas()
    assert checksum.read_text() == "abc"
    tut.pancreas(refit=True, n_jobs=1)
    assert calls[-1] == ("pancreas", "dynamical", 1) and len(calls) == 5
    np.testing.assert_array_equal(tut.pancreas().X, expression)
    assert not (Path.cwd() / "data").exists()
    monkeypatch.chdir(tmp_path)
    caplog.clear()
    np.testing.assert_array_equal(tut.pancreas().X, expression)
    assert "Loaded compact input" in caplog.text and checksum.read_text().split()[0] in caplog.text
    # Force a full-fit lookup to check the notebook refreshed both copies.
    np.testing.assert_array_equal(tut.pancreas(ready_dir="other", fetch_ready=False).X, expression)
    assert len(calls) == 5


@pytest.mark.parametrize("missing", ["X", "Ms"])
def test_incomplete_refit_preserves_previous_inputs(tmp_path, monkeypatch, missing):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SCCS_RECOMPUTE_VELOCITY", raising=False)
    monkeypatch.setattr(inputs, "_fit", lambda *args: _example())
    tut.pancreas(refit=True, ready_dir="prepared")
    assert not (tmp_path / inputs.READY_DIR).exists()
    snapshots = {path: path.read_bytes() for path in tmp_path.rglob("*") if path.is_file()}
    assert len(snapshots) == 3
    bad = _example()
    if missing == "X":
        bad.X = None
    else:
        del bad.layers["Ms"]
    monkeypatch.setattr(inputs, "_fit", lambda *args: bad)
    with pytest.raises(ValueError, match="Incomplete"):
        tut.pancreas(refit=True, ready_dir="prepared")
    for path, content in snapshots.items():
        assert path.read_bytes() == content


def test_legacy_cache_reuse_from_notebook_directory(tmp_path, monkeypatch):
    (tmp_path / "scCS").mkdir()
    (tmp_path / "scCS/__init__.py").touch()
    (tmp_path / "pyproject.toml").touch()
    (tmp_path / "tutorials").mkdir()
    monkeypatch.chdir(tmp_path / "tutorials")
    monkeypatch.delenv("SCCS_RECOMPUTE_VELOCITY", raising=False)
    inputs.save_tutorial_cache(_example(), "pancreas")
    assert tut.pancreas(fetch_ready=False).shape == (120, 3)
    assert not (tmp_path / "data").exists()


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
    notebooks = sorted(folder.glob("[0-9][0-9]_*.ipynb"))
    assert notebooks
    assert [p.name for p in notebooks] == sorted(
        p.name for p in (root / "docs/tutorials").glob("[0-9][0-9]_*.ipynb")
    )
    for notebook in notebooks:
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


def test_release_download_checked_before_use(tmp_path, monkeypatch, caplog):
    from io import BytesIO
    from urllib.error import HTTPError

    monkeypatch.chdir(tmp_path)
    caplog.set_level(logging.INFO, logger=inputs.__name__)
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
    assert "Downloaded compact input" in caplog.text
    assert hashlib.sha256(payload).hexdigest() in caplog.text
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
