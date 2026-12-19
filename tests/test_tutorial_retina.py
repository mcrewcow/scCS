"""Offline checks for the fitted input and the six-library design in tutorial 25."""

import hashlib
import io

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from scCS.tutorials import retina


def test_verified_download_and_offline_reuse(tmp_path, monkeypatch):
    filename = tmp_path / "fixture.h5ad"
    obj = ad.AnnData(np.arange(6, dtype=float).reshape(3, 2))
    for layer in ("fit_tau", "fit_tau_", "velocity_u", "velocity", "fit_t"):
        obj.layers[layer] = np.ones(obj.shape)
    obj.obsp["T_sccs_velocity"] = np.eye(obj.n_obs)
    obj.write_h5ad(filename)
    content = filename.read_bytes()
    monkeypatch.setattr(retina, "FITTED_SHA256", hashlib.sha256(content).hexdigest())
    monkeypatch.setenv("SCCS_CLARK_DIR", str(tmp_path / "data"))
    calls = []

    def download(url, timeout):
        calls.append(url)
        return io.BytesIO(content)

    monkeypatch.setattr(retina, "urlopen", download)
    with pytest.raises(FileNotFoundError, match="download=True"):
        retina.load()
    assert retina.load(download=True).shape == (3, 2)
    assert retina.load(download=True).shape == (3, 2)
    compact = retina.load()
    assert compact.shape == (3, 2)
    # AnnData 0.13+ also lists X under the None key.
    assert set(compact.layers) - {None} == {"velocity", "fit_t"}
    np.testing.assert_array_equal(compact.X, obj.X)
    np.testing.assert_equal(compact.obsp["T_sccs_velocity"], np.eye(3))
    assert set(retina.load(compact=False).layers) == set(obj.layers)
    assert calls == [retina.FITTED_URL]

    path = retina.data_directory() / retina.FITTED_FILE
    path.write_bytes(b"other local data")
    with pytest.raises(ValueError, match="SHA-256"):
        retina.load(download=True)
    assert path.read_bytes() == b"other local data"
    assert calls == [retina.FITTED_URL]


def test_failed_download_leaves_no_partial_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(retina, "urlopen", lambda *a, **kw: io.BytesIO(b"truncated"))
    with pytest.raises(ValueError, match="SHA-256"):
        retina.load(tmp_path, download=True)
    assert not list(tmp_path.iterdir())


def test_library_weighting_and_missing_replicates():
    labels = ["E12", "E14_rep1", "E14_rep1", "E14_rep2", "E16", "E18_rep2"]
    cells = pd.DataFrame(
        {
            "sample": labels,
            "scope": "pooled",
            "fate": "RGC",
            "cell_id": np.arange(len(labels)),
            "defined": True,
            **{key: 0.5 for key in retina.METRICS},
            "CFA": [0.4, 1.0, 1.0, 0.0, 0.6, 0.7],
        }
    )
    support = pd.DataFrame({"RGC": 1}, index=list(retina.LIB_AGE))
    lib = retina.library_scores(cells, support, ["RGC"])
    age = retina.age_summary(lib).loc["pooled"]
    assert age.at[("E14", "RGC"), "CFA"] == 0.5
    assert age.at[("E14", "RGC"), "n_roots"] == 3
    assert np.isnan(age.at[("E18", "RGC"), "CFA"])
    pooled = lib.loc[lib.scope == "pooled"]
    reason = retina.ineligible_reason(pooled, retina.AGES, "CFA", "RGC")
    assert "E12 has 1 library" in reason
    assert "E18_rep3" in reason
    assert retina.pairwise_affinity(pooled, age, ["RGC"]).pvalue.isna().all()


def test_pairwise_eligibility_uses_libraries():
    lib = pd.DataFrame(
        {
            "sample": list(retina.LIB_AGE),
            "timepoint": list(retina.LIB_AGE.values()),
            "fate": "RGC",
            "CFA": [0.7, 0.5, 0.6, 0.4, 0.2, 0.3],
        }
    )
    stage = lib.groupby(["timepoint", "fate"])[["CFA"]].mean()
    results = retina.pairwise_affinity(lib, stage, ["RGC"])
    assert len(results) == 6
    tested = results.loc[results.pvalue.notna()]
    assert list(tested.condition_a) == ["E14"]
    assert list(tested.condition_b) == ["E18"]
    assert tested.iloc[0].effect_b_minus_a == pytest.approx(-0.3)
    assert tested.iloc[0].minimum_attainable_pvalue == pytest.approx(1 / 3)


def test_scored_object_preserves_escaped_endpoint(tmp_path):
    from scipy import sparse
    from scCS import MultiScorer

    fates = ["RGC", "PR", "AC/HC"]
    obs = pd.DataFrame(
        [
            dict(sample=sample, timepoint=age, cell_type=label, velocity_pseudotime=pt)
            for sample, age in retina.LIB_AGE.items()
            for label, pt in zip(["RPC", "RPC", *fates], [0.1, 0.4, 0.7, 0.8, 0.9])
        ]
    )
    obs.index = [f"cell_{i}" for i in range(len(obs))]
    v = ad.AnnData(np.ones((len(obs), 2)), obs=obs)
    block = np.eye(5)
    block[:2] = [0, 0, 0.5, 0.3, 0.2]
    graph = sparse.block_diag([block] * len(retina.LIB_AGE), format="csr")
    v.uns["velocity_graph"] = graph
    model = MultiScorer(
        v,
        root="RPC",
        branches=fates,
        obs_key="cell_type",
        condition_obs_key="timepoint",
        replicate_obs_key="sample",
        condition_order=retina.AGES,
    )
    retina.check_preflight(model, model.preflight(ordering_metric="velocity_pseudotime"))
    model.build_embedding(
        ordering_metric="velocity_pseudotime",
        cache_subset=False,
        write_to_adata=False,
        verbose=False,
    )
    model.fit(
        transition_matrix=graph,
        scoring_mode="future_fate",
        verbose=False,
        future_fate_options={"effective_horizon": 64, "min_anchor_cells": v.n_obs},
    )
    with pytest.warns(RuntimeWarning, match="biological replicates"):
        assert list(retina.score_roots(model)) == retina.AGES
    scores = retina.root_table(model)
    assert len(scores) == 2 * len(fates) * len(retina.LIB_AGE)
    np.testing.assert_allclose(scores.loc[scores.fate == "AC/HC", "CFA"], 0.2)
    saved = ad.read_h5ad(retina.save_scored(model, tmp_path, horizon=64))
    assert list(saved.uns["retina_analysis"]["fates"]) == fates
    assert "AC%2FHC" in saved.uns["sccs_retina"]["future_fate"]["anchor_state_indices"]
