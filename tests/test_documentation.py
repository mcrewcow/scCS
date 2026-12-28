"""Check public API coverage and the actual sensitivity cells in the source tree."""

import json
from pathlib import Path
import re

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

import scCS
from scCS import tutorials

ROOT = Path(__file__).resolve().parents[1]
pytestmark = pytest.mark.skipif(
    not (ROOT / "docs/api_advanced.rst").is_file(),
    reason="Documentation and notebooks are available in the source checkout.",
)


def test_reference_covers_public_api():
    source = (ROOT / "docs/api_advanced.rst").read_text(encoding="utf-8")
    names = re.findall(
        r"^\.\. auto(?:class|function):: scCS\.(\w+)$", source, re.MULTILINE
    )
    public = set(scCS.__all__) - {"__version__"}
    assert set(names) == public
    assert len(names) == len(public)


@pytest.mark.parametrize("number", ["01", "02"])
def test_sensitivity_cell_keeps_the_primary_fit(monkeypatch, tmp_path, number):
    path = next((ROOT / "tutorials").glob(f"{number}_*.ipynb"))
    notebook = json.loads(path.read_text(encoding="utf-8"))
    [cell] = [
        "".join(c["source"])
        for c in notebook["cells"]
        if c["cell_type"] == "code"
        and "tut.sensitivity_summary(" in "".join(c["source"])
    ]
    labels = ["root"] * 2 + ["A"] * 12 + ["B"] * 12
    obs = pd.DataFrame(
        {"type": labels, "time": [0.0, 0.1] + list(np.linspace(0.3, 1.0, 12)) * 2},
        index=[f"cell_{i}" for i in range(len(labels))],
    )
    adata = ad.AnnData(np.ones((len(obs), 1)), obs=obs)
    graph = np.eye(len(obs))
    graph[:2] = 0.4 * graph[13] + 0.6 * graph[25]
    monkeypatch.setattr(
        "scCS.single.get_scvelo_transition_matrix", lambda _: sparse.csr_matrix(graph)
    )
    scorer = scCS.SingleScorer(adata, root="root", branches=["A", "B"], obs_key="type")
    scorer.build_embedding(ordering_metric="time", cache_subset=False, verbose=False)
    options = {"effective_horizon": 64, "anchor_quantile": 0.90, "min_anchor_cells": 2}
    scorer.fit(scoring_mode="future_fate", future_fate_options=options, verbose=False)
    primary = scorer.score(verbose=False)
    ns = dict(
        scCS=scCS,
        tut=tutorials,
        adata=adata,
        scorer=scorer,
        result=primary,
        ROOT="root",
        FATES=["A", "B"],
        ORDERING_KEY="time",
        FUTURE_OPTIONS=options,
        OUTPUT_DIR=tmp_path,
        display=lambda _: None,
    )
    exec(compile(cell, str(path), "exec"), ns)
    assert len(ns["sensitivity"]) == 9
    assert ns["result"] is scorer.result is primary
    assert scorer.score(write_to_adata=False, verbose=False).effective_horizon == 64
    assert adata.uns["sccs_v08"]["future_fate"]["anchor_quantile"] == 0.90
    np.testing.assert_allclose(
        adata.obs["sccs_future_fate_reach"], primary.future_fate_reach
    )
