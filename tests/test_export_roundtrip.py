"""Round-trip and repeated-export checks for DFFP results."""

from urllib.parse import unquote

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from scCS import SingleScorer


def _example(fates=("A", "B")):
    obs = pd.DataFrame(
        {
            "label": ["root"] * 2 + [fates[0]] * 2 + [fates[1]] * 2 + ["other"],
            "time": [0, 0.1, 0.9, 1, 0.9, 1, 0.1],
        },
        index=list("abcdefg"),
    )
    adata = ad.AnnData(np.ones((7, 2)), obs=obs)
    scorer = SingleScorer(adata, root="root", branches=list(fates), obs_key="label")
    scorer.build_embedding(ordering_metric="time", verbose=False)
    matrix = np.eye(7)
    matrix[:2] = 0
    matrix[:2, 2] = [0.1, 0.6]
    matrix[:2, 4] = [0.1, 0.3]
    matrix[:2, 6] = [0.8, 0.1]
    matrix[6] = matrix[2]
    return adata, scorer, matrix


def test_export_after_removing_competitor(tmp_path):
    adata, scorer, matrix = _example()
    adata.obsm["unrelated"] = np.ones((7, 1))
    scorer.fit(
        matrix,
        scoring_mode="future_fate",
        future_fate_options={"competing_outcomes": {"X": [6]}},
        verbose=False,
    )
    scorer.score(verbose=False)
    key = "sccs_competing_outcome_probability"
    assert adata.obsm[key][0, 0] > 0
    scorer.fit(matrix, scoring_mode="future_fate", verbose=False)
    result = scorer.score(verbose=False)
    assert result.competing_reach[0] == 0
    assert key not in adata.obsm
    path = tmp_path / "refit.h5ad"
    adata.write_h5ad(path)
    saved = ad.read_h5ad(path)
    assert key not in saved.obsm
    np.testing.assert_array_equal(saved.obsm["unrelated"], np.ones((7, 1)))
    assert saved.obs.loc["a", "sccs_competing_fate_reach"] == 0
    assert set(saved.uns["sccs_v08"]["future_fate"]["anchor_cell_ids"]) == {"A", "B"}


@pytest.mark.parametrize("compact", [False, True])
@pytest.mark.parametrize(
    "fates, competitor, keys",
    [
        (("A", "A/B"), "A%2FB", ["A", "A%2FB", "A%252FB"]),
        (("A/B", "A%2FB"), "/other/", ["A%2FB", "A%252FB", "%2Fother%2F"]),
        ((".", ".."), "X", ["%2E", "%2E%2E", "X"]),
    ],
)
def test_h5ad_anchor_keys_preserve_identity(tmp_path, compact, fates, competitor, keys):
    adata, scorer, matrix = _example(fates)
    scorer.fit(
        matrix,
        scoring_mode="future_fate",
        future_fate_options={"competing_outcomes": {competitor: [6]}},
        verbose=False,
    )
    result = scorer.score(compact_metadata=compact, verbose=False)
    # Re-export must never encode already escaped keys a second time.
    result.write_to_adata(adata, compact_metadata=compact)
    path = tmp_path / "fates.h5ad"
    adata.write_h5ad(path)
    saved = ad.read_h5ad(path)
    model = saved.uns["sccs_v08"]["future_fate"]
    assert list(model["fate_names"]) == list(fates)
    assert list(model["outcome_names"]) == [*fates, competitor]
    assert list(model["anchor_keys"]) == keys
    assert tuple(map(unquote, keys)) == result.outcome_names
    assert list(result.anchor_diagnostics_frame().fate) == list(fates)
    assert set(model["anchor_diagnostics"]) == set(keys[:2])
    assert set(model["anchor_cell_ids"]) == set(model["anchor_state_indices"]) == set(keys)
    for column, key in enumerate(keys):
        indices = np.flatnonzero(result.outcome_anchor_mask[:, column])
        np.testing.assert_array_equal(model["anchor_state_indices"][key], indices)
        np.testing.assert_array_equal(model["anchor_cell_ids"][key], adata.obs_names[indices])
        if column < 2:
            assert model["anchor_diagnostics"][key]["n_anchors"] == len(indices)
