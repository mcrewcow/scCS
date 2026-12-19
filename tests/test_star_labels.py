"""Check the rendered text and scales, including the four-age retina layout."""

from io import BytesIO
from itertools import combinations

import anndata as ad
import matplotlib
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scCS import MultiScorer, SingleScorer
from scCS._star_labels import _StarLabels


NAMES = [
    "Neurogenic RPC",
    "RGC precursor",
    "Photoreceptor precursor",
    "Amacrine/horizontal precursor",
]


@pytest.fixture
def retina():
    ages = ["E12", "E14", "E16", "E18"]
    obs = pd.DataFrame(
        [
            (age, name, f"{age}_{i}", i / 10 + (0.5 if j else 0.0))
            for age in ages
            for j, name in enumerate(NAMES)
            for i in range(5)
        ],
        columns=["condition", "cluster", "replicate", "order"],
    )
    obs.index = obs.index.astype(str)
    data = ad.AnnData(X=np.linspace(0.0, 4.0, len(obs))[:, None], obs=obs)
    data.var_names = ["Otx2"]
    model = MultiScorer(
        data,
        root=NAMES[0],
        branches=NAMES[1:],
        obs_key="cluster",
        condition_obs_key="condition",
        replicate_obs_key="replicate",
    )
    model.build_embedding(ordering_metric="order", verbose=False)
    transition = sparse.csr_matrix(np.roll(np.eye(len(obs)), 1, axis=1))
    model.fit(transition_matrix=transition, min_transition_coverage=0.0, verbose=False)
    model.score_all_conditions(verbose=False)
    return model


def assert_inside(axis):
    boxes = [t.get_window_extent() for t in axis.texts]
    assert all(axis.bbox.contains(*point) for box in boxes for point in box.get_points())
    assert not any(a.overlaps(b) for a, b in combinations(boxes, 2))
    for obj in axis.collections:
        positions = axis.transData.transform(obj.get_offsets())
        assert not any(box.contains(*p) for p in positions for box in boxes)


def test_expression_grid_preserves_labels_and_scale_after_resize(retina):
    fig = retina.plot_gene_expression_star_grid("Otx2", ncols=2, vmin=0, vmax=4)
    try:
        title = fig.suptitle("Otx2 expression across ages — Photoreceptor precursor")
        panels = [ax for ax in fig.axes if ax.get_title() in retina.conditions]
        assert len(panels) == 4
        for width, height in ((12.4, 10.6), (9, 8)):
            fig.set_size_inches(width, height)
            fig.canvas.draw()
            for ax in panels:
                assert_inside(ax)
                assert [t.get_text().replace("\n", " ") for t in ax.texts] == NAMES
                assert not ax.title.get_window_extent().overlaps(title.get_window_extent())
                assert ax.collections[0].get_clim() == (0.0, 4.0)
        fig.savefig(BytesIO(), format="pdf", bbox_inches="tight")
    finally:
        plt.close(fig)


def test_pooled_categorical_key_is_shared(retina):
    fig = retina.plot_star_grid(color_by="population", ncols=2)
    try:
        fig.canvas.draw()
        (key,) = fig.legends
        assert [text.get_text() for text in key.get_texts()] == NAMES
        for axis in fig.axes:
            assert axis.get_legend() is None
            assert not axis.bbox.overlaps(key.get_window_extent())
            assert_inside(axis)
    finally:
        plt.close(fig)


def test_dense_labels_and_long_identifiers_are_preserved():
    names = [f"LongUnbrokenCellIdentifier{i:02d}Precursor" for i in range(8)]
    directions = SingleScorer._display_arm_directions(names)
    fig, ax = plt.subplots(figsize=(5, 5))
    try:
        ax.set(xlim=(-1.28, 1.28), ylim=(-1.28, 1.28))
        ax.add_artist(_StarLabels(ax, "root", directions, 1))
        fig.canvas.draw()
        assert_inside(ax)
        for text, name in zip(ax.texts, ["root", *names]):
            assert name in text.get_text().replace("\n", "")
    finally:
        plt.close(fig)
