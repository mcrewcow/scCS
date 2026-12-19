"""Regression test for the densely labelled association plots in tutorials 10–11."""

from itertools import combinations

from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.text import Text
import numpy as np
import pandas as pd

from scCS.tutorials import label_association_extremes


def test_volcano_labels_keep_both_tails_separate_at_tied_heights():
    table = pd.DataFrame({
        "gene": [f"Gene{i}" for i in range(40)],
        "effect": np.linspace(-0.4, 0.4, 40),
        "pvalue_adj": np.repeat(1e-5, 40),
    })
    fig = Figure(figsize=(6, 5))
    canvas = FigureCanvasAgg(fig)
    ax = fig.subplots()
    ax.scatter(table.effect, -np.log10(table.pvalue_adj))
    label_association_extremes(ax, table)
    canvas.draw()
    expected = pd.concat([table.tail(12), table.head(12)])
    assert {text.get_text() for text in ax.texts} == set(expected.gene)
    assert {text.xy for text in ax.texts} == {(x, 5.0) for x in expected.effect}
    boxes = [Text.get_window_extent(text, canvas.get_renderer()) for text in ax.texts]
    assert not any(a.overlaps(b) for a, b in combinations(boxes, 2))
    assert all(ax.bbox.contains(x, y) for box in boxes for x, y in box.get_points())
