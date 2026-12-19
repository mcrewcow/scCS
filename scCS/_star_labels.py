"""Place star labels using the actual renderer after axes and colorbars are laid out."""

import textwrap
import warnings

import numpy as np
from matplotlib.artist import Artist
from matplotlib.text import Text


def _wrap(text, name, width, renderer, *, keep_words=True):
    """Prefer breaks between words, preserving identifiers that fit on one line."""
    text.set_text(name)
    size = text.get_window_extent(renderer)
    if size.width <= width:
        return size
    limit = max(1, int(len(name) * width / size.width))
    if keep_words:
        # Allow a small overrun of the preferred text column for long words.
        # The placement calculation still enforces the actual panel bounds.
        text.set_text(textwrap.fill(name, limit, break_long_words=False))
        size = text.get_window_extent(renderer)
        if size.width <= 1.4 * width:
            return size
    while True:
        text.set_text(textwrap.fill(name, limit, break_on_hyphens=False))
        size = text.get_window_extent(renderer)
        if size.width <= width or limit == 1:
            return size
        limit = max(1, int(limit * width / size.width))


def _label_position(panel, endpoint, arms, size, occupied, pad, clearance):
    """Find the nearest free label center inside the panel in display coordinates."""
    w, h = size.width / 2, size.height / 2
    left, right = panel.x0 + w + pad, panel.x1 - w - pad
    bottom, top = panel.y0 + h + pad, panel.y1 - h - pad
    if left > right or bottom > top:
        return None
    # Include the exact alignment with each endpoint as well as a fine grid.
    x = np.r_[np.clip(endpoint[0], left, right), np.linspace(left, right, 65)]
    y = np.r_[np.clip(endpoint[1], bottom, top), np.linspace(top, bottom, 65)]
    x, y = np.meshgrid(x, y)
    free = np.ones(x.shape, dtype=bool)
    for box in occupied:
        free &= (
            (x + w + pad < box.x0)
            | (x - w - pad > box.x1)
            | (y + h + pad < box.y0)
            | (y - h - pad > box.y1)
        )
    # A line segment and a padded label rectangle intersect only if their
    # projections overlap on x, y and the normal to the segment.
    a, b = w + clearance, h + clearance
    for (x0, y0), (x1, y1) in arms:
        dx, dy = x1 - x0, y1 - y0
        free &= (
            (x + a < min(x0, x1))
            | (x - a > max(x0, x1))
            | (y + b < min(y0, y1))
            | (y - b > max(y0, y1))
            | (abs(dx * (y - y0) - dy * (x - x0)) > abs(dx) * b + abs(dy) * a)
        )
    # Do not assign a label to distant whitespace beside a different arm.
    free &= abs(x - endpoint[0]) <= w + 0.09 * panel.width
    free &= abs(y - endpoint[1]) <= h + 0.09 * panel.height
    if not free.any():
        return None
    distance = (x - endpoint[0]) ** 2 + (y - endpoint[1]) ** 2
    # Resolve nearly equal costs consistently across adjacent panels.
    i = np.argmin(np.where(free, distance.round(5), np.inf))
    return x.flat[i], y.flat[i]


class _StarLabels(Artist):
    """Lay out the ordinary editable Text artists immediately before drawing them."""

    zorder = 3.9

    def __init__(self, ax, root, directions, scale):
        super().__init__()
        self.set_in_layout(False)
        self.ends = np.asarray(list(directions.values())) * scale
        self.labels = []
        for name, end in zip(directions, self.ends):
            label = str(root if name == "__root__" else name)
            text = ax.text(*end, label, ha="center", va="center", fontsize=10, zorder=4)
            text.set_in_layout(False)
            self.labels.append((text, label))

    def draw(self, renderer):
        ax = self.axes
        origin = ax.transData.transform((0, 0))
        ends = ax.transData.transform(self.ends)
        arms = [(origin, end) for end in ends]
        unit = renderer.points_to_pixels(1)
        panel = ax.bbox
        pad = 3 * unit
        clearance = max(7 * unit, 0.031 * panel.width)
        for fontsize in (10, 9, 8, 7):
            occupied = []
            for (text, label), end in zip(self.labels, ends):
                text.set_ha("center")
                text.set_fontsize(fontsize)
                size = _wrap(text, label, panel.width * 0.40, renderer)
                center = _label_position(panel, end, arms, size, occupied, pad, clearance)
                if center is None:
                    break
                text.set_position(ax.transData.inverted().transform(center))
                occupied.append(text.get_window_extent(renderer))
            else:
                return

        self._draw_key(renderer, ends, unit)

    def _draw_key(self, renderer, ends, unit):
        """For crowded stars put the names in a numbered key left of the fork."""
        ax = self.axes
        panel = ax.bbox
        n = len(self.labels)
        midpoint = (n + 1) // 2
        # Keep the root arm free between the two blocks.
        height = panel.height * 0.42 / midpoint
        width = panel.width * 0.43
        for fontsize in (9, 8, 7, 6, 5):
            for i, (text, name) in enumerate(self.labels):
                text.set_fontsize(fontsize)
                text.set_ha("left")
                label = f"{i + 1}. {name}"
                size = _wrap(text, label, width, renderer, keep_words=False)
                if size.height + 1.5 * unit > height or size.width > width:
                    break
                y = panel.y1 - 0.02 * panel.height - (i + 0.5) * height
                if i >= midpoint:
                    y -= 0.12 * panel.height
                text.set_position(ax.transData.inverted().transform((panel.x0 + 3 * unit, y)))
            else:
                break
        else:
            summary = ", ".join(f"{i}. {name}" for i, (_, name) in enumerate(self.labels, 1))
            warnings.warn(
                "Increase the star panel size to show the key for these labels: " + summary,
                UserWarning,
                stacklevel=2,
            )
            for text, _ in self.labels:
                text.set_text("")
        # Draw small identifiers on the outward extension of each arm.
        origin = ax.transData.transform((0, 0))
        for i, point in enumerate(ends):
            offset = origin + 1.15 * (point - origin)
            token = Text(*offset, str(i + 1), fontsize=8, ha="center", va="center")
            token.set_figure(ax.figure)
            token.draw(renderer)
