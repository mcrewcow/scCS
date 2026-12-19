"""Illustrations and paired sensitivity summaries for tutorials 07–09."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_excursion(transition, states):
    """Draw the five-state leave-and-return example from tutorial 07."""
    positions = [(-1.5, 0), (0, 0), (1.4, 0.8), (-0.4, 1.2), (1.4, -0.8)]
    colors = ["#4c78a8", "#4c78a8", "#f58518", "#9d9da1", "#54a24b"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for source, target in zip(*transition.nonzero()):
        if source == target:
            continue
        ax.annotate(
            "",
            xy=positions[target],
            xytext=positions[source],
            arrowprops=dict(
                arrowstyle="->",
                linewidth=1.5 + 2 * transition[source, target],
                alpha=0.8,
                color="0.25",
                shrinkA=16,
                shrinkB=16,
            ),
        )
    for (x, y), name, color in zip(positions, states, colors):
        ax.scatter(x, y, s=550, color=color, edgecolor="black", zorder=3)
        if name == "outside":
            ax.annotate(name, (x, y), (20, 0), textcoords="offset points", va="center")
        else:
            ax.text(x, y - 0.17, name, ha="center", va="top")
    ax.set_title("The source graph allows a path to leave and return")
    ax.set_axis_off()
    fig.tight_layout()
    plt.show()


def plot_straightening(t, source_y):
    """Contrast local directions on the source curve and standardized display ray."""
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for ax, y in zip(axes, [source_y, np.zeros_like(t)]):
        ax.plot(t, y, linewidth=2.5)
        ax.quiver(
            t[::7],
            y[::7],
            np.gradient(t)[::7],
            np.gradient(y)[::7],
            angles="xy",
            scale_units="xy",
            scale=0.13,
            width=0.005,
        )
    axes[0].set(
        title="Original source manifold", xlabel="source component 1", ylabel="source component 2"
    )
    axes[1].set(title="Standardized straight display branch", xlabel="display ordering", yticks=[])
    fig.suptitle("Straightening the display changes local directions", y=1.02)
    fig.tight_layout()
    plt.show()


def plot_properties(comparison):
    """Render the qualitative criteria in tutorial 07 as a labeled matrix."""
    fig, ax = plt.subplots(figsize=(10, 5.8))
    image = ax.imshow(comparison.to_numpy(), vmin=0, vmax=1, cmap="Blues", aspect="auto")
    ax.set_xticks(np.arange(comparison.shape[1]), comparison.columns, rotation=30, ha="right")
    ax.set_yticks(np.arange(comparison.shape[0]), comparison.index)
    for (row, column), present in np.ndenumerate(comparison.to_numpy()):
        ax.text(
            column,
            row,
            "yes" if present else "no",
            ha="center",
            va="center",
            color="white" if present else "black",
        )
    ax.set_title("Properties of the evaluated formulations")
    fig.colorbar(image, ax=ax, label="property present")
    fig.tight_layout()
    plt.show()


def branch_examples(t):
    """Four schematic trajectories with prescribed affinity, reach and flux.

    The illustrative specificity values are assigned for the interpretation
    map. They do not estimate entropy from one annotated-fate affinity.
    """
    archetypes = {
        "clean forward": {
            "x": t,
            "y": np.zeros_like(t),
            "flux": 0.08 + 0.02 * np.sin(np.pi * t),
            "affinity": 0.90 + 0.05 * t,
            "reach": 0.55 + 0.35 * t,
        },
        "retrograde fate": {
            "x": t,
            "y": 0.05 * np.sin(np.pi * t),
            "flux": -0.04 - 0.10 * t,
            "affinity": 0.82 + 0.10 * t,
            "reach": 0.45 + 0.30 * t,
        },
        "turning branch": {
            "x": t,
            "y": 0.45 * np.sin(np.pi * t),
            "flux": 0.11 * np.cos(np.pi * t),
            "affinity": 0.78 + 0.08 * np.sin(np.pi * t),
            "reach": 0.40 + 0.40 * t,
        },
        "loop-like branch": {
            "x": 0.55 + 0.38 * np.cos(2 * np.pi * t),
            "y": 0.38 * np.sin(2 * np.pi * t),
            "flux": 0.13 * np.cos(2 * np.pi * t),
            "affinity": 0.74 + 0.12 * np.cos(np.pi * (t - 0.5)),
            "reach": 0.35 + 0.35 * t,
        },
    }
    for values in archetypes.values():
        values["specificity"] = np.clip(0.15 + 0.85 * (values["affinity"] - 0.25) / 0.75, 0, 1)
    return archetypes


def plot_branch_motion(archetypes):
    """Draw local tangents, reversing the retrograde arrows. Use a common flux scale."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), layout="constrained")
    limit = max(np.max(np.abs(values["flux"])) for values in archetypes.values())
    for axis, (name, values) in zip(axes.ravel(), archetypes.items()):
        x, y = values["x"], values["y"]
        sign = -1 if name == "retrograde fate" else 1
        axis.plot(x, y, linewidth=1.6, color="0.7", zorder=1)
        arrows = axis.quiver(
            x[::8],
            y[::8],
            sign * np.gradient(x)[::8],
            sign * np.gradient(y)[::8],
            values["flux"][::8],
            cmap="coolwarm",
            clim=(-limit, limit),
            angles="xy",
            scale_units="xy",
            scale=0.15,
            width=0.008,
            headwidth=4.5,
            headlength=5,
            pivot="middle",
            zorder=3,
        )
        axis.set(title=name, xlabel="source component 1", ylabel="source component 2")
        axis.set(xlim=(-0.08, 1.08), ylim=(-0.46, 0.55))
        axis.set_aspect("equal", adjustable="box")
    fig.colorbar(arrows, ax=axes.ravel().tolist(), label="Signed Ordering Flux")
    fig.suptitle("Four movement patterns within annotated fates")
    plt.show()


def plot_angles(angle_samples):
    """Plot normalized circular histograms of signed display angles."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 10), subplot_kw={"projection": "polar"})
    bins = np.linspace(-np.pi, np.pi, 25)
    for axis, (name, degrees) in zip(axes.ravel(), angle_samples.items()):
        radians = np.deg2rad(((degrees + 180) % 360) - 180)
        counts, edges = np.histogram(radians, bins=bins)
        centers = 0.5 * (edges[:-1] + edges[1:])
        axis.bar(centers, counts / max(counts.max(), 1), width=np.diff(edges), alpha=0.8)
        axis.set_theta_zero_location("E")
        axis.set_theta_direction(1)
        axis.set_title(name, pad=18)
        axis.set_yticklabels([])
    fig.suptitle("Branch-relative display-velocity profiles", y=1.01)
    fig.tight_layout()
    plt.show()


def _root_indices(left, right):
    """Match jointly annotated root cells with a common fate order."""
    if tuple(left.fate_names) != tuple(right.fate_names):
        raise ValueError("Use the same ordered fates for both fits.")
    left_ids = pd.Index(left.cell_ids)
    right_ids = pd.Index(right.cell_ids)
    common = left_ids[left.root_mask].intersection(right_ids[right.root_mask], sort=False)
    if not len(common):
        raise ValueError("The two fits have no root cells in common.")
    return left_ids.get_indexer(common), right_ids.get_indexer(common)


def root_js(left, right):
    """Jensen–Shannon divergence in bits for matching, jointly defined root cells."""
    from scCS.tutorials import row_js

    i, j = _root_indices(left, right)
    return row_js(left.future_fate_affinity[i], right.future_fate_affinity[j])


def _contrasts(fits):
    baseline = fits["reference"]
    longer = fits["longer"]
    early = fits["earlier"]
    late = fits["later"]
    return [
        (
            f"h{baseline.effective_horizon} vs h{longer.effective_horizon}",
            root_js(baseline, longer),
        ),
        (f"q{early.anchor_quantile:.2f} vs q{late.anchor_quantile:.2f}", root_js(early, late)),
    ]


def sensitivity_checks(
    runs,
    deterministic,
    dynamical,
    *,
    max_js=0.05,
    min_coverage=0.8,
    max_model_js=0.10,
    min_flux_rho=0.8,
):
    """Return checks for the horizon, anchor and Schwann comparisons in tutorial 09."""
    rows = []

    def record(label, value, passed=None):
        status = "INFO" if passed is None else ("PASS" if passed else "REVIEW")
        rows.append({"criterion": label, "value": value, "status": status})

    for source, fits in runs.items():
        for label, divergence in _contrasts(fits):
            median = np.nanmedian(divergence)
            record(f"{source}: root CFA stable {label}", median, median <= max_js)
        baseline = fits["reference"]
        coverage = np.mean(baseline.affinity_defined[baseline.root_mask])
        record(f"{source}: root CFA coverage", coverage, coverage >= min_coverage)

    i, j = _root_indices(deterministic, dynamical)
    affinity_js = np.nanmean(root_js(deterministic, dynamical))
    prefix = "Schwann deterministic/dynamical"
    record(f"{prefix} CFA agreement", affinity_js, affinity_js <= max_model_js)
    for name, field in [("SOF", "signed_ordering_flux"), ("FFS", "future_fate_specificity")]:
        x, y = getattr(deterministic, field)[i], getattr(dynamical, field)[j]
        rho = pd.Series(x).corr(pd.Series(y), method="spearman")
        record(f"{prefix} {name} agreement", rho, rho >= min_flux_rho if name == "SOF" else None)
    return pd.DataFrame(rows)


def plot_sensitivity(runs, *, max_js=0.05):
    """Compare paired root divergences on the supplied horizon and anchor settings."""
    fig, axes = plt.subplots(2, len(runs), figsize=(6 * len(runs), 10), squeeze=False)
    for col, (source, fits) in enumerate(runs.items()):
        axes[0, col].set_title(source)
        for axis, (label, divergence) in zip(axes[:, col], _contrasts(fits)):
            axis.hist(divergence[np.isfinite(divergence)], bins=35)
            axis.axvline(max_js, linestyle="--", linewidth=1.5)
            axis.set(xlabel=f"CFA JS divergence: {label}", ylabel="Root cells")
    fig.suptitle("DFFP horizon and endpoint-anchor stability", y=1.01)
    fig.tight_layout()
    plt.show()


def plot_model_agreement(deterministic, dynamical):
    """Plot paired root affinities by fate for the two Schwann velocity models."""
    i, j = _root_indices(deterministic, dynamical)
    k = len(deterministic.fate_names)
    fig, axes = plt.subplots(1, k, figsize=(5 * k, 4.5))
    for idx, (axis, fate) in enumerate(zip(np.atleast_1d(axes), deterministic.fate_names)):
        x = deterministic.future_fate_affinity[i, idx]
        y = dynamical.future_fate_affinity[j, idx]
        axis.scatter(x, y, s=10, alpha=0.5)
        axis.plot([0, 1], [0, 1], linestyle="--", linewidth=1)
        axis.set(
            xlim=(0, 1), ylim=(0, 1), title=fate, xlabel="Deterministic CFA", ylabel="Dynamical CFA"
        )
    fig.suptitle("Schwann root future-fate agreement on the same RegVelo graph", y=1.02)
    fig.tight_layout()
    plt.show()
