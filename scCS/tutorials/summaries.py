"""Small table and diagnostic helpers shared by the teaching notebooks."""

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import spearmanr


def label_association_extremes(ax, table, *, n=12):
    """Label each effect tail on a tutorial volcano plot of −log10 adjusted p-values.

    Reserve side columns for the genes. Keep nearby labels vertically separated
    and connect them to their original, unmodified data coordinates.
    """
    valid = table.dropna(subset=["gene", "effect", "pvalue_adj"])
    tails = pd.concat(
        [
            valid.nlargest(n, "effect").assign(side="right"),
            valid.nsmallest(n, "effect").assign(side="left"),
        ]
    ).drop_duplicates("gene")
    tails["height"] = -np.log10(tails["pvalue_adj"].clip(lower=1e-300))
    ax.margins(x=0.6)
    low, high = ax.get_ylim()
    for side, group in tails.groupby("side"):
        group = group.sort_values("height")
        gap = min(0.048, 0.9 / len(group))
        # Spread dense runs in both directions around the observed heights.
        offsets = np.arange(len(group)) * gap
        ideal = (group.height.to_numpy() - low) / (high - low) - offsets
        lower = np.minimum.accumulate(ideal[::-1])[::-1]
        upper = np.maximum.accumulate(ideal)
        positions = np.clip((lower + upper) / 2, 0.04, 0.96 - offsets[-1]) + offsets
        left = side == "left"
        for row, position in zip(group.itertuples(), positions):
            ax.annotate(
                row.gene,
                (row.effect, row.height),
                xytext=(0.21 if left else 0.79, position),
                textcoords="axes fraction",
                ha="right" if left else "left",
                va="center",
                fontsize=8,
                arrowprops={
                    "arrowstyle": "-",
                    "color": "0.55",
                    "linewidth": 0.6,
                    "relpos": (1 if left else 0, 0.5),
                },
            )


def resolve_present_genes(adata, candidates):
    """Resolve gene symbols case-insensitively and report missing markers."""
    lookup = {str(gene).lower(): str(gene) for gene in adata.var_names}
    resolved, missing = [], []
    for candidate in candidates:
        match = lookup.get(str(candidate).lower())
        if match is None:
            missing.append(str(candidate))
        elif match not in resolved:
            resolved.append(match)
    return resolved, missing


def row_js(left, right):
    """Compare only jointly defined CFA; retain NaN for unresolved cells."""
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    if left.shape != right.shape:
        raise ValueError("CFA arrays must have matching cells and fates.")
    valid = np.isfinite(left).all(axis=1) & np.isfinite(right).all(axis=1)
    if not valid.any():
        raise ValueError("No jointly defined CFA rows are available for comparison.")
    result = np.full(len(left), np.nan)
    result[valid] = [jensenshannon(a, b, base=2.0) ** 2 for a, b in zip(left[valid], right[valid])]
    return result


def ordering_thirds(values):
    """Bin fractional ranks without splitting tied ordering values."""
    series = pd.Series(np.asarray(values, dtype=float))
    return (
        pd.cut(
            series.rank(method="average", pct=True),
            bins=[0, 1 / 3, 2 / 3, 1],
            labels=["early", "middle", "late"],
            include_lowest=True,
        )
        .astype(str)
        .to_numpy()
    )


def condition_summary(results):
    """Summarize cells descriptively by condition, before replicate-level inference."""
    summary_rows = []
    for condition, condition_result in results.items():
        population = condition_result.population_summary
        row = {
            "condition": condition,
            "n_cells": condition_result.n_cells,
            "n_replicates": condition_result.n_replicates,
            "mean_future_fate_reach": np.nanmean(condition_result.commitment_strength),
            "mean_future_fate_entropy": np.nanmean(condition_result.directional_entropy),
            "mean_future_fate_specificity": np.nanmean(condition_result.directional_specificity),
            "mean_reach_supported_specificity": np.nanmean(condition_result.specific_commitment),
            "mean_signed_progression": np.nanmean(condition_result.progression_velocity),
            "mean_selected_path_coverage": np.nanmean(condition_result.transition_coverage),
            "population_balance_entropy": population.population_balance_entropy,
            "total_future_fate_mass": population.total_mass,
        }
        for fate_index, fate in enumerate(condition_result.fate_names):
            row[f"mean_affinity_{fate}"] = np.nanmean(
                condition_result.directional_affinity[:, fate_index]
            )
            row[f"mean_contribution_{fate}"] = np.nanmean(
                condition_result.commitment_contribution[:, fate_index]
            )
        summary_rows.append(row)
    return pd.DataFrame(summary_rows)


def test_summary(table):
    """Choose the effect, uncertainty and replicate columns available for this test."""
    columns = [
        "metric_label",
        "fate",
        "condition_a",
        "condition_b",
        "effect_b_minus_a",
        "estimate",
        "ci_lower",
        "ci_upper",
        "pvalue",
        "pvalue_adj",
        "valid_fit",
        "failure_reason",
        "n_replicates_a",
        "n_replicates_b",
        "n_replicates_included",
    ]

    return table[[key for key in columns if key in table]]


def terminal_summary(result):
    """Summarize same-fate affinity, reach and progression on terminal branches."""
    terminal_labels = np.asarray(result.embedding.selected_labels).astype(str)
    terminal_qc_rows = []
    for fate_index, fate in enumerate(result.fate_names):
        fate_mask = result.terminal_mask & (terminal_labels == fate)
        terminal_qc_rows.append(
            {
                "fate": fate,
                "n_cells": int(fate_mask.sum()),
                "mean_own_future_fate_affinity": float(
                    np.nanmean(result.future_fate_affinity[fate_mask, fate_index])
                ),
                "mean_future_fate_reach": float(np.nanmean(result.future_fate_reach[fate_mask])),
                "mean_signed_progression": float(np.nanmean(result.signed_progression[fate_mask])),
            }
        )
    return pd.DataFrame(terminal_qc_rows).set_index("fate")


def sensitivity_summary(sensitivity):
    """Compare the prespecified horizons and endpoint quantiles on the same root cells."""
    primary = sensitivity[(64, 0.90)]
    root = primary.root_mask
    h64_h128 = row_js(
        sensitivity[(64, 0.90)].future_fate_affinity[root],
        sensitivity[(128, 0.90)].future_fate_affinity[root],
    )
    q85_q95 = row_js(
        sensitivity[(64, 0.85)].future_fate_affinity[root],
        sensitivity[(64, 0.95)].future_fate_affinity[root],
    )
    sensitivity_table = pd.DataFrame(
        {
            "criterion": [
                "median root affinity JS: h64 vs h128",
                "median root affinity JS: q0.85 vs q0.95",
                "mean root reach: h32",
                "mean root reach: h64",
                "mean root reach: h128",
            ],
            "value": [
                np.nanmedian(h64_h128),
                np.nanmedian(q85_q95),
                sensitivity[(32, 0.90)].future_fate_reach[root].mean(),
                sensitivity[(64, 0.90)].future_fate_reach[root].mean(),
                sensitivity[(128, 0.90)].future_fate_reach[root].mean(),
            ],
        }
    )
    return sensitivity_table


def compare_velocity_models(result, result_deterministic):
    """Compare the root cells shared by both Schwann fits after aligning IDs and fates."""
    if list(result.fate_names) != list(result_deterministic.fate_names):
        raise ValueError("Both fits must use the same fates in the same order.")
    common = pd.Index(result.cell_ids).intersection(result_deterministic.cell_ids)
    dynamical_index = pd.Index(result.cell_ids).get_indexer(common)
    deterministic_index = pd.Index(result_deterministic.cell_ids).get_indexer(common)
    root_common = (
        result.root_mask[dynamical_index] & result_deterministic.root_mask[deterministic_index]
    )

    comparison = pd.Series(
        {
            "mean_root_affinity_JS": np.nanmean(
                row_js(
                    result.future_fate_affinity[dynamical_index][root_common],
                    result_deterministic.future_fate_affinity[deterministic_index][root_common],
                )
            ),
            "signed_progression_rho": spearmanr(
                result.signed_progression[dynamical_index][root_common],
                result_deterministic.signed_progression[deterministic_index][root_common],
                nan_policy="omit",
            ).statistic,
            "specificity_rho": spearmanr(
                result.future_fate_specificity[dynamical_index][root_common],
                result_deterministic.future_fate_specificity[deterministic_index][root_common],
                nan_policy="omit",
            ).statistic,
        }
    )
    return comparison.to_frame("value")
