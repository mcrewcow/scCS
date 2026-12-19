"""Figures for tutorial 25, including fallbacks for incomplete library support."""

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import scCS
from .retina import AGES, LIB_AGE


def pdf(fig, out, name):
    """Save editable vector graphics and show the figure once."""
    for ax in fig.axes:
        for artist in ax.collections:
            artist.set_rasterized(False)
    fig.savefig(out / (name + ".pdf"), bbox_inches="tight")
    plt.show()
    plt.close(fig)


def velocity_portraits(v, out, *, seed=19, n_genes=3):
    """Show the sampled vectors and the highest-likelihood kinetic genes."""
    import scanpy as sc
    import scvelo as scv

    fig, axes = plt.subplots(1, 2, figsize=(17, 6))
    sc.pl.umap(
        v, color="cell_type", ax=axes[0], show=False, title="Cell type and RNA velocity", size=4
    )
    sc.pl.umap(v, color="timepoint", ax=axes[1], show=False, title="Embryonic age", size=4)
    xy, uv = v.obsm["X_umap"], v.obsm["velocity_umap"]
    speed = np.linalg.norm(uv, axis=1)
    pool = np.flatnonzero(np.isfinite(uv).all(1) & (speed > 0))
    if not len(pool):
        raise ValueError("No nonzero projected velocities. Inspect the fitted genes and graph.")
    idx = np.random.default_rng(seed).choice(pool, min(900, len(pool)), replace=False)
    scale = np.quantile(speed[pool], 0.90) / (0.04 * np.ptp(xy, axis=0).max())
    axes[0].quiver(
        *xy[idx].T,
        *uv[idx].T,
        angles="xy",
        scale_units="xy",
        scale=scale,
        width=0.002,
        color="#252525",
    )
    fig.tight_layout()
    pdf(fig, out, "01_retina_velocity_and_age")

    ranked = (
        v.var.loc[v.var["velocity_genes"].astype(bool), "fit_likelihood"]
        .dropna()
        .sort_values(ascending=False)
    )
    if ranked.empty:
        raise ValueError("No kinetic genes passed the velocity filters.")
    genes = ranked.head(n_genes).index
    fig, axes = plt.subplots(1, len(genes), figsize=(4.8 * len(genes), 4), squeeze=False)
    for ax, g in zip(axes[0], genes):
        scv.pl.scatter(v, basis=g, color="cell_type", legend_loc="none", ax=ax, show=False)
        ax.set_title(str(v.var.at[g, "velocity_gene_symbol"]) or g)
    fig.tight_layout()
    pdf(fig, out, "02_kinetic_phase_portraits")


def velocity_ordering(v, out):
    """Compare latent time with velocity pseudotime on a common UMAP."""
    import scanpy as sc
    import scvelo as scv
    from scvelo.plotting.velocity_embedding_grid import compute_velocity_on_grid

    xy, uv = v.obsm["X_umap"], v.obsm["velocity_umap"]
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    valid = np.isfinite(xy).all(1) & np.isfinite(uv).all(1)
    grid, field = compute_velocity_on_grid(
        xy[valid],
        uv[valid],
        density=1,
        smooth=0.5,
        n_neighbors=min(50, int(valid.sum())),
        autoscale=False,
        adjust_for_stream=True,
    )
    if np.any(np.isfinite(field).all(0) & (np.linalg.norm(field, axis=0) > 0)):
        scv.pl.velocity_embedding_stream(
            v,
            basis="umap",
            color="cell_type",
            ax=axes[0],
            X_grid=grid,
            V_grid=field,
            linewidth=0.8,
            legend_loc="none",
            show=False,
            title="Retinal velocity field",
        )
    else:
        sc.pl.umap(
            v,
            color="cell_type",
            ax=axes[0],
            show=False,
            legend_loc="none",
            title="No supported streamlines",
        )
    for ax, key in zip(axes[1:], ["velocity_pseudotime", "latent_time"]):
        sc.pl.umap(v, color=key, ax=ax, show=False, size=4, title=key.replace("_", " ").title())
    fig.tight_layout()
    pdf(fig, out, "02_retinal_stream_pseudotime_latent_time")


def age_streams(v, out):
    """Smooth the globally fitted UMAP vectors separately for each age."""
    from matplotlib.lines import Line2D
    from scvelo.plotting.velocity_embedding_grid import compute_velocity_on_grid

    xy, uv = v.obsm["X_umap"], v.obsm["velocity_umap"]
    valid = np.isfinite(xy).all(1) & np.isfinite(uv).all(1)

    labels = v.obs["cell_type"].astype("category")
    palette = dict(zip(labels.cat.categories, v.uns["cell_type_colors"]))
    fig, axes = plt.subplots(2, 2, figsize=(15, 12), sharex=True, sharey=True)
    for t, ax in zip(AGES, axes.flat):
        selected = v.obs["timepoint"].eq(t).to_numpy() & valid
        ax.scatter(*xy[valid].T, s=0.3, c="#d9d9d9", linewidths=0)
        if selected.any():
            ax.scatter(*xy[selected].T, s=2, c=[palette[k] for k in labels[selected]], linewidths=0)
        if selected.sum() >= 3 and np.all(np.ptp(xy[selected], axis=0) > 0):
            coords, vectors = compute_velocity_on_grid(
                xy[selected],
                uv[selected],
                density=1,
                smooth=0.5,
                n_neighbors=min(50, int(selected.sum())),
                autoscale=False,
                adjust_for_stream=True,
            )
            if np.any(np.isfinite(vectors).all(0) & (np.linalg.norm(vectors, axis=0) > 0)):
                ax.streamplot(
                    coords[0],
                    coords[1],
                    vectors[0],
                    vectors[1],
                    color="#383838",
                    linewidth=0.7,
                    arrowsize=0.8,
                    density=1.15,
                )
        ax.set_title(f"{t}  ·  {selected.sum():,} cells with finite vectors")
        ax.set_aspect("equal")
        ax.set_axis_off()
    handles = [Line2D([], [], marker="o", ls="", color=c, label=str(k)) for k, c in palette.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.tight_layout(rect=[0, 0.10, 1, 1])
    pdf(fig, out, "02_velocity_streams_by_age")


def age_means(age, per_lib, fates, out):
    """Overlay equal-weight age means and individual library values."""
    colors = {"pooled": "#28678e", "within_age": "#aa4a28"}
    fig, axes = plt.subplots(2, 3, figsize=(13, 7), sharex=True, sharey=True)
    for col, fate in enumerate(fates):
        for row, metric in enumerate(["contribution", "CFA"]):
            ax = axes[row, col]
            for i, (scope, color) in enumerate(colors.items()):
                group = per_lib.loc[per_lib.scope.eq(scope) & per_lib.fate.eq(fate)]
                ax.plot(
                    range(4),
                    age.xs((scope, fate), level=("scope", "fate"))[metric].reindex(AGES),
                    color=color,
                    marker="o",
                    label=scope,
                )
                for j, t in enumerate(AGES):
                    y = group.loc[group.timepoint.eq(t), metric].to_numpy()
                    x = j + (i - 0.5) * 0.12 + (np.arange(len(y)) - (len(y) - 1) / 2) * 0.05
                    ax.scatter(x, y, s=30, facecolors="none", edgecolors=color)
            ax.set_xticks(range(4), AGES)
            ax.set_ylim(-0.03, 1.03)
            if row == 0:
                ax.set_title(fate)
            if col == 0:
                ax.set_ylabel(["Absolute fate contribution", "Conditional fate affinity"][row])
    axes[0, -1].legend(frameon=False)
    fig.tight_layout()
    pdf(fig, out, "03_precursor_fates_by_age")


def library_panel(ax, data, column, title):
    for i, t in enumerate(AGES):
        series = data.loc[data.timepoint.eq(t), column]
        offsets = (np.arange(len(series)) - (len(series) - 1) / 2) * 0.12
        ax.scatter(i + offsets, series, color="#275b76")
        ax.hlines(series.mean(skipna=False), i - 0.19, i + 0.19, color="black")
    ax.set_xticks(range(len(AGES)), AGES)
    ax.set_title(title)


def composition(pooled_model, pooled, shares, stage, focal_lib, out):
    """Compare contributions, composition and flux with incomplete-library fallbacks."""
    fates = list(pooled_model.result.fate_names)
    complete_roots = pooled is not None and focal_lib.n_root.gt(0).all()
    age_shares = shares.groupby(level="timepoint").agg(lambda x: x.mean(skipna=False)).reindex(AGES)
    fig = plt.figure(figsize=(18, 5))
    bar = fig.add_subplot(131)
    radar = fig.add_subplot(132, projection="polar")
    flux = fig.add_subplot(133)
    if complete_roots:
        pooled_model.plot_compare_conditions_bar(
            pooled, metric="future_fate_contribution", ax=bar, show_sem=False
        )
        pooled_model.plot_trajectory_shift(pooled, ax=flux)
    else:
        stage.contribution.unstack("fate").reindex(index=AGES, columns=fates).plot.bar(ax=bar)
        library_panel(flux, focal_lib, "signed_flux", "Signed ordering flux")
    if complete_roots and shares.notna().all().all():
        pooled_model.plot_commitment_vector_radar(pooled, metric="commitment_composition", ax=radar)
    else:
        theta = np.linspace(0, 2 * np.pi, len(fates), endpoint=False)
        for t, row in age_shares.iterrows():
            vals = row.to_numpy()
            radar.plot(np.r_[theta, theta[0]], np.r_[vals, vals[0]], label=t)
        radar.set_xticks(theta, ["RGC", "Photoreceptor", "Amacrine/horizontal"])
        radar.set_ylim(0, 1)
        radar.legend()
    bar.set_title("Absolute precursor contributions")
    radar.set_title("Branch shares of total reach")
    fig.tight_layout()
    pdf(fig, out, "11_contributions_radar_progression")


def coverage(pooled_model, pooled, within_model, within, per_lib, stage, root_once, out):
    """Inspect status and graph coverage, retaining incomplete ages."""
    fates = list(pooled_model.result.fate_names)
    target_fate = root_once.fate.iloc[0]
    complete_roots = pooled is not None and per_lib.n_root.gt(0).all()
    fig, axes = plt.subplots(1, 3, figsize=(20, 5))
    if complete_roots:
        pooled_model.plot_commitment_heatmap(
            pooled, metric="future_fate_contribution", level="condition", annotate=True, ax=axes[0]
        )
        pooled_model.plot_status_composition(pooled, ax=axes[1])
        within_model.plot_transition_coverage(within, ax=axes[2])
    else:
        matrix = stage.contribution.unstack().reindex(index=AGES, columns=fates)
        im = axes[0].imshow(matrix, aspect="auto", vmin=0, vmax=1)
        axes[0].set_xticks(range(len(fates)), fates, rotation=25, ha="right")
        axes[0].set_yticks(range(len(AGES)), AGES)
        axes[0].set_title("Mean contribution by precursor")
        fig.colorbar(im, ax=axes[0])
        counts = pd.crosstab(root_once.timepoint, root_once.status).reindex(AGES, fill_value=0)
        counts.div(counts.sum(axis=1).replace(0, np.nan), axis=0).plot.bar(stacked=True, ax=axes[1])
        axes[1].set_title("Observed root status fractions")
        filtered = per_lib.loc[per_lib.scope.eq("within_age") & per_lib.fate.eq(target_fate)]
        library_panel(axes[2], filtered, "transition_coverage", "Within-age furcation coverage")
    fig.tight_layout()
    pdf(fig, out, "12_fate_heatmap_root_status_graph_coverage")


def pseudotime(pooled_model, pooled, pooled_cells, target_fate, out, *, n_bins=8):
    """Write trends for each library and display shared pseudotime quantile bins."""
    fates = list(pooled_model.result.fate_names)
    complete_roots = pooled is not None and set(LIB_AGE).issubset(pooled_cells["sample"])
    root_once = pooled_cells.loc[pooled_cells.fate.eq(target_fate)]
    pt = root_once.ordering.to_numpy(dtype=float)
    pt = pt[np.isfinite(pt)]
    edges = np.unique(np.quantile(pt, np.linspace(0, 1, n_bins + 1))) if len(pt) else np.array([])
    if len(edges) >= 4:
        binned = pooled_cells.copy()
        binned = binned.loc[np.isfinite(binned.ordering)].copy()
        binned["pt_bin"] = np.digitize(binned.ordering, edges[1:-1], right=False)
        trends = (
            binned.groupby(["timepoint", "sample", "fate", "pt_bin"], observed=True)
            .agg(
                n_root=("cell_id", "size"),
                n_defined=("defined", "sum"),
                CFA=("CFA", "mean"),
                signed_flux=("signed_flux", "mean"),
            )
            .reset_index()
        )
        centers = (edges[:-1] + edges[1:]) / 2
        trends["bin_center"] = centers[trends.pt_bin.to_numpy(dtype=int)]
        trends.to_csv(out / "pseudotime_library_trends.csv", index=False)
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        panels = [(f, "CFA", "future_fate_affinity") for f in fates] + [
            (target_fate, "signed_flux", "signed_progression")
        ]
        for ax, (fate, column, metric) in zip(axes.flat, panels):
            if complete_roots:
                pooled_model.plot_pseudotime_trends(
                    pooled,
                    pseudotime_key="velocity_pseudotime",
                    metric=metric,
                    fate=fate if column == "CFA" else None,
                    n_bins=n_bins,
                    show_replicates=True,
                    scale_pseudotime=False,
                    ax=ax,
                )
            else:
                part = trends.loc[trends.fate.eq(fate)]
                for i, t in enumerate(AGES):
                    libraries = [s for s in LIB_AGE if LIB_AGE[s] == t]
                    lines = part.loc[part.timepoint.eq(t)].pivot(
                        index="bin_center", columns="sample", values=column
                    )
                    lines = lines.reindex(index=centers, columns=libraries)
                    ax.plot(centers, lines.to_numpy(), color=f"C{i}", alpha=0.35, lw=1)
                    ax.plot(centers, lines.mean(axis=1, skipna=False), color=f"C{i}", label=t)
                ax.legend()
                ax.set_xlabel("Velocity pseudotime")
            ax.set_title(f"{fate} affinity" if column == "CFA" else "Signed ordering flux")
        fig.tight_layout()
        pdf(fig, out, "13_affinity_and_flux_along_pseudotime")
    else:
        print("Fewer than three distinct pseudotime bins. Inspect the ordering UMAP.")


def rose(local_model, local, out, *, n_bins=36):
    """Show one-step branch directions only at ages with resolved motion."""
    v = local_model.adata
    root = local_model.root
    fates = list(local_model.result.fate_names)
    T = v.obsp["T_sccs_velocity"]
    r = local_model.result
    rose_age = v.obs.loc[r.cell_ids, "timepoint"].to_numpy()
    # A populated root compartment can still have zero branch-directed motion.
    eps = np.finfo(float).eps
    angles = np.linspace(0, 2 * np.pi, len(fates), endpoint=False)
    polygon = np.column_stack([np.cos(angles), np.sin(angles)])
    direction = np.linalg.norm((r.directional_affinity - 1 / len(fates)) @ polygon, axis=1)
    mass = np.linalg.norm(r.branch_velocity, axis=1) * r.directional_specificity
    usable = (
        r.root_mask
        & r.projection.velocity_defined
        & np.isfinite(mass)
        & (mass > eps)
        & (direction > eps)
    )
    rose_support = {t: int((usable & (rose_age == t)).sum()) for t in AGES}
    pd.Series(rose_support, name="roots_with_branch_direction").to_csv(
        out / "rose_support_by_age.csv"
    )
    if local is not None and all(rose_support.values()):
        fig = local_model.plot_rose_grid(
            local,
            population="root",
            mode="branch",
            n_bins=n_bins,
            ncols=2,
            title="Immediate fate-directed velocity of neurogenic RPCs",
        )
    else:
        rose_scorer = scCS.SingleScorer(v, root=root, branches=fates, obs_key="cell_type")
        rose_scorer.build_embedding(
            ordering_metric="velocity_pseudotime",
            cache_subset=False,
            write_to_adata=False,
            verbose=False,
        )
        rose_scorer.fit(transition_matrix=T, scoring_mode="instantaneous", verbose=False)
        instant = rose_scorer.score(write_to_adata=False, verbose=False)
        selected_ages = v.obs.loc[instant.cell_ids, "timepoint"].to_numpy()
        fig, axes = plt.subplots(2, 2, figsize=(12, 11), subplot_kw={"projection": "polar"})
        for t, ax in zip(AGES, axes.flat):
            mask = instant.root_mask & (selected_ages == t)
            if rose_support[t] > 0:
                rose_scorer.plot_rose(
                    instant, mode="branch", mask=mask, n_bins=n_bins, title=t, ax=ax
                )
            else:
                ax.set_axis_off()
                ax.set_title(f"{t} — no resolved branch direction")
        del rose_scorer, instant
    pdf(fig, out, "14_instantaneous_branch_roses")


def scope_sensitivity(scope_age, fates, out):
    """Compare pooled, age-restricted and library-restricted graphs."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharex=True, sharey=True)
    for i, metric in enumerate(["contribution", "CFA"]):
        for j, fate in enumerate(fates):
            ax = axes[i, j]
            for label in ["pooled", "within_age", "within_library"]:
                series = scope_age.xs((label, fate), level=("scope", "fate"))[metric].reindex(AGES)
                ax.plot(AGES, series, marker="o", label=label)
            ax.set_title(fate)
            ax.set_ylim(-0.03, 1.03)
            if j == 0:
                ax.set_ylabel(metric)
    axes[0, -1].legend()
    fig.tight_layout()
    pdf(fig, out, "16_graph_scope_sensitivity")
