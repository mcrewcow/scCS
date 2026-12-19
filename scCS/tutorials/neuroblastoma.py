"""GSE288099 expression reference and optional matched RNA velocity diagnostics."""

import os

import anndata as ad
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import sparse

from .validation import checkout_root


def study():
    """Return the eight tumor assignments and the shared output directory."""
    root = checkout_root()
    from benchmarks.validation.neuroblastoma_inputs import public_manifest

    out = root / "tutorial_outputs" / "neuroblastoma"
    out.mkdir(parents=True, exist_ok=True)
    return public_manifest()[["sample", "library", "condition", "biological_replicate"]], out


def run_inventory(manifest, out):
    """Verify run identities and report raw-read size without downloading FASTQs."""
    path = checkout_root() / "tutorials" / "resources" / "GSE288099_fastq_manifest.tsv"
    runs = pd.read_csv(path, sep="\t")
    if set(runs.sample_alias) != set(manifest["sample"]) or not runs.run_accession.is_unique:
        raise ValueError("The run list does not match the tumor manifest.")
    runs["compressed_GB"] = runs.fastq_bytes.map(lambda s: sum(map(int, s.split(";"))) / 1e9)
    runs.to_csv(out / "fastq_manifest.tsv", sep="\t", index=False)
    return runs.groupby("sample_alias").agg(
        runs=("run_accession", "size"), compressed_GB=("compressed_GB", "sum")
    )


def profiles(*, rebuild=False, prepare=False):
    """Load the same tumor-balanced sample and full eligible table in both notebooks.

    Notebook 23 can rebuild from GEO. Notebook 24 only reads existing data.
    """
    manifest, out = study()
    root = checkout_root() / "data"
    files = ["expression.h5ad", "eligible_profiles.csv.gz", "tumor_inventory.csv"]
    for folder in (out, root / "practical" / "neuroblastoma"):
        if not rebuild and all((folder / name).is_file() for name in files):
            sampled = ad.read_h5ad(folder / files[0])
            full = pd.read_csv(folder / files[1], index_col=0)
            audit = pd.read_csv(folder / files[2])
            break
    else:
        if not prepare:
            raise FileNotFoundError("Run tutorial 23 first or add the prepared GSE288099 inputs.")
        from benchmarks.validation.neuroblastoma_expression import read_tumor

        samples, eligible, inventory = zip(
            *(
                read_tumor(root / "neuroblastoma", row.sample, row.library, row.condition, cap=800)
                for row in manifest.itertuples()
            )
        )
        sampled = ad.concat(samples, join="inner", merge="same")
        full = pd.concat(eligible)
        audit = pd.DataFrame(inventory)
        folder = None
    if (
        not sampled.obs_names.is_unique
        or not full.index.is_unique
        or not sampled.obs_names.isin(full.index).all()
        or set(sampled.obs.tumor) != set(manifest.library)
        or len(full) != audit.neural_profiles.sum()
        or sampled.n_obs != audit.modeled.sum()
    ):
        raise ValueError("Sampled cells, eligible profiles and tumor inventory disagree.")
    if prepare and folder != out:
        sampled.write_h5ad(out / files[0], compression="gzip")
        full.to_csv(out / files[1])
        audit.to_csv(out / files[2], index=False)
    return sampled, full, audit


def state(frame, cutoffs, fates, root):
    """Use identical expression gates for the balanced sample and full eligible set."""
    q20, q40, q60, q80 = cutoffs
    score = frame.balance
    evidence = (frame.neuronal_score > 0) | (frame.cycling_score > 0)
    return np.select(
        [score <= q20, score >= q80, score.between(q40, q60) & evidence],
        [fates[0], fates[1], root],
        default="Shoulder",
    )


def graphs(graph_data):
    """Normalize connectivities and optionally align a species-verified velocity fit."""
    conn = graph_data.obsp["connectivities"].astype(float).tocsr()
    mass = np.asarray(conn.sum(axis=1)).ravel()
    if not np.isfinite(mass).all() or (mass <= 0).any() or (conn.data < 0).any():
        raise ValueError("Expected nonnegative expression weights and a neighbor for every cell.")
    result = {"Expression neighborhood": sparse.diags(1 / mass) @ conn}
    velocity_path = os.environ.get("SCCS_NEUROBLASTOMA_VELOCITY_H5AD")
    if not velocity_path:
        return result
    v = ad.read_h5ad(velocity_path)
    if not v.obs_names.is_unique or set(v.obs_names) != set(graph_data.obs_names):
        raise ValueError("The matched velocity input must contain the same unique cell IDs.")
    v = v[graph_data.obs_names].copy()
    for layer in ["spliced", "unspliced"]:
        x = v.layers[layer]
        values = x.data if sparse.issparse(x) else np.asarray(x)
        if not np.isfinite(values).all() or (values < 0).any() or not (values > 0).any():
            raise ValueError(f"Invalid {layer} measurements.")
    tv = sparse.csr_matrix(v.obsp["T_velocity"])
    if not np.isfinite(tv.data).all() or (tv.data < 0).any():
        raise ValueError("Expected finite nonnegative velocity weights.")
    np.testing.assert_allclose(np.asarray(tv.sum(axis=1)).ravel(), 1, atol=1e-6)
    result["RNA velocity"] = tv
    if "velocity_graph" in v.uns and "X_umap" in v.obsm:
        import scvelo as scv

        scv.pl.velocity_embedding_stream(v, basis="umap", color="tumor", show=False)
        plt.show()
    if "velocity_confidence" in v.obs:
        from IPython.display import display

        display(v.obs.groupby("tumor", observed=True).velocity_confidence.agg(["size", "median"]))
    return result


def tumor_scores(adata, results, graph, scope):
    """Report reach and contributions over all roots, CFA over defined roots per tumor."""
    rows = []
    for condition, r in results.items():
        j = list(r.fate_names).index("Neuron-enriched")
        np.testing.assert_allclose(r.commitment_contribution.sum(axis=1), r.commitment_strength)
        tumors = adata.obs.loc[r.cell_ids, "tumor"]
        for tumor in tumors.unique():
            use = tumors.eq(tumor).to_numpy()
            defined = use & r.affinity_defined
            rows.append(
                dict(
                    graph=graph,
                    scope=scope,
                    condition=condition,
                    tumor=tumor,
                    roots=int(use.sum()),
                    defined=int(defined.sum()),
                    DFR=r.commitment_strength[use].mean(),
                    neuron_contribution=r.commitment_contribution[use, j].mean(),
                    neuron_CFA=r.directional_affinity[defined, j].mean()
                    if defined.any()
                    else np.nan,
                )
            )
    return rows


def plot_tumors(scores, groups):
    """Show each tumor alongside the equal-weight mean for its condition."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for scope, ax in zip(["pooled", "replicate"], axes):
        for i, group in enumerate(groups):
            y = scores.loc[
                (scores.graph == "Expression neighborhood")
                & (scores.scope == scope)
                & (scores.condition == group),
                "neuron_contribution",
            ]
            ax.scatter(i + np.linspace(-0.06, 0.06, len(y)), y)
            ax.plot([i - 0.14, i + 0.14], [y.mean(skipna=False)] * 2, color="black")
        ax.set(
            xticks=range(4),
            xticklabels=groups,
            ylim=(0, 1),
            title="Pooled edges" if scope == "pooled" else "Within-tumor edges",
        )
    axes[0].set_ylabel("Neuron-enriched endpoint contribution")
    fig.tight_layout()
    plt.show()
