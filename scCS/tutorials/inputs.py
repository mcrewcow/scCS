"""Fitted public inputs for the pancreas and Schwann tutorials.

No scCS outcome, simulated condition or technical replicate belongs in an input.
The original data and the full velocity fit stay separate from the portable files.
"""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

import numpy as np
import pandas as pd

from .. import datasets
from ..tutorial_cache import cache_signature, load_tutorial_cache, save_tutorial_cache

READY_DIR = Path("data/scCS_ready")
_LOGGER = logging.getLogger(__name__)
# Fixed separately from the library version. Existing releases keep their assets.
_RELEASE = "https://github.com/mcrewcow/scCS/releases/download/v1.0.2"
_ASSET_SHA256 = {
    "pancreas_dynamical.h5ad": "384f0d882101dac74fb3ab3b14f0158695749ba3bc0ce447932393fadda576cc",
    "schwann_deterministic.h5ad": (
        "06f5957ade8be44c9279763dd5805f221299fa0944113c76c3e074b5f9754797"
    ),
    "schwann_dynamical.h5ad": "7fab36b3289451be056b9d522c8af2aefa1f9639a295255da67729ba7c1750c7",
}
_MODELS = {"pancreas": ("dynamical",), "schwann": ("dynamical", "deterministic")}
_KEYS = {
    "pancreas": ("clusters", "latent_time"),
    "schwann": ("cell_type_new", "inverse_cytotrace_pseudotime"),
}
_SCHWANN_LABELS = {
    "15": "Common Progenitor",
    "5": "Common Progenitor",
    "16": "Gut",
    "12": "Gut neuron",
    "8": "ChC",
    "6": "ChC",
}


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _log_input(action, path, adata, digest=None):
    if _LOGGER.isEnabledFor(logging.INFO):
        meta = adata.uns["sccs_tutorial_cache"]
        seed = "neighbors=20260714" if meta["dataset"] == "pancreas" else "Leiden=0 if needed"
        _LOGGER.info(
            "%s %s SHA256=%s scCS=%s dependencies=%s graph=%s seed %s",
            action,
            os.path.relpath(path),
            digest or _sha256(path),
            meta.get("scCS"),
            meta.get("dependencies"),
            meta["graph"],
            seed,
        )


def _data_directory():
    """Share inputs between the checkout root and its notebook directories."""
    here = Path.cwd()
    for root in (here, *here.parents):
        if (root / "scCS/__init__.py").is_file() and (root / "pyproject.toml").is_file():
            return root / "data"
    return here / "data"


def _existing_or_default(relative_path):
    """Keep reading older working-directory downloads when the shared file is absent."""
    shared = _data_directory() / relative_path
    legacy = Path("data") / relative_path
    return legacy if not shared.exists() and legacy.is_file() else shared


def _annotate_schwann(adata):
    """Keep the RegVelo neighbors and reconstruct the curated labels and ordering."""
    import scanpy as sc

    if "neighbors" not in adata.uns or "connectivities" not in adata.obsp:
        raise ValueError("The original RegVelo neighbor graph is required.")
    if "sccs_leiden" not in adata.obs:
        sc.tl.leiden(adata, resolution=1.0, random_state=0, key_added="sccs_leiden")
    labels = adata.obs["sccs_leiden"].astype(str).map(_SCHWANN_LABELS).fillna("Other")
    if not set(_SCHWANN_LABELS.values()).issubset(labels):
        raise ValueError(f"Missing Schwann populations. Counts: {labels.value_counts().to_dict()}")
    adata.obs["cell_type_new"] = labels.astype("category")
    values = pd.to_numeric(adata.obs["CytoTRACE"], errors="coerce").to_numpy(float)
    finite = np.isfinite(values)
    if not finite.any() or np.ptp(values[finite]) <= 0:
        raise ValueError("CytoTRACE must have a finite, nonzero range.")
    inverse = np.full(adata.n_obs, np.nan)
    inverse[finite] = 1 - (values[finite] - values[finite].min()) / np.ptp(values[finite])
    adata.obs["inverse_cytotrace_pseudotime"] = inverse


def _fit(dataset, model, n_jobs):
    """Reproduce the reference fit on the native manifold of the public input."""
    import scanpy as sc
    import scvelo as scv

    if dataset == "pancreas":
        path = _existing_or_default("Pancreas/endocrinogenesis_day15.h5ad")
        adata = scv.datasets.pancreas(file_path=str(path))
        if _sha256(path) != cache_signature(dataset)["source_sha256"]:
            raise ValueError(f"Pancreas checksum mismatch. Check {path} before refitting.")
        adata.var_names_make_unique()
        scv.pp.filter_and_normalize(adata, min_shared_counts=20)
    else:
        path = _existing_or_default("schwann/adata_schwann_preprocessed.h5ad")
        adata = datasets.schwann(file_path=path)
        adata.var_names_make_unique()
        _annotate_schwann(adata)

    if "X_pca" not in adata.obsm:
        sc.pp.pca(adata, n_comps=30)
    if dataset == "pancreas":
        sc.pp.neighbors(adata, n_neighbors=30, n_pcs=30, use_rep="X_pca", random_state=20260714)
    if not {"Ms", "Mu"}.issubset(adata.layers):
        scv.pp.moments(adata, n_neighbors=None, n_pcs=None)
    if "X_umap" not in adata.obsm:
        sc.tl.umap(adata, random_state=20260714)

    if model == "dynamical":
        scv.tl.recover_dynamics(adata, max_iter=20, show_progress_bar=False, n_jobs=n_jobs)
        scv.tl.velocity(adata, mode=model)
    else:
        scv.tl.velocity(adata, mode=model, fit_offset=False)
    scv.tl.velocity_graph(adata, show_progress_bar=False, n_jobs=n_jobs)
    if dataset == "pancreas":
        scv.tl.terminal_states(adata)
        scv.tl.latent_time(adata, vkey="velocity", root_key="root_cells", end_key="end_points")
        scv.tl.velocity_pseudotime(adata, vkey="velocity")
    return adata


def _working_copy(adata):
    # The loader owns this in-memory instance. The full fit remains on disk.
    # AnnData 0.13+ exposes X as layers[None]. Deleting that key drops expression.
    for key in list(adata.layers):
        if key not in {None, "velocity", "Ms"}:
            del adata.layers[key]
    return adata


def _validate(adata, dataset, model):
    meta = adata.uns.get("sccs_tutorial_cache", {})
    expected = cache_signature(dataset, model)
    # A supplied, fixed graph can be scored across dependency versions. A locally
    # cached refit, on the other hand, must match the full environment signature.
    for key in (
        "dataset",
        "model",
        "schema",
        "source_sha256",
        "graph",
        "recover_dynamics_max_iter",
    ):
        if meta.get(key) != expected[key]:
            raise ValueError(f"Unexpected {key} for the {dataset} {model} tutorial input.")
    _validate_fields(adata, dataset, model)


def _validate_fields(adata, dataset, model):
    graph = adata.uns.get("velocity_graph", adata.obsp.get("velocity_graph"))
    if (
        getattr(graph, "shape", None) != (adata.n_obs, adata.n_obs)
        or adata.X is None
        or not {"velocity", "Ms"}.issubset(adata.layers)
        or "X_umap" not in adata.obsm
        or not set(_KEYS[dataset]).issubset(adata.obs)
        or not adata.obs_names.is_unique
    ):
        raise ValueError(f"Incomplete or misaligned {dataset} {model} tutorial input.")
    if {"condition", "sample_id"} & set(adata.obs) or "sccs_demo" in adata.uns:
        raise ValueError("Expected a clean tutorial input before simulation.")


def _ready_directory(directory):
    return Path(directory) if directory is not None else _data_directory() / READY_DIR.name


def _save_prepared(adata, path):
    """Stage the compact input and its checksum before replacing either file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        adata.write_h5ad(staged, compression="gzip")
        checksum = staged.with_suffix(".sha256")
        digest = _sha256(staged)
        checksum.write_text(f"{digest}  {path.name}\n", encoding="ascii")
        staged.replace(path)
        checksum.replace(path.with_suffix(".sha256"))
    _log_input("Saved compact input", path, adata, digest)


def _fetch_prepared(path):
    """Install one verified release file, or return False for an absent asset."""
    expected = _ASSET_SHA256[path.name]
    try:
        response = urlopen(f"{_RELEASE}/{path.name}", timeout=90)
    except HTTPError as exc:
        exc.close()
        if exc.code == 404:
            return False
        raise
    except URLError as exc:
        raise OSError(
            f"Could not fetch {path.name}. Provide the prepared input locally "
            "or use fetch_ready=False to use the source-data recipe."
        ) from exc
    with response:
        path.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=path.parent) as tmp:
            staged = Path(tmp) / path.name
            digest = hashlib.sha256()
            with staged.open("wb") as stream:
                for block in iter(lambda: response.read(1024 * 1024), b""):
                    stream.write(block)
                    digest.update(block)
            if digest.hexdigest() != expected:
                raise ValueError(f"Incorrect release checksum for {path.name}.")
            checksum = staged.with_suffix(".sha256")
            checksum.write_text(f"{expected}  {path.name}\n", encoding="ascii")
            checksum.replace(path.with_suffix(".sha256"))
            staged.replace(path)
    return True


def _load(dataset, model, *, ready_dir, refit, n_jobs, fetch_ready=False):
    if model not in _MODELS[dataset]:
        raise ValueError(f"Choose a {dataset} model from {_MODELS[dataset]}.")
    path = _ready_directory(ready_dir) / f"{dataset}_{model}.h5ad"
    refit = refit or os.getenv("SCCS_RECOMPUTE_VELOCITY") == "1"
    if not refit:
        from anndata import read_h5ad

        checksum = path.with_suffix(".sha256")
        if path.is_file() or checksum.is_file():
            if not path.is_file() or not checksum.is_file():
                raise ValueError(f"Incomplete input and checksum pair for {path}. Re-extract it.")
            digest = _sha256(path)
            if checksum.read_text().split()[:1] != [digest]:
                raise ValueError(f"Missing or incorrect checksum for {path}. Re-extract the input.")
            adata = read_h5ad(path)
            action, source = "Loaded compact input", path
        else:
            source = _existing_or_default(Path("scCS_cache") / path.name)
            adata = load_tutorial_cache(dataset, model, cache_dir=os.path.relpath(source.parent))
            action, digest = "Loaded full fit", None
            if adata is None and fetch_ready and _fetch_prepared(path):
                adata = read_h5ad(path)
                action, source, digest = "Downloaded compact input", path, _ASSET_SHA256[path.name]
        if adata is not None:
            _validate(adata, dataset, model)
            _log_input(action, source, adata, digest)
            return _working_copy(adata)

    jobs = int(os.getenv("SCCS_N_JOBS", "1")) if n_jobs is None else n_jobs
    if not isinstance(jobs, int) or jobs < 1:
        raise ValueError("n_jobs must be a positive integer.")
    print(f"Fitting {dataset} {model} velocity. Subsequent notebooks reuse this fit.")
    adata = _fit(dataset, model, jobs)
    _validate_fields(adata, dataset, model)
    cache_dir = os.path.relpath(_data_directory() / "scCS_cache")
    saved = save_tutorial_cache(adata, dataset, model, cache_dir=cache_dir)
    _log_input("Saved full fit", saved, adata)
    adata = _working_copy(adata)
    if refit:
        # The compact pair has priority on the next ordinary load.
        _save_prepared(adata, path)
    return adata


def pancreas(*, ready_dir=None, refit=False, n_jobs=None, fetch_ready=True):
    """Load the fitted endocrine pancreas, or prepare it once from scVelo.

    Prefer local inputs, then a verified GitHub release asset. If absent, fit
    from source. Pass fetch_ready=False to skip checking release assets.
    refit=True or SCCS_RECOMPUTE_VELOCITY=1 replaces the full fit and the
    compact file and checksum in ready_dir, including any supplied pair.
    The default data directory is shared across the checkout. Outside a
    checkout it is relative to the working directory. n_jobs applies only
    to fitting.
    """
    return _load(
        "pancreas",
        "dynamical",
        ready_dir=ready_dir,
        refit=refit,
        n_jobs=n_jobs,
        fetch_ready=fetch_ready,
    )


def schwann(model="dynamical", *, ready_dir=None, refit=False, n_jobs=None, fetch_ready=True):
    """Load the curated RegVelo Schwann input with dynamical or deterministic velocity.

    Like pancreas(), this returns an independent AnnData with expression,
    velocity, spliced moments, native embeddings, annotations and graph.
    Pass fetch_ready=False to skip the release asset check on a cache miss.
    refit=True or SCCS_RECOMPUTE_VELOCITY=1 replaces this model's full fit
    and its compact file and checksum in ready_dir, including any supplied pair.
    """
    return _load(
        "schwann",
        model,
        ready_dir=ready_dir,
        refit=refit,
        n_jobs=n_jobs,
        fetch_ready=fetch_ready,
    )


def prepare_inputs(directory=None, *, refit=False, n_jobs=None):
    """Build missing portable inputs, optionally regenerating all three from source."""
    directory = _ready_directory(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for dataset, models in _MODELS.items():
        for model in models:
            path = directory / f"{dataset}_{model}.h5ad"
            adata = _load(dataset, model, ready_dir=directory, refit=refit, n_jobs=n_jobs)
            if not path.exists():
                _save_prepared(adata, path)
            print(f"{path} ({adata.n_obs:,} cells)")
            del adata
