"""Rebuild or load pre-scoring inputs for practical PairScorer tutorials.

The prepared files store measured-data velocity fits, the transition matrix
and original input QC. Supervised scoring is performed in the notebooks.
"""

from http.client import IncompleteRead
from io import StringIO
import json
import logging
from pathlib import Path
import platform
import shutil
from tempfile import TemporaryDirectory
from urllib.error import URLError
from urllib.request import urlopen
import warnings

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

import scCS
from ..tutorial_cache import _dependency_version
from .inputs import _sha256
from .validation import checkout_root

_CASES = {
    "aml": ("aml_pair_velocity", {"day0", "day2"}),
    "larry": ("larry_pair_velocity", {"day2", "day4"}),
    "chromaffin": ("chromaffin", {"E12.5-E14.5", "E16.5"}),
    "bcell": ("bcell", {"WT", "CAG-sHBs"}),
}
_SEED = 19
_LOGGER = logging.getLogger(__name__)


def _blood_counts(case, data, info):
    from benchmarks.validation.data import load_aml
    from benchmarks.validation.velocity_inputs import (
        audit_counts,
        load_larry_counts,
        write_verified_loom,
    )

    audit = info["audit"]
    if case == "aml":
        raw = load_aml(data, n_genes=2000)
        composition = pd.crosstab(raw.obs.cell_type, raw.obs["sample"])
        audit["source_composition"] = composition.to_csv()
        labels = {
            "Blasts and Immature Eryth": "Root",
            "Monocytes": "Monocytic",
            "Early Erythroids": "Erythroid",
            "Mature Erythroids": "Erythroid",
            "Macrophages": "Outside",
        }
        keep = raw.obs.cell_type.isin(labels) & raw.obs["sample"].isin(["day0", "day2"])
        raw = raw[keep].copy()
        raw.obs["source_state"] = raw.obs.cell_type.astype(str)
        raw.obs["condition"] = raw.obs["sample"].astype(str)
        raw.obs["clusters"] = raw.obs.cell_type.map(labels).astype(str)
        name = "aml_day0_day2_counts_g2000.loom"
    else:
        raw, composition, manifest = load_larry_counts(
            data, max_per_stratum=600, n_genes=2000, seed=_SEED
        )
        info["count_provenance"] = json.dumps(manifest, indent=2)
        audit["full_eligible_composition"] = composition.to_csv()
        raw.obs["clusters"] = raw.obs.source_state.map(
            {"Undifferentiated": "Root", "Monocyte": "Monocytic", "Neutrophil": "Neutrophil"}
        ).fillna("Outside")
        name = "larry_LSK_day2_day4_cap600_g2000_seed19.loom"
    path = write_verified_loom(raw, data / name)
    counts = ad.read_loom(path, obs_names="CellID", var_names="Gene", sparse=True)
    audit["count_audit"] = audit_counts(counts).to_csv(index=False)
    return counts


def _geo_counts(case, data, info):
    from benchmarks.validation.real_pair_cases import (
        HELD_OUT,
        chromaffin_metadata,
        load_case,
        model_genes,
    )

    raw, inventory, full = load_case(case, data)
    if int(inventory.eligible.sum()) != len(full) or int(inventory.modeled.sum()) != raw.n_obs:
        raise ValueError("Input inventory does not match the selected cells.")
    audit = info["audit"]
    audit["input_inventory"] = inventory.to_csv(index=False)
    audit["modeled_cell_metadata"] = raw.obs.to_csv()
    for name, table in [("eligible", full), ("modeled", raw.obs)]:
        audit[name + "_state_counts"] = pd.crosstab(
            [table.condition, table.library], table.state
        ).to_csv()
    if case == "chromaffin":
        meta = chromaffin_metadata(data)
        audit["annotations"] = pd.crosstab([meta.location, meta.devtime], meta.annot).to_csv()
    else:
        full["broad_plasma"] = full.state.eq("Plasma-like")
        full["pre_plasma"] = full.state.eq("Pre-plasma-like")
        full["depth_bin"] = pd.qcut(full.spliced_depth, 4, duplicates="drop")
        proxies = ["broad_plasma", "strict_plasma", "pre_plasma"]
        for group, cols, key in [
            ("library", ["spliced_depth", *proxies], "proxy_rates"),
            ("depth_bin", proxies, "depth_check"),
            ("state", HELD_OUT, "held_out_detection"),
        ]:
            grouped = full.groupby(["condition", group], observed=True)
            rates = grouped[cols].mean()
            rates.insert(0, "cells", grouped.size())
            audit[key] = rates.to_csv()
    return model_genes(raw, n_genes=1500)


def _fit_velocity(adata, case):
    import scanpy as sc
    import scvelo as scv

    blood = case in ("aml", "larry")
    scv.pp.filter_genes(adata, min_shared_counts=10)
    scv.pp.normalize_per_cell(adata)
    sc.pp.log1p(adata)
    sc.pp.pca(adata, n_comps=30, random_state=_SEED)
    sc.pp.neighbors(adata, n_neighbors=30, n_pcs=30, random_state=_SEED)
    sc.tl.umap(adata, random_state=_SEED)
    scv.pp.moments(adata, n_neighbors=None, n_pcs=None)
    options = {} if blood else {"n_top_genes": 250}
    scv.tl.recover_dynamics(adata, max_iter=20, n_jobs=1, show_progress_bar=False, **options)
    scv.tl.velocity(adata, mode="dynamical")
    scv.tl.velocity_graph(adata, n_jobs=1, show_progress_bar=False)
    scv.tl.velocity_confidence(adata)
    if blood:
        scv.tl.terminal_states(adata)
        early = "day0" if case == "aml" else "day2"
        adata.obs["early_root_hint"] = (
            adata.obs.clusters.eq("Root") & adata.obs.condition.eq(early)
        ).astype(float)
        scv.tl.latent_time(adata, root_key="early_root_hint", end_key="end_points")
        scv.tl.velocity_pseudotime(adata, root_key="early_root_hint")
    elif case == "bcell":
        # Equal library weights when choosing the activated B root nearest the centroid.
        pcs = adata.obsm["X_pca"][:, :30]
        roots = np.flatnonzero(adata.obs.state.eq("Activated B"))
        libraries = adata.obs.library.iloc[roots]
        centers = [
            pcs[roots[libraries.eq(k).to_numpy()]].mean(0)
            for k in sorted(adata.obs.library.unique())
        ]
        start = roots[np.argmin(((pcs[roots] - np.mean(centers, axis=0)) ** 2).sum(axis=1))]
        scv.tl.velocity_pseudotime(adata, root_key=str(adata.obs_names[start]))
    adata.obsp["T_velocity"] = scCS.get_scvelo_transition_matrix(adata)


def _check_fit(adata, case):
    info = adata.uns.get("tutorial_input", {})
    if info.get("case") != case or info.get("schema") != 1:
        raise ValueError(f"Expected the prepared {case} input. Use refit=True to rebuild it.")
    if not adata.obs_names.is_unique or set(adata.obs.condition) != _CASES[case][1]:
        raise ValueError("Unexpected conditions or duplicate cell IDs.")
    if not {"spliced", "unspliced", "velocity"}.issubset(adata.layers):
        raise ValueError("The prepared fit is missing splicing or velocity layers.")
    if case != "aml":
        key = "CytoTRACE" if case == "chromaffin" else "velocity_pseudotime"
        if not np.isfinite(adata.obs[key]).all():
            raise ValueError(f"Incomplete {key} ordering. Inspect the fitted input.")
    fit = adata.var.velocity_genes.to_numpy(bool)
    if not fit.any() or not np.isfinite(adata.layers["velocity"][:, fit]).all():
        raise ValueError("Missing or nonfinite velocity estimates in the fitted gene panel.")
    graph = sparse.csr_matrix(adata.obsp["T_velocity"])
    if not np.isfinite(graph.data).all() or (graph.data < 0).any():
        raise ValueError("Expected finite nonnegative velocity transition weights.")
    np.testing.assert_allclose(np.asarray(graph.sum(axis=1)).ravel(), 1, atol=1e-6, rtol=0)


def environment():
    """Record the current environment separately from the original kinetic fit."""
    libs = ["scCS-py", "scanpy", "scvelo", "anndata", "numpy", "pandas", "scipy", "h5py", "numba"]
    return {
        "python": platform.python_version(),
        "packages": {p: _dependency_version(p) for p in libs},
    }


def _fit_environment():
    return dict(environment(), seed=_SEED, velocity_mode="dynamical", recover_dynamics_max_iter=20)


def _log_fit(action, root, path, adata, digest=None):
    if _LOGGER.isEnabledFor(logging.INFO):
        record = adata.uns["tutorial_input"].get("fit_environment", "unknown")
        _LOGGER.info(
            "%s %s SHA256=%s fit_environment=%s",
            action,
            path.relative_to(root),
            digest or _sha256(path),
            " ".join(str(record).split()),
        )


def _check_environment(adata, path):
    """Keep fixed graphs usable and flag changes that could affect a fresh fit."""
    try:
        recorded = json.loads(adata.uns["tutorial_input"].get("fit_environment"))
    except (ValueError, TypeError):
        recorded = None
    if not isinstance(recorded, dict) or not isinstance(recorded.get("packages"), dict):
        warnings.warn(f"Reusing {path} without a readable fit environment.", stacklevel=3)
        return
    current = _fit_environment()
    old = {**recorded, **recorded["packages"]}
    new = {**current, **current["packages"]}
    changes = [
        f"{key} {old[key]} -> {value}"
        for key, value in new.items()
        if key not in {"packages", "scCS-py"} and key in old and old[key] != value
    ]
    if changes:
        warnings.warn(
            f"Reusing {path} with different fit settings ({', '.join(changes)}). "
            "A fresh fit may differ. Use refit=True to rebuild in this environment.",
            stacklevel=3,
        )


def _archive_checksum(root, path):
    """Read an optional sha256sum entry without following paths from the manifest."""
    digests = set()
    for manifest in (path.parent / "SHA256SUMS", root / "SHA256SUMS"):
        if not manifest.is_file():
            continue
        for line in manifest.read_text(encoding="utf-8").splitlines():
            fields = line.split(maxsplit=1)
            if len(fields) != 2:
                continue
            name = Path(fields[1].removeprefix("*"))
            if name in {path.relative_to(root), path.relative_to(manifest.parent)}:
                digests.add(fields[0].lower())
    if len(digests) > 1:
        raise ValueError(f"Conflicting SHA256SUMS entries for {path}.")
    return next(iter(digests), None)


# These are the unscored fits used for the displayed tables and reference checks.
_REFERENCE_URL = "https://github.com/mcrewcow/scCS/releases/download/v1.0.2"
_REFERENCE_SHA256 = {
    "aml": "b560e9be122f2c9c275056cadaab6fb39553af38eecaf607e3a4cf6890cfa8c6",
    "larry": "164a180d81ff7046b055d6c95c0e3cd667b9b717bea381af9716748b96bc04ed",
    "chromaffin": "0f068a4df205613661058d1f1236d1d5c2ae433ed54a5c5651a32d266c60fe5f",
    "bcell": "ff3ef0be8362dad6a3ae4de5c87990902b1b7fb592197164cf28a9f3da865004",
}


def _download_reference(path, expected):
    """Publish a complete, verified download to the local cache."""
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"{_REFERENCE_URL}/{path.name}"
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        try:
            with urlopen(url, timeout=120) as source, staged.open("xb") as out:
                shutil.copyfileobj(source, out, length=1024 * 1024)
        except (URLError, TimeoutError, IncompleteRead, ConnectionError) as exc:
            raise OSError(
                f"Could not download {url}. Retry or place the v1.0.2 file at {path}. "
                "See the tutorial input guide for the separate source-data rebuild."
            ) from exc
        if _sha256(staged) != expected:
            raise ValueError(f"SHA-256 mismatch for {url}. Download discarded.")
        staged.replace(path)


def load_reference(case, *, download=True):
    """Load one verified v1.0.2 fit and leave any local refits untouched.

    Choose 'aml', 'larry', 'chromaffin' or 'bcell'. Each notebook uses a fresh
    in-memory copy. Set download=False for offline use. To fit from raw counts
    instead, call load_velocity(case, refit=True) explicitly.
    """
    if case not in _REFERENCE_SHA256:
        raise ValueError(f"Select a case from {list(_REFERENCE_SHA256)}.")
    root = checkout_root()
    directory = root / "data" / "practical"
    path = directory / "v1.0.2" / f"{case}.h5ad"
    expected = _REFERENCE_SHA256[case]
    if path.exists():
        if _sha256(path) != expected:
            raise ValueError(f"SHA-256 mismatch for {path}. Move the file aside and retry.")
    else:
        # A matching file extracted from the optional offline archive works too.
        supplied = directory / path.name
        if supplied.is_file() and _sha256(supplied) == expected:
            path = supplied
        elif download:
            _download_reference(path, expected)
        else:
            raise FileNotFoundError(f"Place the verified file at {path} or use download=True.")
    adata = ad.read_h5ad(path)
    _check_fit(adata, case)
    _log_fit("Loaded reference input", root, path, adata, expected)
    return adata


def load_velocity(case, *, refit=False):
    """Read an unscored tutorial fit or build it from the public inputs on first use.

    Pass refit=True after changing the preprocessing recipe. Rebuilding requires
    the benchmarks directory of the source checkout and the tutorial dependencies.
    Ordinary loads keep the fitted graph and warn on recorded environment changes.

    A matching entry in SHA256SUMS beside the H5AD or at the checkout root is
    verified before reading the archive file. For such inputs, refit=True saves
    a separate data/practical/refits/<case>.h5ad. This takes precedence on later
    loads until moved aside. Otherwise refit=True replaces the local case file.
    """
    if case not in _CASES:
        raise ValueError(f"Select a case from {list(_CASES)}.")
    root = checkout_root()
    data = root / "data"
    path = data / "practical" / f"{case}.h5ad"
    checksum = _archive_checksum(root, path)
    local = path.parent / "refits" / path.name
    if local.is_file() or (refit and checksum is not None):
        path = local
        checksum = None
    elif checksum is not None and (not path.is_file() or _sha256(path) != checksum):
        raise ValueError(f"Missing file or incorrect checksum for {path}. Restore it or refit.")
    if path.is_file() and not refit:
        adata = ad.read_h5ad(path)
        _check_fit(adata, case)
        _check_environment(adata, path.relative_to(root))
        _log_fit("Loaded practical input", root, path, adata, checksum)
        return adata

    info = {"schema": 1, "case": case, "audit": {}}
    info["fit_environment"] = json.dumps(_fit_environment(), indent=2)
    # Third-party fitting code uses the legacy global RNG. A first run and a
    # cache hit should leave subsequent notebook cells with the same stream.
    state = np.random.get_state()
    try:
        np.random.seed(_SEED)
        if case in ("aml", "larry"):
            adata = _blood_counts(case, data / "validation", info)
        else:
            adata = _geo_counts(case, data / "scored_cases", info)
        _fit_velocity(adata, case)
    finally:
        np.random.set_state(state)
    adata.uns["tutorial_input"] = info
    _check_fit(adata, case)
    path.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        temp = Path(tmp) / path.name
        adata.write_h5ad(temp, compression="gzip")
        temp.replace(path)
    _log_fit("Saved practical input", root, path, adata)
    return adata


def input_tables(adata):
    """Export the input audit and return the case output directory and QC tables."""
    info = adata.uns["tutorial_input"]
    out = checkout_root() / "tutorial_outputs" / _CASES[info["case"]][0]
    out.mkdir(parents=True, exist_ok=True)
    tables = {}
    for key, csv in info["audit"].items():
        if not key.isidentifier():
            raise ValueError("Invalid QC table name.")
        (out / f"{key}.csv").write_text(csv, encoding="utf-8")
        tables[key] = pd.read_csv(StringIO(csv))
    for key in ["fit_environment", "count_provenance"]:
        if key in info:
            (out / f"{key}.json").write_text(info[key], encoding="utf-8")
    return out, tables


def marker_score(adata, genes):
    """Average expression across available markers after per-gene standardization."""
    present = [gene for gene in genes if gene in adata.var_names]
    if not present:
        raise ValueError("Required maturation markers are absent.")
    x = adata[:, present].X
    x = x.toarray() if sparse.issparse(x) else np.asarray(x)
    return ((x - x.mean(0)) / (x.std(0) + 1e-8)).mean(1)
