"""Offline check after running tutorials 18, 19, 21 and 22 in the checkout.

Run `python -m benchmarks.validation.check_practical` from the checkout root.
To refresh deliberately, refit all four cases from the verified public inputs,
rerun the notebooks, append `--write-reference` to the command and review the diff.
The source checksums identify the loader's inputs. This check reads only the
scored exports, without fetching raw data, loading expression matrices or fitting.
"""

import argparse
import hashlib
import json
import warnings
from pathlib import Path

import h5py
import numpy as np
from anndata.io import read_elem

from scCS._alignment import observation_fingerprint
from .data import SOURCES

REFERENCE = Path(__file__).with_name("practical_reference.json")
OUTPUTS = Path("tutorial_outputs")
CASES = {
    "aml": ("aml_pair_velocity", "clusters", "Root"),
    "larry": ("larry_pair_velocity", "clusters", "Root"),
    "chromaffin": ("chromaffin", "state", "ChC 1"),
    "bcell": ("bcell", "state", "Activated B"),
}
# Repeated constrained runs matched exactly. Allow roundoff in probabilities.
ATOL = 1e-9


def summarize(case):
    directory, label, root = CASES[case]
    filename = "pair_scorer_velocity_analysis.h5ad" if label == "clusters" else "fitted.h5ad"
    with h5py.File(OUTPUTS / directory / filename) as h:
        origin = h["uns/tutorial_input"]
        if read_elem(origin["case"]) != case or "fit_environment" not in origin:
            raise ValueError(f"{case} needs a fresh fit with recorded provenance.")
        environment = json.loads(read_elem(origin["fit_environment"]))
        obs = read_elem(h["obs"])
        model = read_elem(h["uns/sccs_v08/future_fate"])
        cfa = h["obsm/sccs_future_fate_affinity"][:]
        mass = h["obsm/sccs_future_fate_contribution"][:]

    settings = {
        key: np.asarray(model[key]).item()
        for key in ("effective_horizon", "anchor_quantile", "min_anchor_cells", "min_reach")
    }
    fingerprint = observation_fingerprint(obs.index)
    if not obs.index.is_unique or fingerprint != model["source_observation_fingerprint"]:
        raise ValueError(f"{case} cell IDs or order differ from the fitted graph.")
    anchors = model["anchor_cell_ids"]
    conditions = {}
    for group in sorted(obs.condition.unique()):
        roots = obs[label].eq(root) & obs.condition.eq(group)
        rows = obs.loc[roots]
        dfr = rows.sccs_future_fate_reach.to_numpy()
        defined = rows.sccs_affinity_defined.to_numpy()
        values = cfa[roots]
        if not len(rows) or not np.isnan(values[~defined]).all():
            raise ValueError(f"{case}/{group} needs roots and NaN affinity for undefined roots.")
        np.testing.assert_array_equal(defined, dfr >= model["min_reach"])
        for actual, target in (
            (dfr + rows.sccs_unresolved_probability, 1),
            (mass[roots].sum(axis=1), dfr),
            (values[defined].sum(axis=1), 1),
        ):
            np.testing.assert_allclose(
                actual, target, atol=ATOL, rtol=0, equal_nan=False, err_msg=f"{case}/{group}"
            )
        group_anchors = {}
        for fate, ids in anchors.items():
            labels = obs.loc[ids, "condition"]
            group_anchors[fate] = sorted(labels.index[labels.eq(group)])
        conditions[group] = {
            "roots": len(rows),
            "defined_roots": int(defined.sum()),
            "ordered_root_ids_sha256": observation_fingerprint(rows.index),
            "defined_root_ids_sha256": observation_fingerprint(rows.index[defined]),
            "anchor_counts": {fate: len(ids) for fate, ids in group_anchors.items()},
            "anchor_ids_sha256": {
                fate: observation_fingerprint(ids) for fate, ids in group_anchors.items()
            },
            "mean_DFR": float(dfr.mean()),
            "mean_defined_CFA": {
                fate: float(values[defined, j].mean()) if defined.any() else None
                for j, fate in enumerate(model["fate_names"])
            },
        }
    return environment, settings, {
        "cells": len(obs),
        "ordered_cell_ids_sha256": fingerprint,
        "transition_fingerprint": str(model["transition_fingerprint"]),
        "conditions": conditions,
    }


def snapshot():
    checksums = {}
    for source in ("aml_loom", "aml_metadata", "larry_velocity"):
        _, name, algorithm, digest = SOURCES[source]
        checksums[name] = f"{algorithm}:{digest}"
    manifest = REFERENCE.with_name("pair_case_checksums.json")
    # Normalize checkout line endings so the same public GEO list works on Windows.
    content = manifest.read_text(encoding="utf-8").encode("utf-8")
    checksums[manifest.name] = "sha256:" + hashlib.sha256(content).hexdigest()
    result = {"source_checksums": checksums, "cases": {}}
    for case in CASES:
        environment, settings, scores = summarize(case)
        for field, value in (("fit_environment", environment), ("scoring", settings)):
            if result.setdefault(field, value) != value:
                raise ValueError(f"{case} differs from the other tutorials in {field}.")
        result["cases"][case] = scores
    return result


def compare(expected, actual, path="reference"):
    if isinstance(expected, dict) and isinstance(actual, dict):
        if expected.keys() != actual.keys():
            raise ValueError(f"{path} fields differ by {sorted(expected.keys() ^ actual.keys())}")
        for key in expected:
            compare(expected[key], actual[key], f"{path}/{key}")
    elif path.endswith("/transition_fingerprint") and actual != expected:
        warnings.warn(f"{path} changed. Check the input graph and refit environment.")
    elif "/mean_" in path and isinstance(expected, float) and isinstance(actual, float):
        np.testing.assert_allclose(actual, expected, atol=ATOL, rtol=0, err_msg=path)
    elif actual != expected:
        raise ValueError(f"{path} expected {expected!r}, got {actual!r}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write-reference", action="store_true", help="Replace the baseline.")
    args = parser.parse_args()
    try:
        current = snapshot()
        if args.write_reference:
            content = json.dumps(current, indent=2, allow_nan=False) + "\n"
            REFERENCE.write_text(content, encoding="utf-8")
            print(f"Updated {REFERENCE.name}. Review the diff before committing.")
        else:
            compare(json.loads(REFERENCE.read_text(encoding="utf-8")), current)
            print("Scores and eligibility for tutorials 18, 19, 21 and 22 match the reference.")
    except (AssertionError, OSError, ValueError, KeyError) as error:
        raise SystemExit(f"Practical check failed: {error}") from None
