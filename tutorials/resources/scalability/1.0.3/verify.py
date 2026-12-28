"""Check the two scCS 1.0.3 timing records and the synthetic graph solution."""

import csv
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent


def read_csv(name):
    with (HERE / name).open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def check(ok, description):
    if not ok:
        raise ValueError(description)


def compare(record, key, expected, atol=0.0):
    if isinstance(expected, (int, float)) and not isinstance(expected, bool):
        ok = math.isclose(float(record[key]), expected, rel_tol=1e-13, abs_tol=atol)
    else:
        ok = str(record[key]) == str(expected)
    check(ok, f"{key} expected {expected}, found {record[key]}")


def main():
    run = json.loads((HERE / "run.json").read_text(encoding="utf-8"))
    graph = json.loads((HERE / "graph_200m.json").read_text(encoding="utf-8"))
    metric, = read_csv("metric_transform_results.csv")
    first, skipped = read_csv("status_200m.csv")
    transform, solve = read_csv("measurements.csv")
    n = 200_000_000
    check(run["cells"] == graph["cells"] == n, "Incorrect cell count")
    check(run["versions"]["scCS"] == graph["scCS_version"] == "1.0.3", "Wrong release")
    check(run["hardware"]["platform"] == graph["platform"], "Platform mismatch")
    compare(graph, "python", run["hardware"]["python"])
    for key in ("numpy", "scipy"):
        compare(graph, key, run["versions"][key])
    for raw in (run, graph):
        check(raw["scientific_scoring_chunked"] is False, "Expected unchunked workload")
    for raw, status in zip(run["workloads"], (first, skipped)):
        for key in ("status", "workload", "n_cells"):
            compare(status, key, raw[key])
    compare(skipped, "status", "SKIPPED_INSUFFICIENT_MEMORY")
    compare(skipped, "workload", "full_DFFP_graph_solve")
    compare(metric, "n_cells", n)
    compare(metric, "status", "MEASURED")
    compare(metric, "workload", "cellwise_DFFP_metrics")
    compare(metric, "min_reach", 1e-6)
    compare(metric, "n_defined_affinity", n - 214)
    compare(metric, "n_undefined_affinity", 214)
    for record in (first, run["workloads"][0]):
        compare(record, "status", "MEASURED")
        compare(record, "workload", metric["workload"])
        for key in ("elapsed_seconds", "checksum"):
            compare(record, key, float(metric[key]))
        compare(record, "peak_rss_gb", float((HERE / "metric_transform_results.peak").read_text()))

    for row, raw, file, peak, outcomes, dtype in (
        (transform, metric, "metric_transform_results.csv", first, 4, "float32"),
        (solve, graph, "graph_200m.json", graph, 3, "float64"),
    ):
        compare(row, "source", file)
        compare(row, "n_cells", n)
        compare(row, "status", "MEASURED")
        compare(row, "input_dtype", dtype)
        compare(row, "n_outcomes", outcomes)
        compare(row, "scientific_scoring_chunked", False)
        compare(row, "peak_rss_gb", float(peak["peak_rss_gb"]))
        for key in ("elapsed_seconds", "cells_per_second", "checksum"):
            compare(row, key, float(raw[key]))
        seconds = float(raw["elapsed_seconds"])
        check(seconds > 0, "Invalid elapsed time")
        compare(raw, "cells_per_second", n / seconds)
    compare(transform, "workload", metric["workload"])
    compare(solve, "workload", skipped["workload"])
    compare(run, "metric_fates", 4)
    compare(graph, "dtype", "float64")
    compare(graph, "solver", "iterative")
    compare(graph, "outcomes", 3)
    for row in (solve, graph):
        compare(row, "degree", 4)
        compare(row, "effective_horizon", 64)
        compare(row, "tolerance", 1e-6)
        compare(row, "converged", True)

    # For this graph only, each transient row has three anchor slots and one
    # forward slot. The last row's forward slot also goes to anchor zero.
    # That duplicate contribution gives the maximum update 2*a**k at step k.
    a = (64 / 65) / 4
    k = 1
    while 2 * a**k > graph["tolerance"]:
        k += 1
    # Sum first hits over paths of i steps. Three anchors start at unit mass.
    # Each additional step removes one transient start from the count.
    mass = 3 + sum((3 * (n - 3 - i + 1) + 1) * a**i for i in range(1, k + 1))
    # Mean over three outcome columns plus mean unresolved probability.
    checksum = 1 - 2 * mass / (3 * n)
    for row in (graph, solve):
        compare(row, "iterations", k)
        compare(row, "residual", 2 * a ** (k + 1), atol=1e-15)
        compare(row, "checksum", checksum, atol=1e-15)
    print(f"Verified both {n:,}-cell records and the graph solution after {k} iterations.")


if __name__ == "__main__":
    main()
