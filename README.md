# scCS

[![PyPI version](https://img.shields.io/pypi/v/scCS-py)](https://pypi.org/project/scCS-py/)
[![Monthly PyPI downloads](https://static.pepy.tech/badge/sccs-py/month)](https://pepy.tech/projects/sccs-py)
[![Read the Docs build](https://readthedocs.org/projects/sccs-py/badge/?version=latest)](https://sccs-py.readthedocs.io/en/latest/)
[![Tests and package checks](https://github.com/mcrewcow/scCS/actions/workflows/python-package.yml/badge.svg?branch=main)](https://github.com/mcrewcow/scCS/actions/workflows/python-package.yml?query=branch%3Amain)

**scCS** is a supervised framework for quantifying cell-fate commitment at a
manually annotated furcation. You provide one root population, two or more
candidate fate populations, an ordering coordinate, and an RNA-velocity
transition graph. scCS standardizes the trajectory as a root-plus-star display
while keeping the scientific calculation tied to the original biological graph.

scCS does **not** infer topology, discover terminal states, or replace RNA
velocity. It answers a narrower question:

> Given a biologically justified root and candidate fates, how strongly and how
> specifically is each cell associated with those futures, and is it moving
> forward, backward, or ambiguously along the supplied ordering?


## Start here

New to scCS? Read the [Introduction](https://sccs-py.readthedocs.io/en/latest/introduction.html) before the API pages. It explains what scCS assumes, how DFFP differs from a projected velocity vector, how to choose a scorer and ordering, and how to interpret CFA, DFR, FFS, RC, UFP, and SOF together. The [Mathematical framework](https://sccs-py.readthedocs.io/en/latest/mathematical_framework.html) page derives the discounted hitting-probability equations and Signed Ordering Flux step by step.

Recommended learning order:

1. [Introduction](https://sccs-py.readthedocs.io/en/latest/introduction.html) and [mathematical framework](https://sccs-py.readthedocs.io/en/latest/mathematical_framework.html);
2. [Pancreas or Schwann SingleScorer tutorial](https://sccs-py.readthedocs.io/en/latest/tutorials_single.html);
3. [Methods and interpretation tutorials](https://sccs-py.readthedocs.io/en/latest/tutorials_methods.html);
4. [PairScorer](https://sccs-py.readthedocs.io/en/latest/tutorials_pair.html) or [MultiScorer](https://sccs-py.readthedocs.io/en/latest/tutorials_multi.html) for replicate-aware conditions;
5. [Downstream analysis](https://sccs-py.readthedocs.io/en/latest/tutorials_downstream.html) and [scalability](https://sccs-py.readthedocs.io/en/latest/tutorials_scalability.html).

For interpretation beyond the standard workflow, explore [Non-trivial questions](https://sccs-py.readthedocs.io/en/latest/tutorials_validation.html): abundance versus fate affinity, horizon and anchor choices, reversible dynamics, uncertainty, and the relationship to CellRank. The [Practical cases](https://sccs-py.readthedocs.io/en/latest/tutorials_practical.html) cover AML, LARRY, embryonic chromaffin development, B-cell differentiation and developing mouse retina across four embryonic ages.

## Two explicit scoring modes

scCS keeps two scientifically different questions separate.

### Discounted Future-Fate Propagation — recommended for fate identity

**Discounted Future-Fate Propagation (DFFP)** is implemented by
`scoring_mode="future_fate"`. It calculates geometrically discounted hitting
probabilities on the original RNA-velocity transition graph. Paths may leave the
selected cells and return. The star does not define the probabilities.

The principal outputs and documentation terms are:

- **Conditional Fate Affinity (CFA)** — `future_fate_affinity` — conditional probability across the supervised fates;
- **Discounted Fate Reach (DFR)** — `future_fate_reach`, the discounted probability of reaching any supervised fate anchor;
- **Future-Fate Specificity (FFS)** — `1 - normalized entropy(affinity)`;
- **Resolved Commitment (RC)** — `reach_supported_specificity`, reach multiplied by specificity;
- **Unresolved Future Probability (UFP)** — `unresolved_probability`, the probability that the discounted process stops first;
- **Signed Ordering Flux (SOF)** — `signed_progression`, the expected change in the supplied ordering after
  conditioning on transitions retained within the selected furcation.

Fate identity and progression are independent. A cell can retain a strong future
association with a fate while moving backward, turning, looping, or showing mixed
motion. scCS therefore does not require every annotated branch to move monotonically
outward.

### Instantaneous transition pushforward — retained for local direction

`scoring_mode="instantaneous"` projects the immediate transition-induced
displacement into the supervised simplex geometry and calculates cosine-softmax
directional affinity. This remains useful when the scientific question is local
velocity direction rather than future reachability.

The two modes are not interchangeable. The documentation and method-selection
tutorial explain the distinction and the validation that led to the discounted
future-fate mode.

## Installation

For a reproducible tutorial environment from a source checkout, follow the
[installation guide](https://sccs-py.readthedocs.io/en/latest/installation.html).
The repository includes executed notebooks; their figures are also available
in the [tutorial documentation](https://sccs-py.readthedocs.io/en/latest/tutorials.html).


```bash
pip install scCS-py
```

RNA-velocity utilities require the optional scVelo dependency:

```bash
pip install "scCS-py[velocity]"
```

For all optional analysis features:

```bash
pip install "scCS-py[all]"
```

## Quick start: future-fate scoring

```python
import scCS

scorer = scCS.SingleScorer(
    adata,
    root=("Ngn3 high EP", "Pre-endocrine"),
    branches=["Alpha", "Beta", "Delta", "Epsilon"],
    obs_key="clusters",
)

# Any validated continuous ordering may be used: latent time, velocity
# pseudotime, diffusion pseudotime, Palantir pseudotime, or another justified
# progression coordinate.
scorer.build_embedding(ordering_metric="latent_time")

scorer.fit(
    scoring_mode="future_fate",
    future_fate_options={
        "effective_horizon": 64,
        "anchor_quantile": 0.90,
        "min_anchor_cells": 10,
        "progression_scale": "rank",
    },
)

result = scorer.score()
print(result.summary())

scorer.plot_star(result, color_by="future_fate_reach")
scorer.plot_star(result, color_by="future_fate_specificity")
scorer.plot_star(result, color_by="reach_supported_specificity")
scorer.plot_star(result, color_by="signed_progression")
scorer.plot_star(result, color_by="future_fate_affinity:Beta")
```

The established metric names remain available for compatibility. In future-fate
mode their explicit meanings are:

| Compatibility name | Future-fate meaning |
|---|---|
| `directional_affinity` | future-fate affinity |
| `commitment_strength` | future-fate reach |
| `directional_entropy` | future-fate entropy |
| `directional_specificity` | future-fate specificity |
| `specific_commitment` | reach-supported specificity |
| `commitment_contribution` | discounted fate probability by fate |
| `progression_velocity` | signed ordering progression |
| `transition_coverage` | one-step selected-path coverage |

Additional read-only terminology aliases are available as
`conditional_fate_affinity`, `discounted_fate_reach`, `resolved_commitment`,
`signed_ordering_flux`, and `unresolved_future_probability`.

Condition scorers also accept explicit aliases such as
`metric="future_fate_affinity"`, `metric="future_fate_reach"`, and
`metric="reach_supported_specificity"`.

### Missingness and interpretation

CFA, future-fate entropy and FFS are undefined (`NaN`) below the configured supervised-fate reach threshold. Condition summaries exclude these cells from conditional metrics and report the valid counts/fractions; RC is zero for these cells. Always compare conditional preference together with DFR, UFP and defined-affinity coverage. Missing CFA is not uniform preference. The horizon is a graph-step discount, not calibrated physical time; reach and specificity alone do not establish irreversible commitment.

Instantaneous mode remains the API default for compatibility. The revised biological tutorials explicitly select `scoring_mode="future_fate"`. In a two-fate instantaneous star, collinear displacements have identical cosine affinities regardless of magnitude; this limits its use for quantitative fate mixtures.

## Optional competing outcomes

Competing outcomes are never guessed silently. Supply them as full-data Boolean
masks or full-data indices when they are biologically justified:

```python
scorer.fit(
    scoring_mode="future_fate",
    future_fate_options={
        "effective_horizon": 64,
        "competing_outcomes": {
            "Sensory": adata.obs["assignments"].eq("Sensory").to_numpy(),
            "Sympathetic": adata.obs["assignments"].eq("Symp").to_numpy(),
        },
    },
)
```

Without explicit competitors, unmodelled futures remain unresolved. This is safer
than automatically converting large annotated groups into terminal outcomes.

## Quick start: instantaneous scoring

```python
scorer.build_embedding(ordering_metric="latent_time")
scorer.fit(scoring_mode="instantaneous")
instantaneous = scorer.score()

scorer.plot_star(instantaneous, color_by="affinity:Beta")
scorer.plot_direction_strength_map(instantaneous)
scorer.plot_rose(instantaneous)
```

Scientific velocity-vector diagnostics, rose plots derived from velocity angles,
and scVelo grids on the display star are defined only for instantaneous mode.
Future-fate mode deliberately does not manufacture a star-space scientific
velocity vector.

## Choosing an ordering

The ordering is a supervised model input, not an estimate invented by scCS.
Use a continuous coordinate that is coherent for the selected trajectory and
oriented so larger values mean later progression. Typical choices include:

- dynamical latent time;
- velocity pseudotime;
- diffusion pseudotime;
- Palantir pseudotime;
- CytoTRACE-derived ordering;
- experimentally justified continuous developmental time.

Validate the ordering against independent biology whenever possible. A smooth
star is not evidence that an ordering is correct.

## Interpreting complex branches

Unusual branch dynamics are not automatically errors.

- **Retrograde branch:** strong fate affinity with negative signed progression.
- **Loop or turn:** fate identity may remain stable while progression changes sign.
- **Mixed branch:** low specificity or low probability margin may be biologically real.
- **Non-sink-like endpoint:** inspect anchor transition diagnostics when late annotated cells
  transition toward root, another fate, or outside the selected path.

Anchor diagnostics are warnings for interpretation, not requirements that all
terminal populations behave as simple outward sinks.

## Pairwise and multi-condition inference

`PairScorer` and `MultiScorer` fit one pooled scientific model and perform formal
inference on biological-replicate summaries.

```python
pair = scCS.PairScorer(
    adata,
    root="Common Progenitor",
    branches=["Gut", "Gut neuron", "ChC"],
    obs_key="cell_type_new",
    condition_obs_key="condition",
    replicate_obs_key="sample_id",
)
pair.build_embedding(ordering_metric="inverse_cytotrace_pseudotime")
pair.fit(
    scoring_mode="future_fate",
    future_fate_options={"effective_horizon": 64},
)
condition_results = pair.score_all_conditions(population="root")

stats = pair.compare_conditions(
    condition_results,
    metric="future_fate_affinity",
    fate="ChC",
)
```

Formal inference requires biological replicates. Cell-level values are descriptive
and enter only the within-replicate level of the hierarchical bootstrap. At least
four, and preferably five to six or more, independent replicates per condition are
recommended.

## Why this method

The methodological tutorials document the alternatives tested during development:

1. direct transition pushforward into fixed star vertices;
2. continuous straight branch coordinates;
3. scVelo projection onto the display star;
4. re-fitting neighbors or velocity on scCS coordinates;
5. local trajectory-tangent straightening;
6. first-exit absorbing models;
7. unlimited full-graph absorption;
8. discounted future-fate hitting probabilities.

The selected method preserves source-graph dynamics, allows leave-and-return paths,
avoids circular neighborhoods defined by the supervised star, does not force loops
or retrograde branches to look outward, and stabilizes before unlimited graph mixing.
See **Method selection** in the documentation and the package-backed decision notebook.

## Documentation and tutorials

The repository contains six complete dataset-specific scorer guides:

- pancreas SingleScorer;
- RegVelo Schwann SingleScorer;
- pancreas PairScorer;
- RegVelo Schwann PairScorer;
- pancreas MultiScorer;
- RegVelo Schwann MultiScorer.

It also contains:

- a visual DFFP method-selection tutorial;
- a visual guide to turning, loop-like, mixed, and retrograde branches;
- a package-backed pancreas and Schwann method-decision reproduction;
- dedicated pancreas and Schwann downstream-analysis tutorials;
- a single-process, in-memory, no-chunking scalability notebook whose exact
  target ladder extends to 200 million cells.

The pancreas and Schwann tutorials load their public datasets and prepare RNA velocity.
Completed preprocessing fits are cached for reuse across notebooks. The Schwann tutorials use dynamical velocity as
their primary model. Every guide covers ordering validation, preflight diagnostics,
discounted future-fate scoring, anchor and horizon sensitivity, population and
cell-level visualization, native/display velocity QC, gene-expression visualization,
replicate-aware inference where applicable, and reproducible export. PairScorer and
MultiScorer notebooks include a clearly labeled controlled demonstration mode and a
separate real-study path requiring genuine condition and biological-replicate
metadata.

Run the Practical cases from a repository checkout. The AML, LARRY, chromaffin and B-cell notebooks download their own inputs. The [embryonic retina MultiScorer tutorial](https://sccs-py.readthedocs.io/en/latest/tutorials/25_clark_fetal_retina_multiscorer.html) compares how neurogenic progenitors reach RGC, photoreceptor and amacrine/horizontal precursors from E12 to E18. To rerun the figures, download the fitted Clark H5AD from the [v1.0.1 release assets](https://github.com/mcrewcow/scCS/releases/tag/v1.0.1) and follow the [retina input guide](https://sccs-py.readthedocs.io/en/latest/clark_retina_data.html). The datasets are separate downloads from the Python package. See the [Practical cases input guide](https://sccs-py.readthedocs.io/en/latest/tutorials_practical.html#data-needed-to-run-the-cases).

The repository also contains a method-selection tutorial explaining rejected
alternatives, a guide to complex/loop-like/retrograde branches, and the package-API
reproduction of the pancreas and RegVelo Schwann decision benchmark, together with
API reference, diagnostics, scalability guidance, and a
[Changelog](https://sccs-py.readthedocs.io/en/latest/changelog.html).

Documentation: https://sccs-py.readthedocs.io/

## Scope and limitations

- scCS is supervised and does not discover topology.
- Future-fate results depend on the velocity graph, ordering, fate annotations,
  endpoint-anchor definition, and effective horizon.
- `effective_horizon=64` is a validated default, not a universal biological time unit.
- Endpoint anchors need not be perfect sinks, but weak sink behavior should be reported.
- Paired and repeated-measure condition designs are not silently approximated.
- Gene associations are candidate associations, not causal lineage drivers.
- The star is a standardized display; it is not an inverse map of UMAP or gene space.

## Citation

For the preliminary biological ideas, cite Kriukov et al., *Single-cell transcriptomics reveals reversible microglia/macrophage activation after human retinal neuron transplantation into mouse retina*, iScience (2026), DOI [10.1016/j.isci.2026.117232](https://doi.org/10.1016/j.isci.2026.117232). The redesigned methods are described separately in the [methods preprint](https://doi.org/10.64898/2026.07.27.741070). See `CITATION.cff`. Record the exact software version, scoring mode, ordering, effective horizon, anchors and velocity model in analyses.


## Exact 200-million-cell no-chunk run

The scalability tutorial measures complete in-memory DFFP problems only. On a
high-memory host, set `SCCS_SCALABILITY_PROFILE=exact_200m` before running the
scalability notebook, or use
`benchmarks/v08/run_dffp_200m_no_chunk.py`. The runner fails when the entire
problem cannot be allocated; it never substitutes a chunked calculation.
