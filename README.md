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


## Choosing an scCS analysis

Start with a root population, at least two candidate fates and a directed transition graph.
Count the conditions you want to compare. Replicate libraries within one condition
still count as one condition.

| Study design | Scorer | Example |
| --- | --- | --- |
| Describe one condition | `SingleScorer` | [Pancreatic endocrine fates](https://sccs-py.readthedocs.io/en/latest/tutorials/01_pancreas_single_scorer.html) |
| Compare two conditions | `PairScorer` | [Two-group comparison](https://sccs-py.readthedocs.io/en/latest/tutorials/03_pancreas_pair_scorer.html) |
| Compare three or more conditions | `MultiScorer` | [Retinal development across four ages](https://sccs-py.readthedocs.io/en/latest/tutorials/25_clark_fetal_retina_multiscorer.html) |

[![Figure 5. Choosing an scCS analysis by condition count, cell ordering, scoring mode, graph scope, replication and desired outputs.](https://sccs-py.readthedocs.io/en/latest/_static/choosing-an-sccs-analysis.png)](https://sccs-py.readthedocs.io/en/latest/_static/choosing-an-sccs-analysis.png)

*Figure 5 from the scCS manuscript.* Select the image to enlarge it, or read
the [method selection guide](https://sccs-py.readthedocs.io/en/latest/method_selection.html).

### Start with the notebooks

Follow the [local setup](https://sccs-py.readthedocs.io/en/latest/installation.html#tutorial-environment) or browse the
[executed tutorials](https://sccs-py.readthedocs.io/en/latest/tutorials.html).
The [input guide](https://sccs-py.readthedocs.io/en/latest/tutorial_inputs.html) explains which objects are ready to score.
On Read the Docs, expand **Preparation code** to inspect setup steps. In
JupyterLab, **Run All** executes folded cells too.

For a worked example of what happens when a path leaves a branch and returns,
see [Choosing a model for future fate](https://sccs-py.readthedocs.io/en/latest/tutorials/07_method_selection.html).
The [mathematical framework](https://sccs-py.readthedocs.io/en/latest/mathematical_framework.html)
derives the discounted hitting probabilities and signed ordering flux.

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

For the 1.0.3 examples, start in the [source checkout](https://github.com/mcrewcow/scCS)
beside `pyproject.toml` with Python 3.12. Install the tutorial dependencies for
the Quick start and examples below.

```bash
python -m pip install -c constraints-tutorials.txt -e ".[tutorials]"
```

For scoring a supplied transition matrix, `python -m pip install .` installs
the core package. Choose `".[velocity]"` for scVelo or `".[all]"` for the
additional analysis tools. An unpinned `pip install scCS-py` selects the
latest PyPI release, which can differ from this checkout. Record the Git
commit alongside the package version when reproducing a run. See the
[installation guide](https://sccs-py.readthedocs.io/en/latest/installation.html) for JupyterLab and CellRank.

## Velocity inputs

You can estimate RNA velocity with **scVelo, UniTVelo, RegVelo**, or any other
package that provides velocity estimates for your cells. The estimator and
the transition model are separate choices.

- With a standard scVelo velocity graph, call `scorer.fit(scoring_mode="future_fate")`.
  scCS uses the scVelo adapter to obtain transition probabilities.
- With a cell-to-cell transition matrix `T`, call
  `scorer.fit(transition_matrix=T, scoring_mode="future_fate")`.
  This works with SingleScorer, PairScorer and MultiScorer without scVelo.
- If you have a cell-by-gene velocity matrix, use the estimator's recommended
  workflow to construct a directed cell-to-cell transition matrix first.

Use a finite, nonnegative matrix of shape `(adata.n_obs, adata.n_obs)`.
Both axes must follow `adata.obs_names`, with source cells in rows and
destination cells in columns. The [input guide](https://sccs-py.readthedocs.io/en/latest/tutorial_inputs.html#velocity-inputs)
shows how to run preflight checks and fit a supplied matrix.

## Quick start: future-fate scoring

```python
import scCS
from scCS import tutorials as tut

adata = tut.pancreas()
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

Use `result.selected_path_coverage` or `result.projection.transition_coverage`
to read one-step coverage. A zero value gives zero signed flux by convention.
Paths can still return to the selected cells on the full graph.
For condition results and plots, `transition_coverage` remains valid.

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

This example uses the Schwann annotations. The selected root and branches
take precedence over the broader `assignments` labels. Only cells outside
those populations can become competing endpoints here. Inspect the excluded
counts and choose rules appropriate to your study.

```python
import scCS
from scCS import tutorials as tut

schwann = tut.schwann()
root = "Common Progenitor"
branches = ["Gut", "Gut neuron", "ChC"]
outside = ~schwann.obs["cell_type_new"].isin([root, *branches])
competitors = {}
for name, label in {"Sensory": "Sensory", "Sympathetic": "Symp"}.items():
    matches = schwann.obs["assignments"].eq(label)
    print(name, "excluded from competitors", int((matches & ~outside).sum()))
    competitors[name] = (matches & outside).to_numpy(dtype=bool)

schwann_scorer = scCS.SingleScorer(
    schwann, root=root, branches=branches, obs_key="cell_type_new"
)
schwann_scorer.build_embedding(ordering_metric="inverse_cytotrace_pseudotime")
schwann_scorer.fit(
    scoring_mode="future_fate",
    future_fate_options={"effective_horizon": 64, "competing_outcomes": competitors},
)
schwann_result = schwann_scorer.score()
```

Without explicit competitors, unmodelled futures remain unresolved. This is safer
than automatically converting large annotated groups into terminal outcomes.

## Quick start: instantaneous scoring

Return to the pancreas `scorer` from the first Quick start.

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

Use your own fitted `adata` with the Schwann annotations shown here and two
observed conditions. Supply independent biological sample IDs in `sample_id`.
The unscored tutorial input lacks these study columns. See
[tutorial 04](https://sccs-py.readthedocs.io/en/latest/tutorials/04_schwann_pair_scorer.html) for a simulated example.

```python
import scCS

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

Start from this checkout so the notebooks and their helpers match. In a
Python 3.12 environment, run these commands beside `pyproject.toml`.

```bash
python -m pip install -c constraints-tutorials.txt -e ".[tutorials]"
jupyter lab tutorials/
```

Open **01** for the pancreas or **02** for the Schwann furcation. The first
analysis step is loading an unscored AnnData with fitted velocity.

```python
from scCS import tutorials as tut

adata = tut.pancreas()
```

If you have the optional data archives, extract them beside `pyproject.toml`.
The [input guide](https://sccs-py.readthedocs.io/en/latest/tutorial_inputs.html) covers file locations, provenance
and rebuilding the fits. If no local input or cache is available, the
pancreas and Schwann loaders check GitHub for a matching release asset.
They verify each downloaded H5AD and reuse it on subsequent runs. If the
asset is absent, the loaders fit the original data once and cache the result.

| Question | Tutorials |
| --- | --- |
| Which fates can the root reach? | 01–02 with SingleScorer |
| How do two or more groups differ? | 03–06 with PairScorer and MultiScorer |
| How does the method behave on complex branches? | 07–09 |
| Which genes track the score? | 10–11 |
| How does the solver scale? | 12 |
| How does the method behave in controlled tests? | 13–17 and 20 |
| How do observed conditions, samples or ages compare? | 18–19, 21–22 and 25 |

Tutorials 03–06 explicitly simulate technical samples and a known transition
shift. To use real biological replicates, set `STUDY_PATH` and update the
design and furcation in the notebook. This skips the simulation.

The [practical cases](https://sccs-py.readthedocs.io/en/latest/tutorials_practical.html) include AML, LARRY,
chromaffin cells, B cells and embryonic mouse retina. Tutorials 18, 19,
21 and 22 each download one verified reference fit from the v1.0.2
release. See the [input guide](https://sccs-py.readthedocs.io/en/latest/tutorial_inputs.html) for offline use,
source credits and optional rebuilding. Use the current checkout for
these examples. The v1.0.2 data remain compatible with 1.0.3.
Tutorial 25 tracks retinal progenitors across four ages. It downloads and verifies the
[fitted retinal object](https://github.com/mcrewcow/scCS/releases/download/v1.0.1/Clark_retina_velocity_fitted.h5ad) on first use.
Datasets stay outside the Python package.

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
scalability notebook, or use the
[standalone or Slurm instructions](https://sccs-py.readthedocs.io/en/latest/scalability.html).
The runner fails when the entire problem cannot be allocated.
