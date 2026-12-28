Introduction
============

Which endocrine cell type is a pancreatic progenitor most likely to
reach? Is it moving forward in latent time? scCS uses an RNA-velocity
graph to answer these questions separately for each cell.

.. image:: _static/scCS_overview.png
   :alt: Overview of the scCS workflow
   :align: center
   :width: 100%

You supply the starting population, the candidate fates and a continuous
ordering of cells. The star plot places the starting population in the
center and each fate on a separate arm. The original graph determines
how the cells connect.

Required inputs
---------------

RNA velocity can come from **scVelo, UniTVelo, RegVelo** or another package.
For future-fate scoring, use a compatible scVelo graph or pass the directed
cell-to-cell transition matrix explicitly. See :ref:`velocity-inputs` for
the expected dimensions and a worked example.

.. list-table::
   :header-rows: 1
   :widths: 24 38 38

   * - Input
     - Purpose
     - Typical source
   * - RNA-velocity transition graph
     - Defines directed future transitions in the original biological manifold
     - A scVelo velocity graph or a cell-to-cell transition matrix from your chosen workflow
   * - Root annotation
     - Defines the shared incoming population
     - Curated cell-type or state annotation
   * - Fate annotations
     - Defines the candidate supervised outcomes
     - Curated terminal or branch populations
   * - Continuous ordering
     - Orders cells, selects late anchors, and defines signed progression
     - Latent time, velocity pseudotime, diffusion pseudotime, CytoTRACE-derived ordering, or experimental time
   * - Conditions and replicates, optional
     - Enables replicate-first PairScorer or MultiScorer inference
     - Genuine biological metadata

Reading the scores
------------------

Discounted Future-Fate Propagation (DFFP) estimates how often paths on the
graph reach each fate before stopping. The :doc:`metrics` page explains
each score and gives the corresponding Python names.

.. image:: _static/metric_interpretation.png
   :alt: Interpretation of reach, specificity, and signed progression
   :align: center
   :width: 70%

Worked interpretation
---------------------

Consider a progenitor with a 0.55 probability of reaching any of four
pancreatic fates. Among paths that reach a fate, 75% reach Beta, 10% Alpha,
10% Epsilon and 5% Delta. The overall probability of reaching Beta is
therefore 0.55 × 0.75 = 0.4125.

This distribution gives a specificity of about 0.404 and resolved
commitment of about 0.222. If the cell's signed ordering flux is −0.03,
its immediate motion is backward along the ordering even though Beta
remains the most likely destination.

Which scorer should I use?
--------------------------

Use the :doc:`decision diagram <method_selection>` to connect your study
design to a scorer, scoring mode and graph. Count experimental conditions
separately from the libraries that represent each condition.

.. list-table::
   :header-rows: 1

   * - Scientific design
     - Scorer
     - Inference level
   * - One dataset or one condition
     - ``SingleScorer``
     - Cell and population summaries
   * - Two independent conditions
     - ``PairScorer``
     - Biological-replicate permutation and bootstrap
   * - Three or more independent conditions
     - ``MultiScorer``
     - Omnibus tests, post-hoc comparisons, and planned contrasts

Which scoring mode should I use?
--------------------------------

Use ``scoring_mode="future_fate"`` for the probability of reaching an
endpoint. The default ``scoring_mode="instantaneous"`` measures the
direction of the next step on the star. The :doc:`five-state example
<tutorials/07_method_selection>` shows how the two answers can differ.

Try the :doc:`quickstart` with the pancreas dataset.
