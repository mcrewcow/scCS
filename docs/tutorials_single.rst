SingleScorer
============

Score and visualize one annotated furcation. Both examples start from a
:doc:`fitted velocity graph <tutorial_inputs>` and cover ordering, diagnostics,
future-fate scoring and export. To run optional enrichment in the pancreas
example, put a local mouse gene set file named ``gene_sets.gmt`` beside the
notebook.

Both sensitivity sweeps use a separate scorer. The original ``scorer``
and ``result`` retain the reference settings for subsequent analysis and
for the saved H5AD.

.. toctree::
   :maxdepth: 1

   tutorials/01_pancreas_single_scorer
   tutorials/02_schwann_single_scorer
