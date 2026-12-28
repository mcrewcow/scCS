Downstream analysis
===================

The :doc:`pancreas and Schwann examples <tutorials_downstream>` relate
gene expression to the scores from a fitted model.

Expression on the star
----------------------

``plot_gene_expression_star`` places measured expression on the same standardized
cell positions used for scCS metrics. It is a visualization of expression, not a
new scoring model. Use shared scales when comparing conditions and separate
scales when genes have very different dynamic ranges.

Expression trends
-----------------

``plot_expression_trends`` summarizes binned expression along ordering,
Conditional Fate Affinity, fate contribution, or Resolved Commitment. Binned
means are descriptive and should not be treated as independent observations.

Candidate commitment-associated genes
-------------------------------------

``get_commitment_associated_genes`` estimates partial rank associations between
gene expression and a fitted scCS outcome.

* ``inference_unit="cell_exploratory"`` is candidate generation only.
* ``inference_unit="replicate"`` aggregates biological replicate units before
  formal inference and is preferred when genuine replicate metadata exist.
* Association is not proof of a causal lineage driver.

Fate markers
------------

``get_fate_markers`` compares each annotated terminal population with the root.
These markers describe cell identity and are distinct from genes associated with
variation in future-fate commitment within the root.

Enrichment
----------

``run_commitment_enrichment`` accepts a local mapping or GMT file.
Use the genes eligible for testing as the background. Save a local copy
of the gene sets so you can repeat the analysis if an online library changes.
