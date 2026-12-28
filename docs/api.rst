API guide
=========

Choose a scorer
---------------

.. list-table::
   :header-rows: 1
   :widths: 25 35 40

   * - Scorer
     - Use
     - Main methods
   * - :class:`scCS.SingleScorer`
     - One supervised root-to-fates analysis
     - ``build_embedding``, ``fit``, ``score``, ``plot_star``
   * - :class:`scCS.PairScorer`
     - Two independent conditions
     - ``score_all_conditions``, ``replicate_table``, ``compare_conditions``
   * - :class:`scCS.MultiScorer`
     - Three or more independent conditions
     - ``compare_omnibus``, ``compare_posthoc``, ``compare_contrast``

Single-population workflow
--------------------------

.. code-block:: python

   import scCS

   scorer = scCS.SingleScorer(
       adata, root="Progenitor", branches=["Fate A", "Fate B"], obs_key="cell_type"
   )
   scorer.build_embedding(ordering_metric="pseudotime")
   scorer.fit(scoring_mode="future_fate")
   result = scorer.score()
   scorer.plot_star(color_by="conditional_fate_affinity:Fate A")

``fit`` can convert a scVelo graph or use an explicit cell-to-cell
``transition_matrix``. The :ref:`velocity-inputs` guide shows how to use
estimates from scVelo, UniTVelo, RegVelo and other packages.
Use ``result.affinity_defined`` when summarizing conditional affinity and report
reach and coverage separately. Scientific definitions are in :doc:`metrics`.

Refitting a scorer
------------------

An explicit transition matrix is copied at fit time. Changing the caller's
array later leaves the fit and its sensitivity analysis unchanged. Pass
a new matrix to use a different graph. Allow space for the saved copy,
particularly for dense arrays.

In instantaneous mode, calling ``scorer.fit(min_transition_coverage=0.5)``
updates eligibility on the existing graph. Reusing a projection keeps
omitted settings. A new graph starts with the default coverage threshold
of 0.05 and normalization of retained mass enabled unless you override
them. Projected vectors supplied directly have no graph coverage test.

Reading a saved analysis
------------------------

Calling ``scorer.score()`` writes the result to the input AnnData by
default. For a future-fate fit, the following example reads the anchor
cell IDs of the first selected fate. The same lookup works after reopening
the exported H5AD.

.. code-block:: python

   model = adata.uns["sccs_v08"]["future_fate"]
   keys = dict(zip(model["outcome_names"], model["anchor_keys"]))
   fate = model["fate_names"][0]
   anchor_ids = model["anchor_cell_ids"][keys[fate]]

In 1.0.3, ``outcome_names`` keeps each original label and ``anchor_keys``
identifies its HDF5 entry. This preserves names such as ``A/B`` and
``A%2FB`` as distinct fates. Earlier files can lack ``anchor_keys``.
The same keys apply to ``anchor_state_indices`` and to diagnostics for
the selected fates. Exporting a refit without competitors removes the
previous ``sccs_competing_outcome_probability`` matrix from ``adata.obsm``.

Condition workflow
------------------

For two conditions, identify the columns containing condition labels and
independent biological samples. Fit the same supervised furcation across both
conditions before testing a specific fate.

.. code-block:: python

   pair = scCS.PairScorer(
       adata, root="Progenitor", branches=["Fate A", "Fate B"],
       obs_key="cell_type", condition_obs_key="condition",
       replicate_obs_key="sample_id",
   )
   pair.build_embedding(ordering_metric="pseudotime")
   pair.fit(scoring_mode="future_fate")
   results = pair.score_all_conditions()
   replicates = pair.replicate_table(results)
   comparison = pair.compare_conditions(
       results, metric="conditional_fate_affinity", fate="Fate A"
   )

Undefined replicate outcomes raise by default. The comparison reports any
explicit exclusions. See :doc:`condition_inference`.

Common follow-up tasks
----------------------

* Diagnostics: ``preflight()``, ``result.anchor_diagnostics_frame()``.
* Sensitivity: ``scorer.sensitivity_analysis()`` for future-fate horizon/anchor grids.
* Figures: ``plot_star_panels()``, ``plot_commitment_heatmap()``, ``plot_rose()``.
* Expression: ``plot_gene_expression_star()``, ``get_commitment_associated_genes()``.
* Persistence: ``save()`` and ``SingleScorer.load()``.

All supported methods, parameters, result fields, compatibility aliases, and
low-level solvers remain available in :doc:`api_advanced`.
