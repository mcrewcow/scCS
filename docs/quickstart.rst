Quick start
===========

This page shows the minimum future-fate workflow. Read :doc:`introduction` for
conceptual orientation and :doc:`mathematical_framework` for the equations.

Prepare the data
----------------

Prepare an AnnData object with cell annotations and a continuous ordering.
Velocity estimates can come from scVelo, UniTVelo, RegVelo or another
package. If you already have a cell-to-cell transition matrix, follow
:ref:`velocity-inputs` to pass it directly to the scorer.

The example below uses a scVelo graph. Use the :doc:`tutorial environment
<installation>` and load the :doc:`fitted pancreas input <tutorial_inputs>`.

.. code-block:: python

   from scCS import tutorials as tut

   adata = tut.pancreas()
   print(adata.obs["clusters"].value_counts())

Inspect the native embedding and velocity field before interpreting the
scores. The :doc:`pancreas example <tutorials/01_pancreas_single_scorer>`
shows how to compare the velocity field with the annotations and ordering.

Fit Discounted Future-Fate Propagation
--------------------------------------

.. code-block:: python

   import scCS

   scorer = scCS.SingleScorer(
       adata,
       root=("Ngn3 high EP", "Pre-endocrine"),
       branches=["Alpha", "Beta", "Delta", "Epsilon"],
       obs_key="clusters",
   )

   report = scorer.preflight(ordering_metric="latent_time")
   print(report.to_frame())
   report.raise_for_errors()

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

Read the result
---------------

.. code-block:: python

   scorer.plot_star(result, color_by="future_fate_affinity:Beta")
   scorer.plot_star(result, color_by="future_fate_reach")
   scorer.plot_star(result, color_by="future_fate_specificity")
   scorer.plot_star(result, color_by="reach_supported_specificity")
   scorer.plot_star(result, color_by="signed_progression")

CFA answers which future is favored. DFR answers how much probability reaches a
supplied fate. FFS answers how decisive the distribution is. SOF independently
reports forward or retrograde motion.

Check sensitivity
-----------------

Repeat the fit across plausible effective horizons and anchor quantiles. Inspect
``result.anchor_diagnostics_frame()`` and compare per-cell CFA across fits.
The :doc:`sensitivity analysis <tutorials/09_package_decision_reproduction>`
shows how to quantify agreement between fits.

Instantaneous mode
------------------

.. code-block:: python

   scorer.fit(scoring_mode="instantaneous")
   instantaneous = scorer.score()
   scorer.plot_direction_strength_map(instantaneous)
   scorer.plot_rose(instantaneous)

Instantaneous mode measures local direction in the supervised geometry. See
:doc:`how local motion and future outcomes can differ <tutorials/07_method_selection>`
for a worked comparison with DFFP.
