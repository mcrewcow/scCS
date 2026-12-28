Diagnostics
===========

Why is the flux zero?
---------------------

Look at ``result.selected_path_coverage``. When almost no outgoing
probability stays in the selected cells, scCS assigns zero flux. A cell
can still reach a fate by leaving the selected cells and returning.
With good coverage, inspect the local velocity field for movements that
cancel out.

If an entire branch runs backward, check which end of the ordering
represents later cells. Large ties and missing values can also obscure
the direction of motion.

Why are so many affinities missing?
-----------------------------------

Below ``min_reach``, there is too little probability to compare fates.
After fitting, ``scorer.preflight()`` distinguishes dead ends from roots
that cannot reach a selected anchor before encountering a competing one.
A reachable anchor can still have low probability if the path is long
or unlikely. On large datasets, allow memory for a reversed sparse graph.

How much do the endpoints matter?
---------------------------------

Inspect ``result.anchor_diagnostics_frame()`` to see where transitions
from the chosen endpoint cells lead. If they often return to the root,
try a different cutoff for the late cells and compare the results.

For the :doc:`quickstart` example, vary both the horizon and anchor cutoff.

.. code-block:: python

   scorer.preflight(ordering_metric="latent_time").display()
   sensitivity = scorer.sensitivity_analysis(
       effective_horizons=[32, 64, 128],
       anchor_quantiles=[0.85, 0.90, 0.95],
   )

This runs nine graph solves and keeps the original fit. Compare reach
and the fraction of cells with defined affinity before comparing affinity
on cells shared by both fits. The :doc:`pancreas and Schwann example
<tutorials/09_package_decision_reproduction>` also compares velocity models.
