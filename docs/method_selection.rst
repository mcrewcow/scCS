Choosing an scCS analysis
=========================

The number of conditions determines which scorer to use. The number of
independent samples determines which comparisons you can test.

.. figure:: _static/choosing-an-sccs-analysis.png
   :alt: Choosing a scorer, ordering, graph and outputs for an scCS analysis.
   :width: 100%
   :align: center

From study design to results
----------------------------

1. **Count conditions.** Use :doc:`SingleScorer <tutorials_single>` for one
   condition, :doc:`PairScorer <tutorials_pair>` for two or
   :doc:`MultiScorer <tutorials_multi>` for three or more. Four donors from
   a single condition still represent one condition.
2. **Choose a cell ordering.** Use latent time or pseudotime for development,
   a per-cell signature for pathway response, or a measured continuous
   variable. Check which end represents progression. See :doc:`concepts`.
3. **Choose the question.** Use ``instantaneous`` to examine the next
   transition. Use ``future_fate`` to estimate the chance of reaching
   a selected endpoint before stopping. In the latter case, test sensitivity
   to the horizon and the cells that define arrival.
4. **Choose the graph scope.** A pooled graph can cross group boundaries.
   Restricting transitions by condition or replicate removes those edges.
   Check how much transition probability remains and whether anchors are reachable.
5. **Identify independent units.** With one library per group, describe
   the effects. With independent replicates, check eligibility and permutation
   resolution. For paired or repeated measurements, export the unit summaries
   and model the pairing. See :doc:`condition_inference`.
6. **Choose outputs.** Inspect the native velocity field alongside the star.
   Report reach and the fraction of cells with defined affinity before
   comparing groups. For gene and pathway questions, see :doc:`downstream_analysis`.

The :doc:`developing retina study <tutorials/25_clark_fetal_retina_multiscorer>`
has six libraries across four ages. Choose MultiScorer for the four ages.
E12 and E16 each have one library, so the comparison across all ages is
descriptive. Adding cells to either library would leave the number of
independent units unchanged.

How the graph affects the score
---------------------------------

The star gives each annotated fate its own arm. Rebuilding the neighbors
on that layout would make cells with the same annotation look close by
construction. Instead, scCS follows the transitions in the original graph.
The arrows on the star show how those transitions look in the new layout.

A cell can leave the selected branches and return. Counting every exit as
permanent would miss these paths. Following the graph indefinitely can
also be misleading if distant outcomes become reachable only after many
steps. DFFP makes long paths progressively less likely to contribute.

The :doc:`five-state example <tutorials/07_method_selection>` compares
these choices. See :doc:`mathematical_framework` for the derivation.
