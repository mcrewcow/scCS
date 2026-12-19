Choosing an scCS analysis
=========================

Start with a root, two or more candidate fates and a directed transition
graph. Follow Figure 5 from top to bottom. You can select the image to zoom in.

.. figure:: _static/choosing-an-sccs-analysis.png
   :alt: Figure 5. Six decisions for an scCS analysis, described in the steps below.
   :width: 100%
   :align: center

   Figure 5 from the scCS manuscript. The study design determines which
   comparisons you can make and how to interpret them.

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

**Example.** The :doc:`developing retina study <tutorials/25_clark_fetal_retina_multiscorer>`
has six libraries across four ages. Choose MultiScorer for the four ages.
E12 and E16 each have one library, so the comparison across all ages is
descriptive. Adding cells to either library would leave the number of
independent units unchanged.

Why not transform UMAP arrows directly?
---------------------------------------

UMAP is nonlinear and does not provide a unique invertible Jacobian for
transporting gene-space velocity vectors into a supervised star. scVelo instead
uses transition-weighted displacements in the target embedding. That projection
is useful display quality control but is not a scientific definition of fate
commitment.

Alternatives evaluated
----------------------

**Fixed-vertex instantaneous pushforward.** Exact for the simplified simplex,
but collapses curvature and long-term reachability. Retained as
``scoring_mode="instantaneous"``.

**Continuous straight branches.** Improves cell display but still reduces each
fate to one ray and cannot retain loops or turns.

**Regraphing on scCS coordinates.** Circular: annotations define the geometry,
which defines neighbors, which then appear to validate the annotations. Root
fate magnitude collapses and terminal entropy becomes artificially axial.

**Local trajectory frames.** Theoretically flexible, but requires trajectory
smoothing, local tangent estimation, regularization, and choices for overlapping
or looping paths.

**First-exit absorption.** Measures selected-path containment but incorrectly
makes temporary excursions irreversible.

**Unlimited absorption.** Allows return, but in connected finite graphs it can
assign nearly every state to a selected anchor after biologically irrelevant
long-time mixing.

Selected formulation
--------------------

DFFP solves

.. math::

   H_i=\gamma\sum_jP^*_{ij}H_j,
   \qquad \gamma=\frac{h}{h+1},

with fixed anchor boundary values. It preserves the original graph, allows
leave-and-return paths, keeps unresolved probability explicit, and stabilizes
before unlimited mixing. See :doc:`mathematical_framework` for the complete
derivation. The :doc:`five-state example <tutorials/07_method_selection>`
shows how a path that leaves the selected furcation and returns changes
the predicted probability of reaching an endpoint.

Reporting requirements
----------------------

Report the velocity model, graph construction, root and fates, ordering,
effective horizon, anchor quantile, minimum anchor count, progression scaling,
explicit competitors, horizon sensitivity, anchor sensitivity, and anchor
diagnostics. Do not describe DFFP as a transformed UMAP velocity vector.
