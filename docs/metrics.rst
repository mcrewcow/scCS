.. _terminology:

Metrics and semantics
=====================

.. _discounted-future-fate-propagation:

Discounted Future-Fate Propagation (DFFP) follows paths on the original
RNA-velocity graph. A path ends when it reaches a selected fate anchor,
reaches a competing anchor or stops early. The effective horizon controls
how far paths tend to travel, in graph steps.

Suppose a cell has a 20% chance of reaching a selected fate, and 90% of
that probability goes to Beta cells. Its Beta affinity is 0.90, but its
probability of reaching a Beta anchor is just 0.18.

Discounted Fate Reach
---------------------

**DFR** is the probability of reaching any selected fate. If :math:`p_{if}`
is the probability that cell :math:`i` reaches fate :math:`f` first, then

.. math::

   R_i = \sum_f p_{if}.

Use ``result.discounted_fate_reach`` or ``result.future_fate_reach``.

Conditional Fate Affinity
-------------------------

**CFA** gives each fate's share of the probability that reaches the
selected fates.

.. math::

   q_{if} = \frac{p_{if}}{R_i}.

Use ``result.conditional_fate_affinity`` or ``result.future_fate_affinity``.
The distribution is defined when reach is at least ``min_reach``.

Future-Fate Specificity
-----------------------

**FFS** measures how concentrated the affinity is across :math:`K` fates.
It ranges from zero for equal affinities to one when a single fate
receives all the probability.

.. math::

   S_i = 1 - \frac{-\sum_f q_{if}\log q_{if}}{\log K}.

Use ``result.future_fate_specificity``.

Resolved Commitment
-------------------

**RC** combines reach and specificity.

.. math::

   C_i = R_i S_i.

A low score can mean that few paths reach the selected fates or that
several fates have similar affinities. Look at DFR and FFS to distinguish
these possibilities. Use ``result.resolved_commitment`` or
``result.reach_supported_specificity``.

Unresolved Future Probability
-----------------------------

**UFP** is the probability of stopping before reaching any anchor.
Without competing outcomes it equals :math:`1-R_i`. With competitors,
subtract their combined probability as well.

Use ``result.unresolved_future_probability`` or ``result.unresolved_probability``.

Signed Ordering Flux
--------------------

**SOF** is the expected change in ordering over one transition, conditional
on remaining in the selected cells. Positive values indicate forward motion
and negative values indicate backward motion. Near zero, forward and
backward movements can cancel.

Use ``result.signed_ordering_flux`` or ``result.signed_progression``.

One-step selected-path coverage
--------------------------------

Read ``result.selected_path_coverage`` on a future-fate result or
``result.projection.transition_coverage`` on its projection. A
``ConditionCommitmentResult`` exposes ``transition_coverage`` directly.
The same name remains a metric for plots and condition summaries.

A cell with effectively zero coverage receives zero flux by convention.
A path can still leave the selected cells and return, so inspect coverage
and fate reach together. See :doc:`mathematical_framework` for the
self-loop rule.

.. _undefined-conditional-quantities:

Undefined conditional quantities
----------------------------------

Below ``min_reach``, CFA, future-fate entropy and FFS are undefined (NaN).
Conditional summaries exclude those cells and report the number and
fraction with defined affinity by replicate. RC is set to zero and discounted
fate contributions retain their actual probabilities.

When comparing groups, check how many cells in each replicate have
defined affinity. A mean based on a few cells can hide a large difference
in reach. See :doc:`condition_inference` for replicate eligibility.

Display-only velocity projection
--------------------------------

The arrows, rose plots and branch profiles on the star show local motion
in the display. DFFP uses the original transition graph, including paths
that leave a branch and return. See :doc:`mathematical_framework` for
the equations and :doc:`diagnostics` for examples of low coverage.

Compatibility names
-------------------

Earlier versions used these property names. They still work in future-fate mode.

.. list-table::
   :header-rows: 1

   * - Established property
     - DFFP meaning
   * - ``directional_affinity``
     - Conditional Fate Affinity
   * - ``commitment_strength``
     - Discounted Fate Reach
   * - ``directional_entropy``
     - future-fate entropy
   * - ``directional_specificity``
     - Future-Fate Specificity
   * - ``specific_commitment``
     - Resolved Commitment
   * - ``commitment_contribution``
     - discounted selected-fate probability by fate
   * - ``progression_velocity``
     - Signed Ordering Flux
