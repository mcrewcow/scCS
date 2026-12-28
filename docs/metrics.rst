Metrics and semantics
=====================

The recommended graph-based method is **Discounted Future-Fate Propagation
(DFFP)**. The public field names remain explicit, while concise terms are used
throughout the documentation.

Conditional Fate Affinity
-------------------------

For supervised fate probabilities :math:`p_{if}`, Conditional Fate Affinity
(CFA) is

.. math::

   q_{if} = \frac{p_{if}}{\sum_g p_{ig}}.

It describes fate identity conditional on reaching a supervised fate. It is
exposed as ``future_fate_affinity`` and ``conditional_fate_affinity``.
Only rows with reach at least ``min_reach`` have a defined distribution.

Discounted Fate Reach
---------------------

.. math::

   R_i = \sum_f p_{if}.

Discounted Fate Reach (DFR) is exposed as ``future_fate_reach`` and
``discounted_fate_reach``. It is horizon-dependent and is interpreted as
time-bounded resolution or endpoint reach, not universal physical time.

Future-Fate Specificity
-----------------------

.. math::

   S_i = 1 - \frac{-\sum_f q_{if}\log q_{if}}{\log K}.

Future-Fate Specificity (FFS) is zero for a uniform fate distribution and one
for a point mass.

Resolved Commitment
-------------------

.. math::

   C_i = R_i S_i.

Resolved Commitment (RC) combines reach and specificity. It is exposed as
``reach_supported_specificity`` and ``resolved_commitment``. Always report DFR
and FFS separately alongside RC.

Unresolved Future Probability
-----------------------------

Unresolved Future Probability (UFP) is the chance that geometric stopping occurs
before any supplied selected or competing anchor is reached. It prevents
unlimited random-walk mixing from assigning every cell to an outcome.

Signed Ordering Flux
--------------------

Signed Ordering Flux (SOF) is the expected one-step change in the supplied
ordering, conditioned on transitions retained in the selected furcation. It is
exposed as ``signed_progression`` and ``signed_ordering_flux``. Positive values
are forward, negative values are retrograde, and values near zero may indicate
stationary, mixed, turning, or loop-like motion.

Compatibility names
-------------------

The established result properties remain available. In future-fate mode:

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

A missing CFA carries no information about relative fate preference. Report
DFR, UFP and defined-affinity coverage alongside it. Gene associations use
only cells with a defined target outcome and enforce the minimum cell count
for each replicate. See :doc:`condition_inference` for sample eligibility.
