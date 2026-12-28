Condition inference
===================

PairScorer and MultiScorer fit a shared model and compare biological
replicates. The example below uses Schwann cell annotations and assumes
that your fitted ``adata`` has two conditions in ``condition`` and
independent sample IDs in ``sample_id``. For a runnable example with
simulated groups, see :doc:`Tutorial 04 <tutorials/04_schwann_pair_scorer>`.

.. code-block:: python

   import scCS

   pair = scCS.PairScorer(
       adata,
       root="Common Progenitor",
       branches=["Gut", "Gut neuron", "ChC"],
       obs_key="cell_type_new",
       condition_obs_key="condition",
       replicate_obs_key="sample_id",
   )
   pair.build_embedding(ordering_metric="inverse_cytotrace_pseudotime")
   pair.fit(scoring_mode="future_fate")
   results = pair.score_all_conditions(population="root")
   pair.compare_conditions(results, metric="future_fate_affinity", fate="ChC")

To compare reach across the same samples, use
``pair.compare_conditions(results, metric="future_fate_reach")``.

Replicate-first inference
-------------------------

Formal tests use replicate summaries, exact or Monte Carlo label permutations,
and hierarchical bootstrap where requested. Cells are not treated as independent
biological replicates.

Transition scope
----------------

Pooled transition graphs remain the default. Condition- or replicate-blocked
graphs are sensitivity analyses because blocking can remove valid manifold
neighbors. The selected scope must be reported.

Design scope
------------

Use independent biological replicates. Preflight warns if a replicate
label occurs in multiple conditions. Each condition and label combination
counts as a separate unit. Check the actual sample identities before
testing. Paired or repeated-measure designs require a different analysis.

scCS uses the condition and sample as a pair for graph blocking. For
example, condition ``A::B`` with sample ``C`` stays separate from
condition ``A`` with sample ``B::C``. The replicate table preserves
``condition`` and ``replicate_label``. Use those columns for joins.
Treat ``replicate_id`` as a single identifier, since labels containing
delimiters may be encoded.

Choose distinct fate names that produce distinct replicate columns.
For example, ``a::b`` and ``a__b`` would both encode as ``a__b``.
Replicate-aware scorers reject ambiguous names before aggregation.

In tutorials 05 and 06, the planned contrast weights (−1, 0, +1) estimate
high minus control. The permutation test exchanges labels across **all
three groups**, including low. If the low group may differ under the null,
use the high versus control pairwise test with the appropriate multiplicity
adjustment. The contrast alone cannot establish a monotonic trend.

Undefined outcomes and coverage
-------------------------------

A replicate with no defined conditional affinity is retained in descriptive
summaries. Formal inference raises by default rather than silently excluding it.
This applies to pairwise, omnibus, post-hoc, planned-contrast, mixed-model and
hierarchical-bootstrap methods. When scientifically justified, opt in explicitly:

.. code-block:: python

   comparison = pair.compare_conditions(
       metric="conditional_fate_affinity", fate="ChC",
       undefined_replicates="drop",
   )
   comparison[["n_replicates_requested", "n_replicates_included",
               "excluded_replicates", "replicate_diagnostics"]]

The resulting comparison is conditional on eligible replicates. Exclusion can
select for samples that differentiated; report the exclusion and interpret it
alongside DFR and defined-affinity coverage, which retain zero-reach replicates.
An undefined CFA is not zero preference. Graph dead ends can reflect biology,
modeling or data quality; they alone do not demonstrate differentiation arrest.
Every tested condition must retain at least two eligible replicates.
Descriptive replicate scatter/distribution plots warn about undefined values
and show defined/requested replicate counts when values cannot be plotted.

For conditional CFA, entropy and specificity, within-replicate bootstraps sample
from defined cells. If another outcome (such as composition) becomes undefined
in a resampled draw, the bootstrap raises. ``undefined_bootstrap="report"`` returns
NaN interval bounds, ``n_bootstrap_undefined`` and ``bootstrap_status`` instead.
No undefined draw is discarded or redrawn. ``n_bootstrap`` counts all requested draws.

Hypothesis families and p-value resolution
------------------------------------------

Holm correction applies to the outcome family returned by each comparison call.
Separate calls do not provide a study-wide adjustment; predefine the family of claims.
For exactly two fates, verified complementary CFA or composition endpoints on the
same replicate observations represent one two-sided hypothesis. Both fate rows
are retained with a shared ``hypothesis_id`` and p-value. Raw fate probabilities
and outcomes with more than two fates remain separate hypotheses. Post-hoc tests
also distinguish condition pairs. The returned ``hypothesis_family_size`` and
``multiplicity_method`` describe the correction. Mixed-model sensitivity tests
retain separate endpoint corrections.

Exact pairwise tests report ``minimum_attainable_pvalue`` and warn when that
lower bound exceeds ``alpha`` (default 0.05). For equal independent groups of
three replicates, the two-sided mean-difference test has 20 allocations and a
minimum p-value of 0.10 before multiplicity correction. Ties can increase the
minimum. Monte Carlo results report the finite-resampling resolution instead;
this is not a power calculation. Paired, repeated-measure and other test designs
have different attainable p-values and are not approximated here.
