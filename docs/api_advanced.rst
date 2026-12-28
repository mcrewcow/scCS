Complete API reference
======================

This page covers the public objects exported by ``scCS`` in |release|.
For a worked analysis, see the :doc:`quickstart`. For dataset loaders,
checksums and the tutorial environment, see :doc:`tutorial_inputs`.

.. contents:: On this page
   :local:
   :depth: 1

Core scorers
------------

Start with :doc:`api` to choose a scorer. PairScorer and MultiScorer
inherit :class:`scCS.ConditionScorer`. Its entry covers the shared fitting,
replicate summaries and plots.

.. autoclass:: scCS.SingleScorer
   :members:
   :undoc-members:

.. autoclass:: scCS.PairScorer
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: scCS.MultiScorer
   :members:
   :undoc-members:
   :show-inheritance:

.. autoclass:: scCS.ConditionScorer
   :members:
   :undoc-members:

Fate probabilities and ordering flux
------------------------------------

Use :class:`scCS.FutureFateScoreResult` for per-cell scores and their aliases.
See :doc:`metrics` for denominators and :doc:`mathematical_framework` for the
absorbing-chain equations. The low-level solver returns all outcomes, including
competitors.

.. autoclass:: scCS.FutureFateScoreResult
   :members:
   :undoc-members:

.. autofunction:: scCS.score_future_fate

.. autofunction:: scCS.solve_discounted_outcomes

.. autoclass:: scCS.DiscountedOutcomeSolution
   :members:
   :undoc-members:

.. autofunction:: scCS.canonicalize_transition_matrix

.. autoclass:: scCS.TransitionNormalization
   :members:
   :undoc-members:

.. autofunction:: scCS.choose_endpoint_anchors

.. autofunction:: scCS.build_outcome_anchors

.. autofunction:: scCS.expected_ordering_change

Furcation geometry and ordering
-------------------------------

Define the root and branches first. The ordering scaler and embedding
describe the selected cells in a common coordinate system.

.. autoclass:: scCS.Furcation
   :members:
   :undoc-members:

.. autoclass:: scCS.FurcationValidation
   :members:
   :undoc-members:

.. autoclass:: scCS.FurcationOrderingScaler
   :members:
   :undoc-members:

.. autoclass:: scCS.FurcationOrderingResult
   :members:
   :undoc-members:

.. autoclass:: scCS.OrderingDiagnostics
   :members:
   :undoc-members:

.. autoclass:: scCS.SimplexStarGeometry
   :members:
   :undoc-members:

.. autofunction:: scCS.regular_simplex_directions

.. autofunction:: scCS.build_scoring_embedding

.. autoclass:: scCS.ScoringEmbeddingResult
   :members:
   :undoc-members:

Velocity and projection
-----------------------

The scVelo adapter produces a transition graph. With a supplied matrix,
align both axes to the full observation order. See :ref:`velocity-inputs`.

.. autofunction:: scCS.get_scvelo_transition_matrix

.. autofunction:: scCS.project_transition_velocity

.. autoclass:: scCS.ProjectionResult
   :members:
   :undoc-members:

.. autoclass:: scCS.RootProjectionGeometryDiagnostics
   :members:
   :undoc-members:

.. autoclass:: scCS.RootProgressionDirectionDiagnostics
   :members:
   :undoc-members:

Instantaneous scoring and affinity
----------------------------------

These functions describe local movement in the supervised geometry.
For discounted reach, use :func:`scCS.score_future_fate`.

.. autofunction:: scCS.score_furcation

.. autoclass:: scCS.FurcationScoreResult
   :members:
   :undoc-members:

.. autoclass:: scCS.MagnitudeScaler
   :members:
   :undoc-members:

.. autofunction:: scCS.calibrated_softmax_beta

.. autofunction:: scCS.cosine_softmax_affinity

.. autoclass:: scCS.CommitmentAffinityResult
   :members:
   :undoc-members:

.. autofunction:: scCS.normalized_entropy

.. autofunction:: scCS.aligned_directional_entropy

.. autofunction:: scCS.support_adjusted_directional_specificity

.. autofunction:: scCS.combine_direction_and_strength

Populations, conditions and inference
-------------------------------------

See :doc:`condition_inference` for sample eligibility, test families
and the interpretation of missing outcomes.

.. autofunction:: scCS.summarize_commitment

.. autoclass:: scCS.PopulationCommitmentSummary
   :members:
   :undoc-members:

.. autoclass:: scCS.ConditionCommitmentResult
   :members:
   :undoc-members:

.. autoclass:: scCS.BootstrapInterval
   :members:
   :undoc-members:

.. autoclass:: scCS.PermutationTestResult
   :members:
   :undoc-members:

Preflight checks
----------------

Inspect the report before fitting and again after fitting to include
graph diagnostics. See :doc:`diagnostics` for interpretation.

.. autoclass:: scCS.PreflightReport
   :members:
   :undoc-members:

.. autoclass:: scCS.PreflightDiagnostic
   :members:
   :undoc-members:

Gene association and markers
----------------------------

Choose the unit of analysis before testing. See :doc:`downstream_analysis`
for replicate-aware analyses and the distinction between associations
and annotation markers.

.. autofunction:: scCS.get_commitment_associated_genes

.. autoclass:: scCS.CommitmentGeneAssociationResult
   :members:
   :undoc-members:

.. autofunction:: scCS.get_fate_markers

.. autofunction:: scCS.get_deg_drivers

Enrichment and export
---------------------

Supply a gene-set collection or load a local GMT file. Keep the target,
background and direction with each exported table.

.. autofunction:: scCS.load_gmt

.. autofunction:: scCS.run_commitment_enrichment

.. autofunction:: scCS.run_enrichment_per_fate

.. autoclass:: scCS.CommitmentEnrichmentResult
   :members:
   :undoc-members:

.. autofunction:: scCS.plot_enrichment_dotplot

.. autofunction:: scCS.export_enrichment_tables
