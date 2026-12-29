Limitations
===========

* scCS is supervised and does not discover topology or terminal states.
* Results depend on RNA-velocity model quality and transition-graph construction.
* Ordering choice affects anchors, display placement, and signed progression.
* Effective horizon is a graph scale, not a calibrated physical time unit.
* Endpoint anchors are annotation- and ordering-defined and may not be natural sinks.
* Explicit competing outcomes require biological justification.
* Hard dominant-fate labels are unstable for low-specificity cells.
* Future-fate mode does not provide a scientific velocity vector in star space.
* Instantaneous and future-fate modes answer different questions.
* Condition inference requires independent biological replicates.
* Gene associations are hypothesis-generating and not causal evidence.
* Very large future-fate solves remain more demanding than the instantaneous transform.

Low reach and local motion
--------------------------

When few cells reach the selected fates, a high conditional affinity in that
subset can misrepresent the whole root population. Report the fraction of
roots with :ref:`defined affinity <undefined-conditional-quantities>` in every
replicate. Signed Ordering Flux conditions on transitions retained in the
selected furcation and uses average ranks for ties.

The default ``scoring_mode="instantaneous"`` measures local motion. In a
two-fate geometry, cosine affinity captures the sign of a collinear
displacement but cannot distinguish mixture strength along that ray.
For endpoint reach and relative preference, choose
``scoring_mode="future_fate"``. See the :doc:`method guide <method_selection>`.

Cell alignment when reloading a fit
------------------------------------

Export and reload require unique cell IDs. Saved models with the full graph
axis can be reloaded against a reordered copy of the same full cell set.
If you reorder a fitted scorer's AnnData, reload or rebuild the scorer.
Older saves missing the full cell axis require rebuilding.

Discounting and relative fate preference
----------------------------------------

DFFP weights a path of length ``t`` by ``gamma**t``. Thus an equally probable
nearer fate receives more weight than a farther fate; normalizing to CFA does
not remove this distance effect. A horizon is measured in graph steps, not
physical time. Report horizon and anchor sensitivity before interpreting CFA
changes as altered biological fate preference.

Large-input allocation scope
----------------------------

The :doc:`scalability tutorial <tutorials/12_scalability_no_chunking>`
measures score calculation and a sparse graph solve on synthetic data.
Memory use on real data also depends on AnnData copies, cell identifiers,
score export and RNA-velocity preprocessing.

Build with ``cache_subset=False`` and use
``score(write_to_adata=False)`` to avoid subset/export copies. To export while
reducing metadata duplication, use ``score(cache_subset=False,
compact_metadata=True)``; full-length score arrays still require memory.
