Ready-to-score tutorial inputs
==============================

Start with the :doc:`pancreas <tutorials/01_pancreas_single_scorer>` or
:doc:`Schwann <tutorials/02_schwann_single_scorer>` example. Both load an
AnnData containing expression, cell annotations, a continuous ordering and
a fitted velocity graph. You specify the incoming root, candidate branches
and anchors, then compute the scores yourself.

.. code-block:: python

   from scCS import tutorials as tut

   adata = tut.pancreas()
   print(adata.obs["clusters"].value_counts())

Use the :doc:`tutorial environment <installation>` from the same source
checkout as the notebooks. If you have the optional input archives, extract
each one beside **pyproject.toml**. The loaders find the data from both the
repository root and the notebook directory. No data are installed with pip.

.. _velocity-inputs:

Velocity inputs
---------------

You can use RNA velocity estimates from **scVelo, UniTVelo, RegVelo** or
any other package. The next step depends on the quantity you have.
SingleScorer, PairScorer and MultiScorer all accept the same transition
matrix format.

.. list-table::
   :header-rows: 1
   :widths: 40 60

   * - Available result
     - How to use it in scCS
   * - Cell-by-gene velocity matrix, often ``adata.layers["velocity"]``
     - Use an upstream velocity workflow to turn gene-level estimates and
       cell neighborhoods into directed cell-to-cell transition probabilities.
   * - Standard scVelo velocity graph
     - The default graph adapter uses scVelo to obtain the transition matrix.
       A signed cosine graph still requires this conversion.
   * - Cell-by-cell transition matrix
     - Supply it to ``fit(transition_matrix=T, ...)``. No scVelo installation
       is required for this route.

Both axes of ``T`` must follow **the full** ``adata.obs_names`` **in order**,
including cells outside the chosen furcation. Entry ``T[i, j]`` describes
a transition from cell ``i`` to cell ``j``. Use a finite, nonnegative dense
array or SciPy sparse matrix. Future-fate scoring normalizes each row and
assigns a self-loop to empty rows. A shape check alone cannot detect a
permuted cell order.

**Example with an external matrix.** Here the study stores its transition
matrix under ``adata.obsp["T_velocity"]`` and a continuous ordering under
``adata.obs["study_time"]``. Replace these example keys, the
annotation labels and the ordering with your own. You can also use an
aligned matrix held separately in memory.

.. code-block:: python

   import scCS

   T = adata.obsp["T_velocity"]
   assert T.shape == (adata.n_obs, adata.n_obs)
   scorer = scCS.SingleScorer(
       adata, root="Progenitor", branches=["Fate A", "Fate B"], obs_key="cell_type"
   )
   scorer.preflight(
       ordering_metric="study_time", check_velocity=False, raise_on_error=True
   )
   scorer.build_embedding(ordering_metric="study_time")
   scorer.fit(transition_matrix=T, scoring_mode="future_fate")
   result = scorer.score()
   print(scorer.preflight(ordering_metric="study_time").to_frame())

The shorthand ``ordering_metric="pseudotime"`` looks for
``adata.obs["velocity_pseudotime"]``. Use the explicit column name for your
own ordering, as in the example.

Before fitting, ``check_velocity=False`` skips the search for a graph inside
AnnData. The fit validates the supplied matrix. The second preflight checks
the fitted graph. Use the scVelo stream plots only when compatible velocity
layers and a native embedding are available.

For a compatible scVelo graph stored under a custom velocity key, use
``T = scCS.get_scvelo_transition_matrix(adata, vkey="my_velocity")``
and pass that matrix to the same fit call. Record both the velocity
estimator and the method used to construct transitions.

Prepared example files
----------------------

.. list-table::
   :header-rows: 1
   :widths: 20 41 39

   * - Tutorials
     - Input location
     - Contents
   * - 01, 03, 05, 09, 10
     - ``data/scCS_ready/pancreas_dynamical.h5ad``
     - 3,696 cells with scVelo latent time
   * - 02, 04, 06, 09, 11
     - ``data/scCS_ready/schwann_dynamical.h5ad``
     - 8,821 cells with inverse CytoTRACE
   * - 09 and optional check in 02
     - ``data/scCS_ready/schwann_deterministic.h5ad``
     - The same Schwann cells and neighbors with an alternative velocity fit
   * - 18, 19, 21, 22
     - ``data/practical/`` with one H5AD per case
     - Fitted AML, LARRY, chromaffin and B-cell graphs with source QC
   * - 23, 24
     - ``data/practical/neuroblastoma/``
     - Balanced expression data, eligible profiles and a tumor inventory
   * - 25
     - :ref:`Clark retina H5AD <clark-retina>` under ``~/scCS-data/clark-retina/``
     - The notebook downloads and verifies the fitted object on first use

The validation and method examples in 07, 08, 12–17 and 20 generate their own
test data. The :doc:`CellRank comparison <tutorials/20_cellrank_matched_comparison>`
requires the optional benchmark dependencies described in :doc:`installation`.

How the first load works
------------------------

For pancreas and Schwann, the loader looks for a ready H5AD and its matching
``.sha256`` file. It checks file integrity, dataset and model identity and
the required fields. If a file is damaged, re-extract the pair. A ready graph
can be analyzed without the original fitting environment. Each call reads a
fresh copy, so a previous simulation or exported result cannot leak into a
new analysis.

Without a prepared file, the loader reuses a matching full fit under
``data/scCS_cache/`` in the current working directory. If neither input is
available, it checks the scCS v1.0.2 GitHub release for the requested H5AD.
A downloaded fit must match the SHA-256 digest in the package before the
loader saves it under ``data/scCS_ready/``. If the asset is absent (HTTP 404),
the loader downloads the original data, verifies the source checksum and
fits velocity locally. The first fit can take tens of minutes. A checksum
failure stops the load.

Use ``tut.pancreas(fetch_ready=False)`` or ``tut.schwann(fetch_ready=False)``
to skip the GitHub release check. The source recipe may still need the
network. For offline use, supply a verified file pair in advance.

The compact object keeps the expression matrix, velocity and spliced
moments, the native graph and embeddings. The full cache also retains
the layers needed to inspect the kinetic fit. Inspect its provenance in
``adata.uns["sccs_tutorial_cache"]``.

To build portable inputs locally, run this command from the checkout.
The number of workers defaults to one. Set ``SCCS_N_JOBS`` to change this
default for notebook fits. The environment variable
``SCCS_RECOMPUTE_VELOCITY=1`` forces a fresh pancreas or Schwann fit each
time the notebook loads its data. Unset it to resume reusing fits.

.. code-block:: bash

   python -m scCS.tutorials.prepare --jobs 4

The command fills missing files and keeps valid inputs. Use ``--refit``
to replace all three from the original sources. In a notebook,
``tut.pancreas(refit=True, n_jobs=4)`` refreshes the full local cache for
that model only. A later ordinary call still prefers a prepared object.
``tut.schwann(model="deterministic")`` selects the alternative Schwann fit.

What preparation does
---------------------

* **Pancreas.** The scVelo endocrine dataset is filtered at 20 shared counts.
  The recipe uses 30 PCs and 30 neighbors with seed 20260714. It computes
  moments, velocity, the velocity graph, terminal states, latent time and
  velocity pseudotime.
* **Schwann.** The RegVelo input retains its original neighbors. Leiden at
  resolution 1 with seed 0 maps clusters 15 and 5 to Common Progenitor, 16
  to Gut, 12 to Gut neuron and 8 and 6 to ChC. Other cells remain available
  to the transition graph. The ordering is one minus min–max scaled CytoTRACE.
* **Velocity.** Both primary models use dynamical recovery with 20 maximum
  iterations. The deterministic sensitivity check uses the same Schwann
  neighbors with no fitted offset. See ``scCS/tutorials/inputs.py`` for the recipe.

Simulated and observed comparisons
----------------------------------

Tutorials 03–06 simulate a known change so that you can see how the scores
respond. No simulated sample IDs or outcomes are stored in the input files.
The call to ``tut.simulate_conditions`` assigns technical samples within
annotation and ordering strata. It uses a baseline SingleScorer fit to
weight destinations by absolute target contribution in pancreas and conditional
target affinity in Schwann. Target terminals receive weight one and cells
outside the fork receive weight zero. For each root edge, the multiplier is
``exp((condition_shift + sample_offset) * destination_weight)``.
Each affected row is then normalized.
The exact calculation is in ``scCS/tutorials/demo.py``.

The returned graph is stored under ``adata.obsp["sccs_demo_transition"]``.
The original velocity graph remains available. The audit under
``adata.uns["sccs_demo"]`` identifies synthetic labels and records the seed,
target, shifts and row-sum error. Synthetic replicates cannot establish
biological significance.

For an observed comparison, set ``STUDY_PATH`` to your own fitted H5AD, restart
the kernel and run from the top. Set the annotation, ordering, root, fates,
condition order and independent sample columns to match your study. Check
the contrast weights in the multi-condition examples. This path bypasses
simulation entirely. For worked examples with observed groups, see
:doc:`tutorials_practical`.
