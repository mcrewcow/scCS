.. _ready-to-score-tutorial-inputs:

Tutorial inputs
===============

The example datasets come with RNA velocity already fitted. The notebooks
download the data once and compute the scCS scores each time you run them.
Use the :doc:`tutorial environment <installation>` in your copy of the
repository.

.. _prepared-example-files:
.. _how-the-first-load-works:

Pancreas and Schwann cells
--------------------------

Load the :doc:`pancreas dataset <tutorials/01_pancreas_single_scorer>`
and inspect its cell labels.

.. code-block:: python

   from scCS import tutorials as tut

   adata = tut.pancreas()
   print(adata.obs["clusters"].value_counts())

Use ``tut.schwann()`` for the :doc:`Schwann cell example
<tutorials/02_schwann_single_scorer>`. Tutorial 09 also uses
``tut.schwann(model="deterministic")`` to compare velocity models.

.. list-table::
   :header-rows: 1
   :widths: 23 28 49

   * - Tutorials
     - Dataset
     - File in ``data/scCS_ready/``
   * - 01, 03, 05, 09, 10
     - Pancreas (3,696 cells)
     - ``pancreas_dynamical.h5ad``
   * - 02, 04, 06, 09, 11
     - Schwann (8,821 cells)
     - ``schwann_dynamical.h5ad``
   * - 09, optional in 02
     - Same Schwann cells
     - ``schwann_deterministic.h5ad``

For offline use, copy each H5AD and its matching ``.sha256`` file from
`the GitHub release <https://github.com/mcrewcow/scCS/releases/tag/v1.0.2>`_
into ``data/scCS_ready/``. If the pair is absent, scCS checks
``data/scCS_cache/`` before downloading. A missing release file (HTTP 404)
triggers a local fit from the original data. A checksum failure stops the load.

.. _what-preparation-does:

The `preparation code <https://github.com/mcrewcow/scCS/blob/main/scCS/tutorials/inputs.py>`_
uses scVelo latent time for pancreas and inverse CytoTRACE for Schwann cells.
Forcing a refit replaces the cached model, H5AD and checksum.

.. _reference-fits-for-practical-comparisons:
.. _practical-fits:

Practical cases
---------------

Each notebook downloads a precomputed velocity fit with ``load_reference``.
For offline use, put the file in ``data/practical/v1.0.2/``.

.. list-table::
   :header-rows: 1
   :widths: 33 26 41

   * - Tutorial
     - Cells × genes
     - Download
   * - 18 · AML
     - 1,186 × 1,834
     - `aml.h5ad (59 MB) <https://github.com/mcrewcow/scCS/releases/download/v1.0.2/aml.h5ad>`_
   * - 19 · LARRY
     - 2,083 × 1,704
     - `larry.h5ad (87 MB) <https://github.com/mcrewcow/scCS/releases/download/v1.0.2/larry.h5ad>`_
   * - 21 · Chromaffin
     - 862 × 1,500
     - `chromaffin.h5ad (27 MB) <https://github.com/mcrewcow/scCS/releases/download/v1.0.2/chromaffin.h5ad>`_
   * - 22 · B cells
     - 4,159 × 1,498
     - `bcell.h5ad (106 MB) <https://github.com/mcrewcow/scCS/releases/download/v1.0.2/bcell.h5ad>`_

.. _optional-rebuild-from-public-counts:

See the :download:`data sources and licenses
<../tutorials/resources/practical/scCS-practical-sources.txt>` and the
`code used to fit velocity <https://github.com/mcrewcow/scCS/blob/main/scCS/tutorials/practical_inputs.py>`_.

.. _checking-the-exported-scores:

After running all four notebooks, use this command from the repository
root to compare scores, cell IDs and anchors with the reference results.

.. code-block:: bash

   python -m benchmarks.validation.check_practical

Tutorial 25 downloads the :ref:`Clark retina dataset <clark-retina>`.
For offline use, place the `fitted H5AD (1.27 GB)
<https://github.com/mcrewcow/scCS/releases/download/v1.0.1/Clark_retina_velocity_fitted.h5ad>`_
in ``~/scCS-data/clark-retina/`` or set ``SCCS_CLARK_DIR`` to its directory.

Simulated and observed comparisons
----------------------------------

Tutorials 03–06 use real cells with simulated conditions and technical
samples. The `simulation <https://github.com/mcrewcow/scCS/blob/main/scCS/tutorials/demo.py>`_
changes the weights of existing transitions from root cells. These examples
show how the scores respond to a known change. They cannot establish a
biological difference between conditions.

For your own data, set ``STUDY_PATH`` to a fitted H5AD and update the
cell labels, ordering, conditions and biological sample IDs. Restart the
kernel and run the notebook from the top to skip the simulation.

Tutorials 07, 08, 12–17 and 20 generate their own test data.
The :doc:`CellRank comparison <tutorials/20_cellrank_matched_comparison>`
requires the benchmark dependencies in :doc:`installation`.

.. _velocity-inputs:

Velocity inputs
---------------

SingleScorer, PairScorer and MultiScorer accept the same inputs.

* **scVelo graph.** The default adapter converts the graph to transition
  probabilities. For a custom key, use
  ``scCS.get_scvelo_transition_matrix(adata, vkey="my_velocity")``.
* **Cell-by-gene velocities.** If you have velocity estimates from scVelo,
  UniTVelo, RegVelo or another package, use its workflow to turn these
  estimates and cell neighborhoods into a directed transition matrix.
* **Cell-by-cell transition matrix.** Pass the matrix directly to
  ``fit``. This route works without scVelo.

In a transition matrix ``T``, entry ``T[i, j]`` gives the weight of movement
from cell ``i`` to cell ``j``. Both axes must follow ``adata.obs_names`` in
the same order, including cells outside the selected branches. Checking
the shape alone will miss a change in cell order. Use finite, nonnegative
values in a dense array or SciPy sparse matrix. Future-fate scoring
normalizes each row and assigns a self-loop to empty rows.

Here the matrix is in ``adata.obsp["T_velocity"]`` and the ordering is
in ``adata.obs["study_time"]``. Replace the keys and cell labels with
those in your AnnData.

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

The first preflight skips the search for a velocity graph in AnnData.
The fit validates ``T`` and the second preflight checks the fitted graph.
