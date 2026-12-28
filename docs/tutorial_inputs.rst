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
     - ``data/practical/v1.0.2/<case>.h5ad``
     - Verified AML, LARRY, chromaffin and B-cell fits, downloaded individually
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
``data/scCS_cache/``. Within a checkout, the root and notebook folders
share this directory and the source downloads. The loader also checks for
older working-directory cache files if the shared file is absent. If both
inputs are missing, it checks the scCS v1.0.2 GitHub release for the H5AD.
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
``tut.pancreas(refit=True, n_jobs=4)`` replaces both the full fit and the
compact H5AD and checksum for that model. The next ordinary load therefore
uses the refreshed graph. Preserve a copy of a reference pair before
refitting or supply a separate ``ready_dir``. The same rule applies to
``SCCS_RECOMPUTE_VELOCITY=1``. Use ``tut.schwann(model="deterministic")``
to select the alternative Schwann fit.

.. _practical-fits:

Reference fits for practical comparisons
----------------------------------------

Tutorials 18, 19, 21 and 22 download only the unscored H5AD for the case
you open. Use the matching source checkout for these notebooks. The data
are hosted under v1.0.2, whose original source tag predates the loader.
The fit version records the original kinetic fit. The scoring version
records the package used to analyze that graph. To load AML, run the
following in the checkout.

.. code-block:: python

   from scCS.tutorials import practical_inputs

   adata = practical_inputs.load_reference("aml")

The loader verifies the SHA-256 digest embedded in scCS before opening
each file, including on later runs. It keeps the downloaded H5AD under
``data/practical/v1.0.2/`` and leaves your own fits alone. You can also put
the matching release file there yourself. If this file is missing, the
loader can reuse a byte-identical copy under ``data/practical/``.
Pass ``download=False`` to require a local copy. If a cached release file
fails verification, move it aside and rerun the cell. A failed download
stops the tutorial without launching a kinetic fit.

.. list-table::
   :header-rows: 1
   :widths: 19 19 24 38

   * - Tutorial
     - Case
     - Cells × genes
     - Reference download
   * - 18 · AML
     - ``aml``
     - 1,186 × 1,834
     - `aml.h5ad (59 MB) <https://github.com/mcrewcow/scCS/releases/download/v1.0.2/aml.h5ad>`_
   * - 19 · LARRY
     - ``larry``
     - 2,083 × 1,704
     - `larry.h5ad (87 MB) <https://github.com/mcrewcow/scCS/releases/download/v1.0.2/larry.h5ad>`_
   * - 21 · Chromaffin
     - ``chromaffin``
     - 862 × 1,500
     - `chromaffin.h5ad (27 MB) <https://github.com/mcrewcow/scCS/releases/download/v1.0.2/chromaffin.h5ad>`_
   * - 22 · B cells
     - ``bcell``
     - 4,159 × 1,498
     - `bcell.h5ad (106 MB) <https://github.com/mcrewcow/scCS/releases/download/v1.0.2/bcell.h5ad>`_

See the :download:`data sources, modifications and license notices
<../tutorials/resources/practical/scCS-practical-sources.txt>`. The files
contain the fitted velocity model and QC tables. The notebooks still
select supervised endpoints, compute scores and evaluate sensitivity.

Optional rebuild from public counts
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The reference fits used Python 3.12 on Linux with the tutorial constraints
and seed 19. Allow several GB of disk space to rebuild from the upstream
files. See ``scCS/tutorials/practical_inputs.py`` for the complete recipe.

* **AML.** Join the published loom to annotations by sample and barcode.
  Screen genes by count variability, retaining the specified markers.
  The source composition table precedes the baseline and day 2 selection.
* **LARRY.** Verify the MD5 of the 1.53 GB Figshare input and read the
  measured spliced and unspliced counts. The selected cells are capped at
  600 per state and day. A different cap needs a new loom filename and fit.
  The CoSpar chronological graph is outside this analysis.
* **Both blood examples.** Write a loom from the selected measurements,
  then verify both count layers and the order of cell and gene IDs on
  readback. The loom is a local intermediate.
* **Chromaffin and B cells.** Use the original velocyto looms. Select up
  to 1,500 genes by spliced overdispersion after filtering the specified
  mitochondrial, ribosomal-protein and immunoglobulin families. Fit
  kinetics for up to 250 candidate genes.

The recipe uses 30 principal components, 30 neighbors and a maximum of
20 iterations for dynamical recovery. Inspect convergence and velocity
confidence before interpreting a new graph.

For a repeat fit using the same scientific stack, set the following before
launching JupyterLab. These settings limit parallel numerical work.

.. code-block:: bash

   export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
   export NUMBA_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
   jupyter lab tutorials/

For a fresh fit, replace the notebook's ``load_reference`` call with the
following command, using the corresponding case name. The rebuild is
optional and does not change the versioned reference directory.

.. code-block:: python

   adata = practical_inputs.load_velocity("aml", refit=True)

A refit normally replaces ``data/practical/<case>.h5ad``. Back up any custom
copy first. A file listed in the checkout or adjacent ``SHA256SUMS``
manifest is preserved and the refit goes under ``data/practical/refits/``.
Use ``load_velocity("aml")`` for subsequent reuse of a local fit.
Use ``load_reference("aml")`` to return to the published graph. Enable
INFO logging for the input path, digest and fitting environment.

Checking the exported scores
~~~~~~~~~~~~~~~~~~~~~~~~~~~~

After running all four notebooks, check the exported results against the
original 1.0.2 fit reference from the checkout root.

.. code-block:: bash

   python -m benchmarks.validation.check_practical

The offline check reads the scored H5ADs. It compares ordered cell IDs,
root eligibility, anchor identities, settings and fit versions against
``benchmarks/validation/practical_reference.json``. It checks probability
mass and condition means for DFR and defined CFA with absolute tolerance
10⁻⁹. It reports a changed transition graph separately. A version mismatch
can flag a different build even if the means agree.

An independent LARRY fit on another host retained 610 velocity genes
instead of the 609 in this reference. Mean DFR on days 2 and 4 was 0.126
and 0.140 in that run and 0.109 and 0.123 in this one. Record the fitted
graph and keep the exact input H5AD for comparisons across machines.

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
target, shifts and row-sum error. Reuse the original row order for a seeded
rerun. Each simulated example exports ``simulated_assignments.csv`` with
the cell ID, condition and technical sample. To compare runs, align by ID
and check these labels before comparing scores. Synthetic replicates cannot
establish biological significance.

For an observed comparison, set ``STUDY_PATH`` to your own fitted H5AD, restart
the kernel and run from the top. Set the annotation, ordering, root, fates,
condition order and independent sample columns to match your study. Check
the contrast weights in the multi-condition examples. This path bypasses
simulation entirely. For worked examples with observed groups, see
:doc:`tutorials_practical`.
