Embryonic retina data for MultiScorer
=====================================

:doc:`Tutorial 25 <tutorials/25_clark_fetal_retina_multiscorer>` uses 62,926
cells from six embryonic retina libraries in
`Clark et al., Neuron (PMID 31128945) <https://pubmed.ncbi.nlm.nih.gov/31128945/>`_.
The GRCm39 checkpoint contains the precursor annotations used for this analysis,
spliced and unspliced RNA, integrated coordinates, the velocity fit and
the transition graph. Starting from this file reproduces the scoring and
figure workflow without downloading the original BAMs.

Download and run
----------------

Open the `scCS v1.0.1 release assets
<https://github.com/mcrewcow/scCS/releases/tag/v1.0.1>`_ and download
``Clark_retina_velocity_fitted.h5ad`` and its ``.sha256`` file into
``~/scCS-data/clark-retina/``. If the H5AD is distributed in numbered
parts, download all of them to that directory and join them before verification.
On Linux or WSL:

.. code-block:: bash

   cd "$HOME/scCS-data/clark-retina"
   file=Clark_retina_velocity_fitted.h5ad
   if [ -f "$file.part-000" ]; then
       cat "$file".part-[0-9][0-9][0-9] > "$file.tmp" && mv "$file.tmp" "$file"
   fi
   sha256sum -c "$file.sha256"

Open notebook 25 in the :doc:`tutorial environment <installation>` and select
**Run All**. To use a different directory, set ``SCCS_CLARK_DIR`` before
launching Jupyter. The notebook writes the scored object, figures and tables
there. To refit the kinetics from a locally prepared object, place
``Clark_retina_annotated_velocity_ready.h5ad`` in the same directory and
set ``RESUME_FIT = False``.

Library design
--------------

.. list-table::
   :header-rows: 1

   * - Library
     - GEO sample
     - Cells in the fitted analysis
   * - E12
     - GSM3334485
     - 1,295
   * - E14_rep1
     - GSM3334486
     - 17,780
   * - E14_rep2
     - GSM3334487
     - 11,438
   * - E16
     - GSM3334488
     - 5,277
   * - E18_rep2
     - GSM3334489
     - 13,045
   * - E18_rep3
     - GSM3334490
     - 14,091

The root is **Neurogenic RPC**. The three destinations are **RGC precursor**,
**Photoreceptor precursor** and **Amacrine/horizontal precursor**.
E14 and E18 each have two libraries. E12 and E16 each have one.

Original sequencing inputs
--------------------------

`GSE118614 <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE118614>`_
and the :download:`six-library manifest <../tutorials/resources/clark_retina/samples.tsv>`
identify the original sequencing runs. For an alternative analysis using the
published mm10 alignments and the authors' cell labels, see the
`original-annotation workflow
<https://github.com/mcrewcow/scCS/tree/v1.0.1/tutorials/resources/clark_retina>`_.
That workflow uses different endpoints. Use the release checkpoint for the
precursor-level figures shown here.
