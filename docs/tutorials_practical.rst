Practical cases
===============

A population can shrink during treatment because cells mature, die or leave the
sampled compartment. A mature population can grow while progenitors make little
progress toward its late state. These studies start with the observed cells and
ask which of these explanations their RNA dynamics can distinguish.

Data needed to run the cases
----------------------------

Open the notebooks from a source checkout with the :doc:`tutorial environment
<installation>`. Use :doc:`tutorial_inputs` for the prepared files and
directory layout. The public sources below support rebuilding inputs when
you do not have the prepared files.

.. list-table::
   :header-rows: 1
   :widths: 22 50 28

   * - Tutorial
     - Public input
     - How to start
   * - 18 · AML
     - `Zenodo merged loom <https://doi.org/10.5281/zenodo.6587903>`_ and
       `GSE116481 cell metadata <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE116481>`_
     - Run 18 directly.
   * - 19 · LARRY
     - `Figshare count object <https://ndownloader.figshare.com/files/37028569>`_
       with spliced and unspliced layers
     - Run 19 with a prepared fit or allow a 1.53 GB download to rebuild it.
   * - 21 · Chromaffin
     - Nine looms and the authors' annotated ChC object from
       `GSE204700 <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE204700>`_
     - Run 21 directly.
   * - 22 · B-cell differentiation
     - Eight recipient-library looms from
       `GSE230862 <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE230862>`_
     - Run 22 to compare strict and early secretory endpoints.
   * - 23–24 · Neuroblastoma
     - Tumor expression matrices from
       `GSE288099 <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE288099>`_
     - Run 23 to build the expression input or start at 24 with the prepared files.
   * - 25 · Embryonic mouse retina
     - Fitted GRCm39 AnnData from six Clark libraries in
       `GSE118614 <https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE118614>`_
     - Open the :ref:`Clark retina example <clark-retina>` for the fitted H5AD.

Blood progenitors during treatment and differentiation
------------------------------------------------------

**AML.** In one treated patient, only 24 of 800 sampled cells from the mixed
blast and immature erythroid compartment supported a late monocytic or
erythroid assignment. All 24 favored monocytes. How much does that explain
about the loss of blasts during treatment?

**LARRY.** In differentiating cultures, early progenitors were much more likely
to encounter a neutrophilic state first, yet their relative access to late
monocytic and neutrophilic cells was close to balanced. How does the first
recognizable lineage state relate to mature descendants?

.. toctree::
   :maxdepth: 1

   tutorials/18_aml_pair_scorer
   tutorials/19_larry_pair_scorer

Adrenal maturation and the response to persistent antigen
----------------------------------------------------------

**Chromaffin cells.** Late pro-chromaffin cells retained access to the oxygen-sensing
state on a common developmental reference. Which mature populations were
actually available in each embryonic window?

**B cells.** Plasma-like RNA profiles were more abundant in antigen-exposed
recipients, yet activated cells had less access to stringent late secretory
endpoints. The difference reversed when earlier secretory states counted as
destinations. Where along maturation does the condition difference arise?

.. toctree::
   :maxdepth: 1

   tutorials/21_akkuratova_faure_pair_scorer
   tutorials/22_gse230862_pair_scorer

Neuroblastoma differentiation
-----------------------------

Compare eight xenografts across four treatment groups. The default analysis
uses an expression graph. An optional matched velocity analysis requires
additional splicing data. See :doc:`neuroblastoma_data` for the distinction.

.. toctree::
   :maxdepth: 1

   tutorials/23_neuroblastoma_inputs
   tutorials/24_neuroblastoma_multi_scorer
   neuroblastoma_data

.. _clark-retina:

Changing developmental competence in the embryonic retina
-----------------------------------------------------------

At E14, neurogenic progenitors show their strongest conditional affinity for
RGC precursors (0.547). By E18, RGC and photoreceptor affinities are similar
(0.362 and 0.379). Follow all three precursor populations on the velocity graph,
inspect the individual libraries, and see how the age differences change when
cells can only connect within their own library.

:doc:`Tutorial 25 <tutorials/25_clark_fetal_retina_multiscorer>` downloads the
`fitted H5AD from GitHub (1.27 GB)
<https://github.com/mcrewcow/scCS/releases/download/v1.0.1/Clark_retina_velocity_fitted.h5ad>`_
on first use and verifies its SHA-256 checksum on every run. For offline use,
save the file in ``~/scCS-data/clark-retina/`` or set ``SCCS_CLARK_DIR`` to its
directory. The object includes the velocity graph for all 62,926 cells from
`Clark et al. <https://pubmed.ncbi.nlm.nih.gov/31128945/>`_
(:download:`six-library manifest <../tutorials/resources/clark_retina/samples.tsv>`).

.. toctree::
   :maxdepth: 1

   tutorials/25_clark_fetal_retina_multiscorer
