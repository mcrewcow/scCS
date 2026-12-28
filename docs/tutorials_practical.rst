Practical cases
===============

A population can shrink during treatment because cells mature, die or leave the
sampled compartment. A mature population can grow while progenitors make little
progress toward its late state. These studies start with the observed cells and
ask which of these explanations their RNA dynamics can distinguish.

.. _data-needed-to-run-the-cases:

Running the examples
--------------------

Open a notebook in the :doc:`tutorial environment <installation>`.
Each case downloads its own fitted input once and verifies it before
scoring. See :ref:`practical-fits` for file sizes, offline use, original
datasets and optional rebuilding. Tutorial 25 uses the separate
:ref:`Clark retina checkpoint <clark-retina>`.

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
   :hidden:
   :maxdepth: 1

   tutorials/25_clark_fetal_retina_multiscorer
