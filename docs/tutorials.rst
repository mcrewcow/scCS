Tutorials
=========

Read the figures and tables here, or follow the :doc:`installation` and
:doc:`input guide <tutorial_inputs>` to run the examples locally.

Expand **Preparation code** or **Export code** to see the hidden lines.
On pages with multiple folded cells, the first control opens them all.
In JupyterLab, **Run All** executes folded cells as well as visible ones.
The fold only changes what you see.

The notebook metadata field ``sccs_execution`` records the environment and
input checksums used for the displayed results. Compare ``scCS_tree`` and
``benchmarks_tree`` with ``git rev-parse HEAD:scCS HEAD:benchmarks``
in a clean checkout to check the code behind the examples. Keep your
own environment record and outputs when rerunning a notebook.

First analysis
--------------

Start with a single annotated furcation. Follow the same dataset across
the row to compare conditions and relate commitment to gene expression.

.. list-table::
   :header-rows: 1
   :widths: 21 20 19 20 20

   * - Dataset
     - One group
     - Two groups
     - Three groups
     - Genes
   * - Pancreas
     - :doc:`01 · SingleScorer <tutorials/01_pancreas_single_scorer>`
     - :doc:`03 · PairScorer <tutorials/03_pancreas_pair_scorer>`
     - :doc:`05 · MultiScorer <tutorials/05_pancreas_multi_scorer>`
     - :doc:`10 · Expression <tutorials/10_pancreas_downstream_analysis>`
   * - Schwann
     - :doc:`02 · SingleScorer <tutorials/02_schwann_single_scorer>`
     - :doc:`04 · PairScorer <tutorials/04_schwann_pair_scorer>`
     - :doc:`06 · MultiScorer <tutorials/06_schwann_multi_scorer>`
     - :doc:`11 · Expression <tutorials/11_schwann_downstream_analysis>`

Both datasets use dynamical RNA velocity. The pancreas analysis uses
latent time for ordering and the Schwann analysis uses inverse CytoTRACE.

The two- and three-group examples simulate technical samples and a known
change in transitions. Set ``STUDY_PATH`` to your own fitted file and specify
your labels to skip simulation. Formal comparisons require independent
biological replicates. Cell-level gene associations are exploratory.

Further questions
-----------------

* **Which method fits my question?** Use the :doc:`method guide <method_selection>`
  and :doc:`worked comparisons <tutorials_methods>` to choose between local
  motion and discounted future outcomes.
* **What changes across real samples?** Explore the :doc:`practical cases
  <tutorials_practical>` or open the :doc:`embryonic retina study
  <tutorials/25_clark_fetal_retina_multiscorer>` to compare four ages.
* **How robust are the results?** The :doc:`validation examples
  <tutorials_validation>` test abundance, reach, reversible dynamics,
  uncertainty and agreement with CellRank.
* **How much memory do I need?** Start with the standard
  :doc:`scalability benchmark <tutorials/12_scalability_no_chunking>`
  before attempting larger workloads.
