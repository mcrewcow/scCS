scCS documentation
==================

.. meta::
   :description: scCS quantifies cell-fate commitment on RNA-velocity graphs. Learn to score annotated trajectories and compare conditions with SingleScorer, PairScorer and MultiScorer.

**scCS** measures cell-fate commitment on an RNA-velocity graph. Start
with a progenitor population and two or more possible fates. The scores
describe which fates each cell can reach and how it moves along an
ordering such as latent time.

Try the :doc:`pancreas example <quickstart>` or
:doc:`choose a scorer for your study <method_selection>`.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   introduction
   method_selection
   installation
   quickstart
   concepts

.. toctree::
   :maxdepth: 2
   :caption: Methods

   mathematical_framework
   metrics
   validation

.. toctree::
   :maxdepth: 2
   :caption: Analysis practice

   diagnostics
   condition_inference
   downstream_analysis
   limitations

.. toctree::
   :maxdepth: 2
   :caption: Tutorials
   :includehidden:

   Overview <tutorials>
   tutorial_inputs
   tutorials_single
   tutorials_pair
   tutorials_multi
   tutorials_practical
   tutorials_methods
   tutorials_downstream
   Scalability <tutorials/12_scalability_no_chunking>
   tutorials_validation

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api
   api_advanced
   changelog
   references
