scCS documentation
==================

.. meta::
   :description: scCS quantifies cell-fate commitment on RNA-velocity graphs. Learn to score annotated trajectories and compare conditions with SingleScorer, PairScorer and MultiScorer.

**scCS** quantifies supervised cell-fate commitment at a manually annotated
furcation. It combines an RNA-velocity transition graph, a continuous ordering,
and user-supplied root and fate annotations while keeping scientific dynamics
separate from the standardized root-plus-star display.

New users should begin with :doc:`introduction`, then follow :doc:`quickstart`
and one of the complete pancreas or Schwann tutorials.

.. toctree::
   :maxdepth: 2
   :caption: Getting started

   introduction
   installation
   quickstart
   concepts
   terminology

.. toctree::
   :maxdepth: 2
   :caption: Mathematical and methodological foundations

   mathematical_framework
   metrics
   method_selection
   validation

.. toctree::
   :maxdepth: 2
   :caption: Analysis practice

   diagnostics
   condition_inference
   downstream_analysis
   scalability
   limitations

.. toctree::
   :maxdepth: 2
   :caption: Tutorials

   Overview <tutorials>
   tutorials_single
   tutorials_pair
   tutorials_multi
   tutorials_practical
   tutorials_methods
   tutorials_downstream
   tutorials_scalability
   tutorials_validation

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api
   api_advanced
   changelog
   references
