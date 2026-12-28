Scalability
===========

Tutorial 12 measures two costs separately. One experiment calculates
scores from synthetic fate probabilities. The other builds a sparse
graph and solves for three outcome probabilities.

.. toctree::
   :maxdepth: 1

   tutorials/12_scalability_no_chunking

.. _benchmark-200m:

200 million synthetic cells
---------------------------

.. list-table::
   :header-rows: 1
   :widths: 50 25 25

   * - Workload
     - Elapsed time
     - Peak RSS
   * - Generate four fate probabilities per cell and calculate scores
     - 20.88 s
     - 20.00 GB
   * - Build a degree-four graph and solve for three outcomes
     - 33 min 40.08 s
     - 65.82 GB

Both measurements used scCS 1.0.3 on an Intel Core Ultra 9 285HX under
WSL2. Each workload ran once, without chunking. Peak RSS is the largest
amount of physical memory held by the process, in decimal GB.

The graph gives each transient cell a direct path to all three anchors.
The solver converged in 11 iterations at horizon 64. A graph with longer
paths or more neighbors can take more time and memory. These timings
exclude RNA velocity fitting and file export.

Download the :download:`measurements (CSV) <../tutorials/resources/scalability/1.0.3/measurements.csv>`.
The :download:`first run <../tutorials/resources/scalability/1.0.3/run.json>`
skipped the graph because of a memory check. The
:download:`standalone graph run <../tutorials/resources/scalability/1.0.3/graph_200m.json>`
supplies the second row.

High-memory exact 200-million-cell run
--------------------------------------

The standard tutorial goes up to one million cells. To request the two
larger workloads on a high-memory machine, run the notebook from the
repository root in the :doc:`tutorial environment <installation>`.

.. code-block:: bash

   SCCS_SCALABILITY_PROFILE=exact_200m python -m IPython --quick --no-banner \
       tutorials/12_scalability_no_chunking.ipynb

Allow extra memory for temporary copies. If the graph exceeds the memory
budget, the notebook stops before writing results.
Check that both rows in ``tutorial_outputs/scalability/status_200m.csv``
show ``MEASURED`` for the current run and that the solver converged.

Running the standalone benchmark
--------------------------------

The standalone script runs just the graph solve. To check the installation
on a small graph, use the following command.

.. code-block:: bash

   python -m benchmarks.v08.run_dffp_200m_no_chunk --cells 10000 --output smoke.json

For a 200-million-cell graph, the supplied Slurm job requests 256 GB.
Submit it from the repository root with the desired environment active.

.. code-block:: bash

   sbatch benchmarks/v08/run_dffp_200m_no_chunk.slurm

Set ``SCCS_PYTHON`` to select a different interpreter, ``SCCS_CELLS`` to
change the size or ``SCCS_OUTPUT`` to name the output JSON. Check
``converged`` and ``residual`` in that file before using the runtime.
