Scalability
===========

The scalability tutorial uses **single-process, in-memory, no-chunking**
benchmarks. Each measured cell count is allocated and scored as one complete
problem. This preserves the meaning of the benchmark and avoids presenting
streamed partial calculations as an exact full-scale run.

Two distinct workloads
----------------------

Cellwise DFFP metric transform
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Once selected-fate probabilities are available, CFA, DFR, FFS, RC, and UFP are
cellwise operations with memory proportional to ``n_cells × n_fates``. The
notebook includes an exact ladder whose target list extends to 200 million
cells. A target is measured only when the current machine can allocate the
complete arrays under the configured safety fraction.

Full DFFP graph solve
~~~~~~~~~~~~~~~~~~~~~

The iterative DFFP solver stores the sparse transition graph plus at least one
state-by-outcome probability matrix. Memory scales approximately with

``number of retained edges + n_cells × n_outcomes``.

The notebook benchmarks the complete sparse solve without partitioning.
In the standard and extended profiles the status ``SKIPPED_INSUFFICIENT_MEMORY``
means that the full graph and solver state exceed the memory budget. The
optional exact profile raises an error if the 200-million-cell solve cannot
run.

Interpretation
--------------

Measured runs, analytic memory estimates, and extrapolated times are reported in
separate columns. A 200-million-cell claim is valid only when the row is marked
``MEASURED`` on the stated hardware, solver, graph degree, fate count, dtype, and
tolerance.

RNA-velocity preprocessing
---------------------------

Neighbor construction, kinetic fitting, and velocity-graph estimation are
outside the scCS scoring benchmark. They must be reported separately and should
not be included in an scCS-only throughput claim.

Plotting
--------

Plotting may subsample cells because it is a rendering operation. Scientific
scoring, probability propagation, population summaries, and inference are not
subsampled in the no-chunk benchmark.


High-memory exact 200-million-cell run
--------------------------------------

The standard profile requests sizes through one million cells, subject to the
current host memory check. Larger targets are explicitly NOT_REQUESTED. The
extended profile requests the full size ladder. To require the exact 200-million-cell full graph solve, run with
``SCCS_SCALABILITY_PROFILE=exact_200m``. The notebook raises an error if the
complete allocation cannot be made. No chunked or out-of-core substitute is
used. A degree-30 no-chunk ladder is reported separately from the degree-4
200-million-cell performance graph.

Running the standalone benchmark
--------------------------------

Activate the environment containing scCS and run this small example
from the repository root. It uses the same solver as the Slurm script.

.. code-block:: bash

   python -m benchmarks.v08.run_dffp_200m_no_chunk \
       --cells 10000 --output smoke.json

For Slurm, submit from that same checkout. By default the job uses the
active Python interpreter, requests 256 GB, and attempts a complete
degree-four solve for 200 million cells. Set ``SCCS_PYTHON`` to an
interpreter accessible on the compute node. To test the submission on
a small allocation, use the following command.

.. code-block:: bash

   SCCS_PYTHON="$(command -v python)" SCCS_CELLS=10000 \
       sbatch --mem=4G benchmarks/v08/run_dffp_200m_no_chunk.slurm

The script writes a JSON file named for the cell count and job ID.
Set ``SCCS_OUTPUT`` to choose another path. Check the cell count,
convergence flag and residual before using the timing. Archive this
record with the Git revision, machine configuration and job resources.
A successful small run verifies the installation only.

Allocation boundaries
----------------------

These numerical workloads exclude AnnData subset copies, cell-ID metadata,
full-length score export and kinetic fitting. They do not establish an end-to-end
biological analysis at 200M cells. The source ZIP and repository include the
executed benchmark; PyPI distributions omit notebook media.
