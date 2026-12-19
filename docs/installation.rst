Installation
===============

Package installation
--------------------

Install the core package to score a transition matrix you already have.

.. code-block:: bash

   python -m pip install scCS-py

Use ``python -m pip install "scCS-py[velocity]"`` for scVelo integration.
The ``all`` extra also installs gene association and enrichment dependencies.
To run the notebooks, install the source checkout as described below.

Tutorial environment
-----------------------

Open a terminal in the `scCS source checkout
<https://github.com/mcrewcow/scCS>`_ beside ``pyproject.toml``.
Create the Python 3.12 environment and launch JupyterLab.

.. code-block:: bash

   conda env create -n sccs-tutorials -f environment-tutorials.yml
   conda activate sccs-tutorials
   python -m ipykernel install --user --name sccs-tutorials --display-name "scCS tutorials"
   jupyter lab tutorials/

If you already have a Python 3.12 environment, install the same dependencies
directly and launch JupyterLab from that environment.

.. code-block:: bash

   python -m pip install -c constraints-tutorials.txt -e ".[tutorials]"
   jupyter lab tutorials/

Use the kernel for the environment you just installed. If Jupyter imports a
different copy of scCS, run ``import scCS`` and ``print(scCS.__file__)`` in the
notebook to check the path. Switch kernels and restart before running all cells.

See :doc:`tutorial_inputs` for the prepared H5AD files and rebuild options.
The :ref:`Clark retina example <clark-retina>` downloads its fitted object
automatically. For a first analysis, choose a dataset in the :doc:`tutorials`
guide.

Optional dependencies
---------------------

The :doc:`CellRank comparison <tutorials/20_cellrank_matched_comparison>` and
:doc:`neuroblastoma BAM audit <neuroblastoma_data>` use the benchmark extra.
Run these commands in the tutorial environment, then select the **scCS
validation** kernel.

.. code-block:: bash

   python -m pip install -c constraints-tutorials.txt -e ".[tutorials,benchmarks]"
   python -m ipykernel install --user --name sccs-validation --display-name "scCS validation"

For tests and documentation, install the development extra from the checkout.

.. code-block:: bash

   python -m pip install -e ".[dev]"
