Installation
===============

Package installation
--------------------

For the scoring API, check the
`available versions on PyPI <https://pypi.org/project/scCS-py/#history>`_.
If version |release| is listed, install the matching package with
``python -m pip install "scCS-py==1.0.3"``. Use the checkout instructions
below if that version is unavailable or you plan to run the notebooks.

Use the `scCS source checkout <https://github.com/mcrewcow/scCS>`_ for these
tutorials. Choose the same revision for the code and notebooks and run the
commands beside ``pyproject.toml``. This documentation describes version
|release|. Record ``git rev-parse HEAD`` with the version for reproducibility.

The wheel contains the scoring package. The source checkout also includes
the notebooks, validation scripts and reference manifests. A package
installation alone does not supply these files.

For the :doc:`quickstart`, install the tutorial environment below.
For the scoring API alone, install the checkout with
``python -m pip install .``. For scVelo integration use
``python -m pip install ".[velocity]"``. The ``all`` extra also installs
gene association and enrichment dependencies.

Tutorial environment
-----------------------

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

The :doc:`CellRank comparison <tutorials/20_cellrank_matched_comparison>`
requires the benchmark extra.
Run these commands in the tutorial environment, then select the **scCS
validation** kernel.

.. code-block:: bash

   python -m pip install -c constraints-tutorials.txt -e ".[tutorials,benchmarks]"
   python -m ipykernel install --user --name sccs-validation --display-name "scCS validation"

Development and verification
----------------------------

The development extra supports tests and documentation. Tests that need
missing optional dependencies skip automatically. Install Pandoc for the
documentation build. The CI tests use ``.[dev,all]``.

.. code-block:: bash

   python -m pip install -e ".[dev]"
   python -m pytest

For the full tutorial and benchmark test suite, start in a fresh Python
3.12 environment. The constraints pin the main scientific libraries.
Keep a complete environment record with your results.

.. code-block:: bash

   python -m pip install -c constraints-tutorials.txt -e ".[dev,tutorials,benchmarks]"
   python -m pip check
   python -m pip freeze > environment-used.txt
   python -m pytest
