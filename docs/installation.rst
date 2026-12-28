Installation
============

Scoring your own data
---------------------

If you already have a cell-to-cell transition matrix, install the core
package from `PyPI <https://pypi.org/project/scCS-py/>`_.

.. code-block:: bash

   python -m pip install scCS-py

For a scVelo graph, install ``"scCS-py[velocity]"`` instead. The ``all``
extra includes the tools for gene associations and enrichment.

Tutorial environment
--------------------

The notebooks live in the repository. Use the same checkout for the
notebooks and the code, especially if the PyPI version differs from
|release|. Start with a fresh Python 3.12 environment.

.. code-block:: bash

   git clone https://github.com/mcrewcow/scCS.git
   cd scCS
   python -m pip install -c constraints-tutorials.txt -e ".[tutorials]"
   jupyter lab tutorials/

If you prefer Conda, run these commands from the same repository in place
of the pip installation.

.. code-block:: bash

   conda env create -n sccs-tutorials -f environment-tutorials.yml
   conda activate sccs-tutorials
   python -m ipykernel install --user --name sccs-tutorials --display-name "scCS tutorials"
   jupyter lab tutorials/

Choose the matching kernel in JupyterLab. To check which copy is loaded,
run ``import scCS`` and ``print(scCS.__file__)``.

The :doc:`quickstart` uses the precomputed pancreas dataset. See
:doc:`tutorial_inputs` for downloads and offline use.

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
