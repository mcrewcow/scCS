# scCS

[![PyPI version](https://img.shields.io/pypi/v/scCS-py)](https://pypi.org/project/scCS-py/)
[![Read the Docs build](https://readthedocs.org/projects/sccs-py/badge/?version=latest)](https://sccs-py.readthedocs.io/en/latest/)
[![Tests and package checks](https://github.com/mcrewcow/scCS/actions/workflows/python-package.yml/badge.svg?branch=main)](https://github.com/mcrewcow/scCS/actions/workflows/python-package.yml?query=branch%3Amain)

**scCS** measures cell-fate commitment from RNA velocity. You define a progenitor
population, its possible fates and an ordering such as latent time. For each
cell, scCS estimates which fates it can reach and whether it is moving forward
or backward along that ordering.

[Documentation](https://sccs-py.readthedocs.io/) · [Quick start](https://sccs-py.readthedocs.io/en/latest/quickstart.html) · [Tutorials](https://sccs-py.readthedocs.io/en/latest/tutorials.html) · [API](https://sccs-py.readthedocs.io/en/latest/api.html)

## Installation

For the latest code and notebooks, use Python 3.12.

```bash
git clone https://github.com/mcrewcow/scCS.git
cd scCS
python -m pip install -c constraints-tutorials.txt -e ".[tutorials]"
```

If you already have a transition matrix, the [core package on PyPI](https://pypi.org/project/scCS-py/) is enough.

## Example

The first call downloads a pancreas dataset with precomputed RNA velocity.

```python
import scCS
from scCS import tutorials

adata = tutorials.pancreas()
scorer = scCS.SingleScorer(
    adata,
    root=("Ngn3 high EP", "Pre-endocrine"),
    branches=["Alpha", "Beta", "Delta", "Epsilon"],
    obs_key="clusters",
)
scorer.build_embedding(ordering_metric="latent_time")
scorer.fit(scoring_mode="future_fate")
result = scorer.score()
scorer.plot_star(result, color_by="future_fate_affinity:Beta")
```

For comparisons across conditions, see [choosing a scorer](https://sccs-py.readthedocs.io/en/latest/method_selection.html).

## Citation

[Methods preprint](https://doi.org/10.64898/2026.07.27.741070) · [Original study](https://doi.org/10.1016/j.isci.2026.117232) · [Software citation](https://github.com/mcrewcow/scCS/blob/main/CITATION.cff)
