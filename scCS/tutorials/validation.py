"""Locate the benchmark code used by the validation and practical notebooks."""

from pathlib import Path
import sys


def checkout_root() -> Path:
    """Find the scCS checkout and make its source-only benchmarks importable.

    Look above the notebook first, then beside an editable installation.
    The wheel deliberately excludes the benchmark scripts and their data.
    """
    here = Path.cwd()
    for root in (here, *here.parents, Path(__file__).resolve().parents[2]):
        if (root / "scCS/__init__.py").is_file() and (
            root / "benchmarks/validation/experiments.py"
        ).is_file():
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            return root
    raise FileNotFoundError(
        "Run this notebook from the scCS source checkout containing benchmarks/validation. "
        "See the tutorial installation guide for the editable install."
    )
