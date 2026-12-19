"""Build the three reference inputs with python -m scCS.tutorials.prepare."""

from .inputs import prepare_inputs


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--refit", action="store_true", help="Rebuild all fits from public data.")
    parser.add_argument("--jobs", type=int, help="Workers for fitting velocity (default 1).")
    args = parser.parse_args()
    prepare_inputs(refit=args.refit, n_jobs=args.jobs)
