"""Reproduce the CSV or refit the models from the original three parquet files."""

import argparse
import os
from pathlib import Path
from time import monotonic

# Set the BLAS thread count before importing NumPy. LightGBM controls its own worker count.
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Fit rankers and run the temporal evaluation")
    parser.add_argument("--refit-selectors", action="store_true", help="Also rebuild all retrieval models")
    parser.add_argument("--resume", action="store_true", help="Reuse complete shards from this same run")
    parser.add_argument(
        "--verify", action="store_true", help="Require a byte match with reports/answer.sha256"
    )
    args = parser.parse_args()
    if args.refit_selectors and not args.train:
        parser.error("--refit-selectors requires --train")
    if args.resume and args.refit_selectors:
        parser.error("A full refit changes candidate generation. Do not reuse previously ranked shards.")
    if "I2I_DATA" in os.environ:
        os.environ["I2I_DATA"] = str(Path(os.environ["I2I_DATA"]).resolve())
    os.chdir(Path(__file__).resolve().parent)

    from data import prepare
    from features import prepare as pack
    from predict import infer
    from samples import build
    from shortlist import prepare_stage
    from timeline import prepare_timeline

    start = monotonic()
    prepare(resume=args.resume)
    prepare_timeline(resume=args.resume)
    if args.refit_selectors:
        from fit_selector import bootstrap, fit

        bootstrap()
        fit()
    if args.train:
        from compare import compare
        from evaluate import evaluate
        from inspect_data import profile
        from refresh import schedule
        from targets import build as target_counts
        from targets import report
        from train import fit

        profile()
        days = (6, 5, 4, 3, 2, 1)
        build(days, resume=args.resume)
        compare()
        prepare_stage((2, 1), resume=args.resume)
        pack(days, resume=args.resume)
        fit(True)
        evaluate()
        target_counts()
        report()
        fit(False)
        schedule()
    build((0,), resume=args.resume)
    prepare_stage((0,), resume=args.resume)
    infer(verify=args.verify)
    print(f"Finished in {monotonic() - start:.1f} seconds")


if __name__ == "__main__":
    main()
