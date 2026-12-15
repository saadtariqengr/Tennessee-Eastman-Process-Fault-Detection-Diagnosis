"""Run the full TEP fault detection and diagnosis pipeline.

Examples
    python main.py                                 # real data in data/raw, default subset
    python main.py --n-train-runs 20 --n-test-runs 5   # lighter run for a small laptop
    python main.py --demo                          # synthetic data, only checks the code runs
"""
import argparse
import logging

from src import config as C
from src.data_loader import DataNotFoundError, build_dataset, save_inventory
from src.pipeline import Settings, run_pipeline
from src.synthetic import make_synthetic_dataset


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw-dir", default=str(C.RAW_DIR), help="folder with the four RData files")
    p.add_argument("--results-dir", default=None, help="default: results (results_demo with --demo)")
    p.add_argument("--n-train-runs", type=int, default=40,
                   help="runs kept per fault in training files (0 keeps all runs)")
    p.add_argument("--n-test-runs", type=int, default=10,
                   help="runs kept per fault in testing files (0 keeps all runs)")
    p.add_argument("--normal-multiplier", type=int, default=2,
                   help="fault-free runs kept = multiplier x runs per fault")
    p.add_argument("--rolling", type=int, default=0, help="add causal rolling mean features, window size")
    p.add_argument("--svm", action="store_true", help="also train a linear SVM (slower)")
    p.add_argument("--trees", type=int, default=100)
    p.add_argument("--stages", default="eda,binary,diagnosis,anomaly,explain")
    p.add_argument("--save-models", action="store_true")
    p.add_argument("--no-cache", action="store_true")
    p.add_argument("--n-jobs", type=int, default=-1)
    p.add_argument("--seed", type=int, default=C.RANDOM_STATE)
    p.add_argument("--demo", action="store_true", help="use small synthetic data (not TEP)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    results = args.results_dir or str(C.ROOT / ("results_demo" if args.demo else "results"))
    cfg = Settings(results_dir=results, n_train_runs=args.n_train_runs or None,
                   n_test_runs=args.n_test_runs or None,
                   normal_multiplier=args.normal_multiplier, rolling_window=args.rolling,
                   include_svm=args.svm, n_trees=args.trees, seed=args.seed,
                   n_jobs=args.n_jobs, save_models=args.save_models,
                   stages=tuple(s.strip() for s in args.stages.split(",")))
    if args.demo:
        logging.warning("DEMO MODE: synthetic data, outputs are not TEP results")
        ds = make_synthetic_dataset(seed=args.seed)
    else:
        try:
            ds = build_dataset(args.raw_dir, cfg.n_train_runs, cfg.n_test_runs,
                               cfg.normal_multiplier, args.seed, use_cache=not args.no_cache)
        except DataNotFoundError as err:
            raise SystemExit(f"\n{err}\n\nSee README.md, section 'Getting the data'.")
    C.PROC_DIR.mkdir(parents=True, exist_ok=True)
    import pathlib
    pathlib.Path(results).mkdir(parents=True, exist_ok=True)
    save_inventory(ds, pathlib.Path(results) / "data_inventory.json")
    run_pipeline(ds, cfg)


if __name__ == "__main__":
    main()
