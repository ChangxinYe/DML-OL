"""Run retrieval comparisons with the same entry point as single-model evaluation."""
import argparse

from evaluate import add_options, evaluate
from paths import DATASETS, METHODS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=["table1", "table2", "table3", "table4", "all"])
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=DATASETS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    add_options(parser)
    args = parser.parse_args()
    jobs = 0
    for dataset in args.datasets:
        if args.experiment != "all" and (dataset == "inshop") != (args.experiment in ("table2", "table4")):
            continue
        for method in args.methods:
            protocols = ["all"]
            if args.experiment != "all":
                target = "joint" if method == "dgml" or args.experiment in ("table1", "table2") else "fixed"
                protocols = ["base", target]
            for protocol in protocols:
                run = argparse.Namespace(**vars(args))
                run.dataset, run.method, run.protocol = dataset, method, protocol
                if dataset != "cars" or method != "dgml":
                    run.cars_split = "standard"
                if dataset != "inshop" or method != "dgml":
                    run.historical_gallery = False
                evaluate(run)
                jobs += 1
    if not jobs:
        parser.error("The requested datasets are not in that table")


if __name__ == "__main__":
    main()
