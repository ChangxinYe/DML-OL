"""Import compact paper and experiment records from the private provenance index."""
import argparse
import csv
from pathlib import Path

from paths import REFERENCE
from scripts.convert_archive import DATASETS, rows


def write_csv(name, fields, data):
    REFERENCE.mkdir(parents=True, exist_ok=True)
    with (REFERENCE / name).open("w", newline="") as file:
        writer = csv.writer(file, lineterminator="\n")
        writer.writerow(fields)
        writer.writerows(data)


def export(index):
    metrics = []
    for r in rows(index / "results.csv"):
        dataset = DATASETS[r["dataset"]]
        names = ("R@1", "R@10", "R@20", "R@40") if dataset == "inshop" else (
            "R@1", "R@2", "R@4", "R@8", "mAP")
        for name, paper, log in zip(names, r["paper_metrics_pct"].split(),
                                    r["log_metrics_pct"].split(), strict=True):
            metrics.append([dataset, r["baseline"], r["protocol"], name, paper, log])
    write_csv("retrieval.csv", ["dataset", "method", "protocol", "metric", "paper", "log"], metrics)

    records = []
    for r in rows(index / "crnn.csv"):
        for name, paper, log in zip(("PSNR", "SSIM", "CosSim", "MSE"),
                                    r["paper_PSNR_SSIM_CosSim_MSE"].split(),
                                    r["log_PSNR_SSIM_CosSim_MSE"].split(), strict=True):
            records.append([r["train_Cars_pct"], r["test"], name, paper, log])
    write_csv("reconstruction.csv", ["cars_train_pct", "test", "metric", "paper", "log"], records)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=Path)
    export(parser.parse_args().index)
