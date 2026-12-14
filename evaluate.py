"""Evaluate pretrained retrieval models and their DML-OL variants."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from data_loaders.retrieval import Images, test_samples
from dml_ol.bboxnn import crop_images
from evaluation.checkpoints import load_baseline, load_locator, load_model
from evaluation.metrics import retrieval_metrics
from paths import DATA, DATASETS, METHODS, REFERENCE, RUNS, WEIGHTS, model_path


def add_options(parser):
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--checkpoint-root", type=Path, default=WEIGHTS)
    parser.add_argument("--download", action="store_true",
                        help="Download only missing checkpoints from the v1.0.0 release")
    parser.add_argument("--output-dir", type=Path, default=RUNS)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-samples", type=int, default=0, help="Per split; smoke test only")
    parser.add_argument("--cars-split", choices=["standard", "historical"], default="standard")
    parser.add_argument("--historical-gallery", action="store_true",
                        help="Reproduce the asymmetric DGML In-Shop baseline (gallery cropped)")


@torch.inference_mode()
def evaluate(args):
    if args.batch_size < 1 or args.workers < 0:
        raise ValueError("Batch size must be positive and worker count nonnegative")
    dataset, method = args.dataset, args.method
    protocols = ["base", "joint"] + ([] if method == "dgml" else ["fixed"])
    if args.protocol != "all":
        if args.protocol not in protocols:
            raise ValueError("DGML is the source locator; use joint instead of fixed")
        protocols = [args.protocol]
    legacy = args.cars_split == "historical"
    asymmetric = args.historical_gallery
    if asymmetric and (dataset, method) != ("inshop", "dgml"):
        raise ValueError("Historical gallery cropping is specific to DGML on In-Shop")
    if asymmetric:
        print("Historical DGML: the base run crops gallery images but not queries.")
    if legacy and (dataset, method) != ("cars", "dgml"):
        raise ValueError("Historical split applies only to DGML on Cars")
    if args.max_samples < 0 or args.max_samples == 1:
        raise ValueError("Use 0 for full evaluation or at least two samples")
    custom = getattr(args, "locator", None)
    if custom and "joint" not in protocols:
        raise ValueError("--locator replaces the joint locator; use --protocol joint or all")
    baseline = getattr(args, "baseline", None)
    if dataset == "cars" and ("fixed" in protocols or
                              (method == "dgml" and (not baseline or ("joint" in protocols and not custom)))):
        print("Caution: DGML Cars used a historical class split. See results/reference.")
    device = torch.device(args.device)
    if baseline:
        retrieval, state = load_baseline(baseline, dataset, method, args.cars_split)
        retrieval.to(device)
    else:
        retrieval = load_model(args.checkpoint_root, model_path("baselines", dataset, method),
                               device, download=args.download)
    locators = {}
    locator_metadata = {}
    for mode in dict.fromkeys(protocols + (["joint"] if asymmetric else [])):
        if mode == "joint" and custom:
            locator, locator_metadata = load_locator(custom, dataset, method, args.cars_split)
            locators[mode] = locator.to(device)
        elif mode != "base":
            name = method if mode == "joint" else "dgml"
            locators[mode] = load_model(args.checkpoint_root, model_path("localization", dataset, name),
                                        device, download=args.download)
    splits = test_samples(args.data_root, dataset, legacy)
    features = {mode: {} for mode in protocols}
    labels = {}
    for split, samples in splits.items():
        if args.max_samples:
            samples = samples[:args.max_samples]
        print(dataset, method, split, len(samples), flush=True)
        loader = DataLoader(Images(samples), batch_size=args.batch_size, num_workers=args.workers,
                            pin_memory=device.type == "cuda")
        outputs = {mode: [] for mode in protocols}
        targets = []
        for images, target in loader:
            images = images.to(device, non_blocking=True)
            targets.append(target)
            for mode in protocols:
                inputs = images
                if mode != "base" or (asymmetric and split == "gallery"):
                    amp = device.type == "cuda" and method == "contextual" and mode == "joint"
                    with torch.autocast(device.type, enabled=amp):
                        _, boxes = locators["joint" if mode == "base" else mode](images)
                    inputs = crop_images(images, boxes)
                with torch.autocast(device.type, enabled=device.type == "cuda" and method == "contextual"):
                    embedding = retrieval(inputs)
                outputs[mode].append(F.normalize(embedding.float()))
        labels[split] = torch.cat(targets).to(device)
        for mode in protocols:
            features[mode][split] = torch.cat(outputs[mode])
    values = {}
    for mode, x in features.items():
        if dataset == "inshop":
            result = retrieval_metrics(x["query"], labels["query"], method, x["gallery"], labels["gallery"])
        else:
            result = retrieval_metrics(x["test"], labels["test"], method)
        values[mode] = result
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = args.output_dir / dataset / method / timestamp
    out.mkdir(parents=True)
    record = {"dataset": dataset, "method": method, "device": str(device),
              "historical_gallery": asymmetric, "batch_size": args.batch_size,
              "counts": {k: len(v) for k, v in labels.items()}, "smoke": bool(args.max_samples),
              "cars_split": args.cars_split if dataset == "cars" else None, "metrics": values}
    summary = ["SMOKE TEST ONLY" if args.max_samples else f"{dataset} / {method}"]
    if baseline:
        record.update(baseline=str(baseline), baseline_epoch=state["epoch"])
        summary.append(f"Custom baseline: {baseline} (epoch {state['epoch']})")
        if state["smoke"]:
            record["smoke"] = True
            summary.append("SMOKE TEST ONLY: baseline trained with a batch limit")
    if custom:
        record["locator"] = str(custom)
        record["locator_metadata"] = locator_metadata
        summary.append(f"Custom joint locator: {custom}")
        if locator_metadata.get("smoke"):
            record["smoke"] = True
            summary.append("SMOKE TEST ONLY: locator trained with a batch-limited run or initializer")
    if asymmetric:
        summary.append("Historical protocol: base uses unmodified queries and cropped gallery.")
    if legacy:
        summary.append("Historical Cars split: 7,925 test images before sample limiting.")
    if not record["smoke"] and not (dataset == "cars" and method == "dgml" and not legacy):
        with (REFERENCE / "retrieval.csv").open() as file:
            comparison = []
            for row in csv.DictReader(file):
                mode, metric = row["protocol"], row["metric"]
                if (dataset, method, mode) == ("inshop", "dgml", "base") and not asymmetric:
                    continue
                if (row["dataset"], row["method"]) != (dataset, method) or mode not in values:
                    continue
                measured = values[mode][metric]
                comparison.append({"protocol": mode, "metric": metric, "measured": measured,
                                   "paper": float(row["paper"]), "log": float(row["log"]),
                                   "delta_paper": measured - float(row["paper"]),
                                   "delta_log": measured - float(row["log"])})
        record["comparison"] = comparison
    for mode, metrics in values.items():
        summary.append(mode + ": " + "  ".join(f"{k}={v:.4f}" for k, v in metrics.items()))
    for row in record.get("comparison", []):
        if row["metric"] == "R@1":
            summary.append("{protocol} R@1: paper={paper:.2f}, log={log:.4f}, "
                           "delta vs log={delta_log:+.4f} pp".format(**row))
    (out / "metrics.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")
    (out / "summary.txt").write_text("\n".join(summary) + "\n")
    print(*summary, out, sep="\n", flush=True)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--baseline", type=Path, help="Local train.py checkpoint for retrieval")
    parser.add_argument("--locator", type=Path, help="Local BBoxNN state dict for the joint protocol")
    parser.add_argument("--protocol", choices=["all", "base", "joint", "fixed"], default="all")
    add_options(parser)
    evaluate(parser.parse_args())
