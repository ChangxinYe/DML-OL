"""Maintainer tool: extract inference tensors from the original local experiment archive."""
import argparse
import collections
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from paths import REFERENCE, WEIGHTS, model_path

DATASETS = {"cub200": "cub", "cars196": "cars", "in_shop": "inshop"}


class Discard(dict):
    """Stand-in for obsolete training classes. Never execute their code."""

    def __init__(self, *args, **kwargs):
        pass

    def __setstate__(self, state):
        pass


def read(path):
    names = ["yacs.config.CfgNode", "criteria.div_bd.DivBD", "torch.optim.adam.Adam", "criteria.margin.Margin",
             "batchminer.distance.BatchMiner", "utilities.logger.Progress_Saver",
             "torch.nn.modules.loss.MSELoss"]
    options = [(Discard, name) for name in names]
    options += [dict, collections.defaultdict, argparse.Namespace, np.dtype, np.ndarray]
    options += [type(np.dtype(t)) for t in ("float32", "float64", "int32", "int64")]
    for module in ("numpy.core.multiarray", "numpy._core.multiarray"):
        options += [(np.core.multiarray.scalar, module + ".scalar"),
                    (np.core.multiarray._reconstruct, module + "._reconstruct")]
    with torch.serialization.safe_globals(options):
        return torch.load(path, map_location="cpu", weights_only=True)


def convert(raw, kind, method):
    state = raw[0] if isinstance(raw, tuple) else raw["state_dict"]
    if kind == "crnn":
        return dict(state)
    if kind == "localization":
        # layer4 and the embedding projection are used only while training the locator.
        state = state.get("bb", state)
        return {k: v for k, v in state.items()
                if k.startswith(("backbone1.", "h_nn.model.", "w_nn.model."))}
    if method == "dgml":
        return {k.removeprefix("module."): v for k, v in state.items()}
    result = {}
    for key, value in state.items():
        if key.startswith("model.") and not key.startswith("model.fc."):
            key = key.removeprefix("model.")
            result[key.replace("last_linear.", "fc.").replace("embedding.", "fc.")] = value
    return result


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rows(file):
    with file.open(newline="") as f:
        return list(csv.DictReader(f))


def export(root, index):
    sources = {r["path"]: r for r in rows(index / "weights.csv")}
    plan = {}
    for r in rows(index / "results.csv"):
        dataset, method = DATASETS[r["dataset"]], r["baseline"]
        if r["protocol"] == "base":
            plan[model_path("baselines", dataset, method)] = r["retrieval_checkpoint"]
        elif r["protocol"] == "joint":
            plan[model_path("localization", dataset, method)] = r["localizer_candidate"]
    for r in rows(index / "crnn.csv"):
        plan[Path("crnn") / ("cars_" + r["train_Cars_pct"] + "pct.pt")] = r["checkpoint_candidate"]
    if len(plan) != 63 or set(plan.values()) != set(sources):
        raise ValueError("Incomplete or inconsistent source inventory")

    manifest = {}
    for rel, name in sorted(plan.items()):
        path = root / name
        expected = sources[name]["sha256"]
        if digest(path) != expected:
            raise ValueError(f"Source hash mismatch: {path}")
        out = WEIGHTS / rel
        out.parent.mkdir(exist_ok=True, parents=True)
        tensors = convert(read(path), rel.parts[0], rel.stem)
        if not tensors or not all(isinstance(t, torch.Tensor) for t in tensors.values()):
            raise ValueError(f"Invalid inference state: {name}")
        temp = out.with_suffix(".tmp")
        torch.save(tensors, temp)
        temp.replace(out)
        manifest[rel.as_posix()] = {"sha256": digest(out), "bytes": out.stat().st_size,
                                   "source_sha256": expected}
        print(rel, len(tensors), flush=True)
    REFERENCE.mkdir(parents=True, exist_ok=True)
    (REFERENCE / "checkpoints.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("index", type=Path)
    args = parser.parse_args()
    export(args.archive, args.index)
