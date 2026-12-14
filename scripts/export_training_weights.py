"""Extract training-only tensors from the verified research archives."""
import argparse
import json
from pathlib import Path

import torch

from paths import DATASETS, REFERENCE, WEIGHTS
from scripts.checkpoints import sha256
from scripts.convert_archive import convert, read


def save(state, dest):
    dest.parent.mkdir(exist_ok=True, parents=True)
    if dest.exists():
        previous = torch.load(dest, weights_only=True, map_location="cpu")
        if previous.keys() != state.keys() or not all(torch.equal(previous[k], v) for k, v in state.items()):
            raise ValueError(f"Not overwriting {dest}")
    else:
        torch.save(state, dest)
    print(dest, sha256(dest))


def export(source, root):
    manifest = json.loads((REFERENCE / "checkpoints.json").read_text())
    for dataset in DATASETS:
        path = source / f"Hybrid_{dataset}_best.pt"
        entry = manifest[f"baselines/{dataset}/contextual.pt"]
        if sha256(path) != entry["source_sha256"]:
            raise ValueError(f"Unknown source: {path}")
        archive = torch.load(path, map_location="cpu", weights_only=True)
        weight = archive[1]["model.weight"]
        if weight.shape != (2048, 512) or not torch.isfinite(weight).all():
            raise ValueError(f"Invalid projector: {path}")
        save({"weight": weight.detach().clone()}, root / "projectors" / f"{dataset}.pt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--dgml-cub", type=Path)
    parser.add_argument("--checkpoint-root", type=Path, default=WEIGHTS)
    args = parser.parse_args()
    export(args.source, args.checkpoint_root)
    if args.dgml_cub:
        if sha256(args.dgml_cub) != "f6b3f7a77f99a672f609db9fcc94f3ac80a9119415fc87d27d1b593a10a1cf26":
            parser.error("Unknown DGML initialization checkpoint")
        save(convert(read(args.dgml_cub), "baselines", "dgml"),
             args.checkpoint_root / "initialization/cub-dgml.pt")
