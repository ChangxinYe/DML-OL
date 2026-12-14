"""Train a BBoxNN locator with a differentiable feature crop and a metric objective."""
import argparse
from pathlib import Path

import torch

from baselines.dgml.model import DGML
from dml_ol.joint import JointEmbedding
from evaluation.checkpoints import load_baseline, load_model
from paths import WEIGHTS, model_path
from scripts.checkpoints import training_initializer
from training import fit, parse_args


def build_model(args, crnn):
    retrieval = None
    args.initialization = "ImageNet V1"
    root = args.checkpoint_root
    if args.baseline:
        retrieval, state = load_baseline(args.baseline, args.dataset, args.method, args.cars_split)
        args.initialization = str(args.baseline)
        args.initialization_smoke = state["smoke"]
    elif (args.method, args.dataset) == ("dgml", "cub"):
        source, args.initialization = training_initializer(root, args.dataset, args.method, args.download)
        retrieval = DGML()
        retrieval.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
    elif args.method in ("contextual", "dgml"):
        relative = model_path("baselines", args.dataset, args.method)
        retrieval = load_model(root, relative, "cpu", download=args.download)
        args.initialization = str(relative)
    model = JointEmbedding(crnn, retrieval=retrieval, method=args.method)
    if args.method == "contextual" and args.baseline:
        model.projector.load_state_dict(state["projector"])
        args.projector = str(args.baseline)
    elif args.method == "contextual":
        source, args.projector = training_initializer(root, args.dataset, args.method, args.download)
        model.projector.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
    return model.to(args.device)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint-root", type=Path, default=WEIGHTS)
    parser.add_argument("--download", action="store_true", help="Fetch missing released weights")
    parser.add_argument("--baseline", type=Path, help="Initialize DGML or Contextual from a train.py run")
    args = parse_args(parser)
    if args.baseline and args.method not in ("dgml", "contextual"):
        parser.error("Only DGML and Contextual initialize the locator from a retrieval model")
    args.crnn = "cars_1pct.pt"
    crnn = load_model(args.checkpoint_root, Path("crnn") / args.crnn, args.device, download=args.download)
    return fit(args, build_model(args, crnn))


if __name__ == "__main__":
    main()
