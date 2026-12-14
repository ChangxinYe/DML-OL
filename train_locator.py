"""Train a BBoxNN locator with a differentiable feature crop and a metric objective."""
import argparse
import csv
from datetime import datetime, timezone
from itertools import islice
import json
from pathlib import Path
import random

import numpy as np
import torch
from torch.utils.data import DataLoader

from baselines.contextual.loss import HybridLoss
from baselines.contextual.sampler import BalancedBatches
from baselines.dgml.loss import GroupLoss
from baselines.dgml.model import DGML
from baselines.losses import MetricLoss
from data_loaders.retrieval import ClassPairs, Images, train_samples
from dml_ol.joint import JointEmbedding
from evaluation.checkpoints import load_model
from paths import DATA, DATASETS, METHODS, RUNS, WEIGHTS, model_path
from scripts.checkpoints import sha256


def defaults(method, dataset):
    settings = dict(epochs=150, batch_size=112, lr=1e-5, seed=1, min_scale=0.08)
    if method in ("dgml", "contextual"):
        settings["min_scale"] = {"cub": 0.4, "cars": 0.3, "inshop": 0.08}[dataset]
    if method == "dgml":
        settings.update(seed=4, epochs=300 if dataset == "inshop" else 150)
    elif method == "contextual":
        settings.update({
            "cub": dict(batch_size=128, epochs=160, lr=1.4e-4, step=10, gamma=0.3, lam=0.05, eps=0.04),
            "cars": dict(batch_size=64, lr=8e-5, step=20, gamma=0.5, lam=0.2, eps=0.05),
            "inshop": dict(batch_size=128, lr=4e-5, step=15, gamma=0.3, lam=0.2, eps=0.05),
        }[dataset])
    return settings


def build_model(args, crnn):
    retrieval = None
    args.initialization = "ImageNet V1"
    root = args.checkpoint_root
    if args.method in ("contextual", "dgml"):
        source = root / "initialization/cub-dgml.pt"
        if (args.method, args.dataset) == ("dgml", "cub") and source.is_file():
            retrieval = DGML()
            retrieval.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
            args.initialization = f"{source} sha256:{sha256(source)}"
        else:
            relative = model_path("baselines", args.dataset, args.method)
            retrieval = load_model(root, relative, "cpu", download=args.download)
            args.initialization = str(relative)
            if (args.method, args.dataset) == ("dgml", "cub"):
                print("Caution: using released CUB DGML weights, not the historical initializer.")
    model = JointEmbedding(crnn, retrieval=retrieval, method=args.method)
    if args.method == "contextual":
        source = root / "projectors" / f"{args.dataset}.pt"
        if source.is_file():
            model.projector.load_state_dict(torch.load(source, map_location="cpu", weights_only=True))
            args.projector = f"{source} sha256:{sha256(source)}"
        else:
            args.projector = "random"
            print("Caution: training-only Contextual projector unavailable; initializing randomly.")
    return model.to(args.device)


def training_setup(args, model, classes):
    if args.method == "dgml":
        objective = GroupLoss(classes).to(args.device)
        groups = [
            {"params": model.locator.backbone1.parameters()},
            {"params": model.tail[0].parameters()},
            {"params": model.locator.h_nn.parameters(), "lr": 3 * args.lr},
            {"params": model.locator.w_nn.parameters(), "lr": 3 * args.lr},
            {"params": model.tail[1].parameters(), "lr": 3 * args.lr},
            {"params": objective.parameters(), "lr": 5e-5, "weight_decay": 0.},
        ]
        optimizer = torch.optim.Adam(groups, lr=args.lr, weight_decay=1e-3)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[50], gamma=0.3)
    elif args.method == "contextual":
        objective = HybridLoss(args.lam, args.eps)
        groups = [{"params": model.locator.parameters()}, {"params": model.tail.parameters()},
                  {"params": model.projector.parameters(), "lr": 2 * args.lr}]
        optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step, gamma=args.gamma)
    else:
        objective = MetricLoss(args.method, classes).to(args.device)
        groups = [{"params": [p for p in model.parameters() if p.requires_grad],
                   "lr": args.lr, "weight_decay": 4e-4}]
        optimizer = torch.optim.Adam(groups + objective.parameter_groups(args.lr))
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[1000], gamma=0.3)
    return objective, optimizer, scheduler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--checkpoint-root", type=Path, default=WEIGHTS)
    parser.add_argument("--download", action="store_true", help="Fetch missing released weights")
    parser.add_argument("--cars-split", choices=["standard", "historical"], default="standard")
    parser.add_argument("--output-dir", type=Path, default=RUNS)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--lr", type=float)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-batches", type=int, default=0, help="Limit batches per epoch for testing")
    parser.add_argument("--save-every", type=int, default=0,
                        help="Keep additional numbered locators every N epochs")
    args = parser.parse_args()
    for key, value in defaults(args.method, args.dataset).items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    legacy = args.cars_split == "historical"
    if legacy and (args.dataset, args.method) != ("cars", "dgml"):
        parser.error("The historical Cars split applies only to DGML on Cars")
    if (args.dataset, args.method) == ("cars", "dgml"):
        print("Caution: DGML initialization may have seen standard Cars test classes.")
    if args.epochs < 1 or args.lr <= 0 or min(args.workers, args.max_batches, args.save_every) < 0:
        parser.error("Invalid epoch count, learning rate, worker count, batch limit or save interval")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    samples = train_samples(args.data_root, args.dataset, legacy_cars=legacy)
    if args.method == "contextual":
        sampler = BalancedBatches(samples, args.batch_size, inshop=args.dataset == "inshop")
    else:
        sampler = ClassPairs(samples, args.batch_size)
    loader = DataLoader(Images(samples, training=True, min_scale=args.min_scale), batch_sampler=sampler,
                        num_workers=args.workers, persistent_workers=args.workers > 0)
    crnn = load_model(args.checkpoint_root, Path("crnn/cars_1pct.pt"), args.device,
                      download=args.download)
    model = build_model(args, crnn)
    objective, optimizer, scheduler = training_setup(args, model, len(sampler.groups))
    amp = args.method == "contextual" and torch.device(args.device).type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    steps = min(args.max_batches or len(loader), len(loader))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = args.output_dir / "locators" / args.dataset / args.method / timestamp
    out.mkdir(parents=True)
    config = dict(vars(args), images=len(samples), classes=len(sampler.groups),
                  steps=steps, smoke=bool(args.max_batches), crnn="cars_1pct.pt")
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    print(out, flush=True)
    if args.max_batches:
        print("SMOKE TEST ONLY")
    with (out / "loss.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "loss", "lr"])
        for epoch in range(1, args.epochs + 1):
            total = 0.
            for images, labels in islice(loader, steps):
                optimizer.zero_grad(set_to_none=True)
                embeddings = model(images.to(args.device))
                loss = objective(embeddings, labels.to(args.device))
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                total += loss.item()
            writer.writerow([epoch, total / steps, optimizer.param_groups[0]["lr"]])
            file.flush()
            scheduler.step()
            # Export only inference tensors. Never replace release assets.
            temporary = out / "locator.tmp"
            torch.save(model.locator.state_dict(), temporary)
            temporary.replace(out / "locator.pt")
            if args.save_every and epoch % args.save_every == 0:
                torch.save(model.locator.state_dict(), out / f"locator_{epoch}.pt")
            print(f"Epoch {epoch}/{args.epochs}: loss={total / steps:.6f}", flush=True)


if __name__ == "__main__":
    main()
