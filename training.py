"""Common sampling, optimization and logging for baselines and locators."""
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
from baselines.losses import MetricLoss
from data_loaders.retrieval import ClassPairs, Images, train_samples
from paths import DATA, DATASETS, METHODS, RUNS


def defaults(method, dataset, *, baseline=False):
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
    if baseline and method == "dgml":
        settings.update(min_scale=0.08, milestones=[100], decay=0.002, query_decay=0.001)
        settings.update({
            "cub": dict(epochs=100, milestones=[55], decay=0.003, diversity_weight=0.02),
            "cars": dict(epochs=200, seed=1, diversity_weight=0.01),
            "inshop": dict(epochs=150, milestones=[100, 1000], decay=3e-4,
                           query_decay=1e-4, diversity_weight=0.03),
        }[dataset])
    elif baseline and method == "contextual":
        settings.update(epochs=150, min_scale={"cub": 0.16, "cars": 0.12, "inshop": 0.08}[dataset])
    elif baseline and (method, dataset) == ("multisimilarity", "inshop"):
        settings.update(lr=5e-6)
    return settings


def training_setup(args, model, classes):
    if args.method == "dgml" and args.baseline_training:
        objective = GroupLoss(classes, args.diversity_weight).to(args.device)
        backbone, head = model.retrieval.model
        groups = [
            {"params": backbone.parameters()},
            {"params": head.key_conv.parameters()},
            {"params": head.val_conv.parameters()},
            {"params": head.que_embedding.parameters(), "weight_decay": args.query_decay},
            {"params": objective.parameters(), "lr": 5e-5, "weight_decay": 0.},
        ]
        optimizer = torch.optim.Adam(groups, lr=args.lr, weight_decay=args.decay)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=args.milestones, gamma=0.3)
    elif args.method == "dgml":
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
        encoder = [model.retrieval] if args.baseline_training else [model.locator, model.tail]
        groups = [{"params": part.parameters()} for part in encoder]
        groups.append({"params": model.projector.parameters(), "lr": 2 * args.lr})
        optimizer = torch.optim.AdamW(groups, lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.step, gamma=args.gamma)
    else:
        objective = MetricLoss(args.method, classes).to(args.device)
        groups = [{"params": [p for p in model.parameters() if p.requires_grad],
                   "lr": args.lr, "weight_decay": 4e-4}]
        optimizer = torch.optim.Adam(groups + objective.parameter_groups(args.lr))
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[1000], gamma=0.3)
    return objective, optimizer, scheduler


def parse_args(parser, *, baseline=False):
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--data-root", type=Path, default=DATA)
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
                        help="Keep additional numbered snapshots every N epochs")
    args = parser.parse_args()
    args.baseline_training = baseline
    for key, value in defaults(args.method, args.dataset, baseline=baseline).items():
        if getattr(args, key, None) is None:
            setattr(args, key, value)
    legacy = args.cars_split == "historical"
    if legacy and (args.dataset, args.method) != ("cars", "dgml"):
        parser.error("The historical Cars split applies only to DGML on Cars")
    if not baseline and not args.baseline and (args.dataset, args.method) == ("cars", "dgml"):
        print("Caution: DGML initialization may have seen standard Cars test classes.")
    if args.epochs < 1 or args.lr <= 0 or min(args.workers, args.max_batches, args.save_every) < 0:
        parser.error("Invalid epoch count, learning rate, worker count, batch limit or save interval")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    return args


def fit(args, model):
    samples = train_samples(args.data_root, args.dataset, legacy_cars=args.cars_split == "historical")
    if args.method == "contextual":
        sampler = BalancedBatches(samples, args.batch_size, inshop=args.dataset == "inshop")
    else:
        sampler = ClassPairs(samples, args.batch_size)
    loader = DataLoader(Images(samples, training=True, min_scale=args.min_scale), batch_sampler=sampler,
                        num_workers=args.workers, persistent_workers=args.workers > 0)
    objective, optimizer, scheduler = training_setup(args, model, len(sampler.groups))
    amp = args.method == "contextual" and torch.device(args.device).type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    steps = min(args.max_batches or len(loader), len(loader))
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    kind = "baseline" if args.baseline_training else "locator"
    out = args.output_dir / (kind + "s") / args.dataset / args.method / timestamp
    out.mkdir(parents=True)
    config = dict(vars(args), images=len(samples), classes=len(sampler.groups),
                  steps=steps, smoke=bool(args.max_batches) or getattr(args, "initialization_smoke", False))
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    print(out, flush=True)
    if args.max_batches:
        print("SMOKE TEST ONLY")
    with (out / "loss.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "loss", "lr", "updates"])
        for epoch in range(1, args.epochs + 1):
            total = 0.
            updates = 0
            for images, labels in islice(loader, steps):
                optimizer.zero_grad(set_to_none=True)
                embeddings = model(images.to(args.device))
                loss = objective(embeddings, labels.to(args.device))
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
                scaler.scale(loss).backward()
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                updates += int(scaler.get_scale() >= scale)
                total += loss.item()
            writer.writerow([epoch, total / steps, optimizer.param_groups[0]["lr"], updates])
            file.flush()
            if updates:
                scheduler.step()
            state = model.checkpoint(args, epoch)
            temporary = out / f"{kind}.tmp"
            torch.save(state, temporary)
            temporary.replace(out / f"{kind}.pt")
            if args.save_every and epoch % args.save_every == 0:
                torch.save(state, out / f"{kind}_{epoch}.pt")
            print(f"Epoch {epoch}/{args.epochs}: loss={total / steps:.6f}, updates={updates}/{steps}",
                  flush=True)
    return out
