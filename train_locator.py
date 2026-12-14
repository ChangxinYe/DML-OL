"""Train a BBoxNN locator with a differentiable feature crop and a metric objective."""
import argparse
import csv
from datetime import datetime, timezone
from itertools import islice
import json
from pathlib import Path
import random

import torch
from torch.utils.data import DataLoader

from baselines.losses import METHODS, MetricLoss
from data_loaders.retrieval import ClassPairs, Images, train_samples
from dml_ol.joint import JointEmbedding
from evaluation.checkpoints import load_model
from paths import DATA, DATASETS, RUNS, WEIGHTS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", choices=DATASETS)
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--data-root", type=Path, default=DATA)
    parser.add_argument("--checkpoint-root", type=Path, default=WEIGHTS)
    parser.add_argument("--download", action="store_true", help="Fetch missing released CRNN weights")
    parser.add_argument("--output-dir", type=Path, default=RUNS)
    parser.add_argument("--epochs", type=int, default=150)
    parser.add_argument("--batch-size", type=int, default=112)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--max-batches", type=int, default=0, help="Limit batches per epoch for testing")
    parser.add_argument("--save-every", type=int, default=0,
                        help="Keep additional numbered locators every N epochs")
    args = parser.parse_args()
    if args.epochs < 1 or args.lr <= 0 or min(args.workers, args.max_batches, args.save_every) < 0:
        parser.error("Invalid epoch count, learning rate, worker count, batch limit or save interval")
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    samples = train_samples(args.data_root, args.dataset)
    sampler = ClassPairs(samples, args.batch_size)
    loader = DataLoader(Images(samples, training=True), batch_sampler=sampler,
                        num_workers=args.workers, persistent_workers=args.workers > 0)
    crnn = load_model(args.checkpoint_root, Path("crnn/cars_1pct.pt"), args.device,
                      download=args.download)
    model = JointEmbedding(crnn).to(args.device)
    objective = MetricLoss(args.method, len(sampler.groups)).to(args.device)
    groups = [{"params": [p for p in model.parameters() if p.requires_grad],
               "lr": args.lr, "weight_decay": 4e-4}]
    optimizer = torch.optim.Adam(groups + objective.parameter_groups(args.lr))
    scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=[1000], gamma=0.3)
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
                loss.backward()
                optimizer.step()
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
