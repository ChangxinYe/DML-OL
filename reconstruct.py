"""Train CRNN on Cars or evaluate its crop reconstruction on Cars and CUB."""
import argparse
import csv
from datetime import datetime, timezone
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from data_loaders.reconstruction import ReconstructionImages, crop_batch, image_paths, split_paths
from dml_ol.crnn import CRNN
from evaluation.checkpoints import load_model
from paths import DATA, REFERENCE, RUNS, WEIGHTS


def train(model, loader, args, out):
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    model.train()
    with (out / "loss.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "MSE"])
        for epoch in range(1, args.epochs + 1):
            total = 0.
            for images in loader:
                inputs, boxes, targets = crop_batch(images.to(args.device))
                optimizer.zero_grad(set_to_none=True)
                loss = F.mse_loss(model(inputs, boxes), targets)
                loss.backward()
                optimizer.step()
                total += loss.item()
            mean = total / len(loader)
            writer.writerow([epoch, mean])
            file.flush()
            print(f"Epoch {epoch}/{args.epochs}: MSE={mean:.8f}", flush=True)
            torch.save(model.state_dict(), out / f"epoch_{epoch}.pt")


@torch.inference_mode()
def evaluate(model, loader, device):
    from torchmetrics.functional.image import structural_similarity_index_measure

    totals = torch.zeros(4, device=device, dtype=torch.float64)
    for images in loader:
        inputs, boxes, targets = crop_batch(images.to(device))
        pred = model(inputs, boxes).flatten(0, 1).unsqueeze(1)
        target = targets.flatten(0, 1).unsqueeze(1)
        # The archived run treated RGB channels as separate images, then averaged batches.
        mse = F.mse_loss(pred, target)
        psnr = 10 * torch.log10((target.amax() - target.amin()).square() / mse)
        ssim = structural_similarity_index_measure(pred, target)
        cosine = F.cosine_similarity(pred.flatten(1), target.flatten(1)).mean()
        totals += torch.stack((mse, psnr, ssim, cosine))
    return dict(zip(("MSE", "PSNR", "SSIM", "CosSim"), (totals / len(loader)).tolist()))


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    training = modes.add_parser("train")
    training.add_argument("--epochs", type=int, default=300)
    training.add_argument("--lr", type=float, default=0.01)
    training.set_defaults(dataset="cars")
    testing = modes.add_parser("eval")
    testing.add_argument("dataset", choices=["cars", "cub"])
    testing.add_argument("--test-pct", type=int, choices=[70, 90, 99],
                         help="Cars only; default is the full held-out split")
    source = testing.add_mutually_exclusive_group()
    source.add_argument("--download", action="store_true")
    source.add_argument("--weights", type=Path, help="Evaluate a locally trained state dict")
    testing.add_argument("--checkpoint-root", type=Path, default=WEIGHTS)
    for mode in (training, testing):
        mode.add_argument("--train-pct", type=int, choices=[1, 10, 30], default=1)
        mode.add_argument("--data-root", type=Path, default=DATA)
        mode.add_argument("--output-dir", type=Path, default=RUNS)
        mode.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
        mode.add_argument("--workers", type=int, default=4)
        mode.add_argument("--batch-size", type=int)
        mode.add_argument("--max-samples", type=int, default=0, help="Smoke test only")
        mode.add_argument("--seed", type=int, default=1)
    args = parser.parse_args(argv)
    if args.batch_size is None:
        args.batch_size = 16 if args.train_pct == 30 else 2
    if args.max_samples < 0 or args.batch_size < 1 or args.workers < 0:
        parser.error("Invalid sample, batch or worker count")
    if args.mode == "train":
        if args.epochs < 1 or args.lr <= 0:
            parser.error("Epoch count and learning rate must be positive")
    elif args.dataset == "cub":
        if args.test_pct is not None:
            parser.error("CUB uses the entire dataset")
        args.test_pct = 100
    else:
        args.test_pct = args.test_pct or 100 - args.train_pct
        if args.test_pct + args.train_pct > 100:
            parser.error("The Cars test split would overlap the training images")
        if not args.weights and args.seed != 1:
            parser.error("Released checkpoints use the seed 1 Cars evaluation split")
        if args.weights:
            config = args.weights.parent / "config.json"
            if config.is_file():
                run = json.loads(config.read_text())
                if run.get("mode") == "train" and (run["train_pct"], run["seed"]) != (
                        args.train_pct, args.seed):
                    parser.error("Use the training run's --train-pct and --seed to avoid overlap")
    return args


def main():
    args = parse_args()
    training = args.mode == "train"
    torch.manual_seed(args.seed)
    torch.backends.cudnn.deterministic = True
    paths = image_paths(args.data_root, args.dataset)
    boundary = args.train_pct if training or args.dataset == "cub" else 100 - args.test_pct
    first, rest = split_paths(paths, boundary, args.seed)
    selected = first if training else rest
    if args.dataset == "cub":
        selected += first
    if args.max_samples:
        selected = selected[:args.max_samples]
        print("SMOKE TEST ONLY")
    if not selected:
        raise ValueError("Empty split; check dataset and training fraction")
    print(args.mode, args.dataset, len(selected), "images", flush=True)
    loader = DataLoader(ReconstructionImages(selected), batch_size=args.batch_size,
                        shuffle=training, num_workers=args.workers)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    out = args.output_dir / "crnn" / args.mode / timestamp
    out.mkdir(parents=True)
    print(out, flush=True)
    config = dict(vars(args), count=len(selected), smoke=bool(args.max_samples))
    (out / "config.json").write_text(json.dumps(config, indent=2, default=str) + "\n")
    if training:
        train(CRNN().to(args.device), loader, args, out)
        return
    if args.weights:
        model = CRNN()
        model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
        model.eval().to(args.device)
    else:
        relative = Path("crnn") / f"cars_{args.train_pct}pct.pt"
        model = load_model(args.checkpoint_root, relative, args.device, download=args.download)
    metrics = evaluate(model, loader, args.device)
    record = {"metrics": metrics, "smoke": bool(args.max_samples)}
    if not args.max_samples:
        test = f"{args.test_pct}% " + ("Cars" if args.dataset == "cars" else "CUB")
        with (REFERENCE / "reconstruction.csv").open() as file:
            record["reference"] = {
                r["metric"]: {"paper": float(r["paper"]), "log": float(r["log"])}
                for r in csv.DictReader(file)
                if int(r["cars_train_pct"]) == args.train_pct and r["test"] == test
            }
    report = json.dumps(record, indent=2, allow_nan=False)
    (out / "metrics.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
