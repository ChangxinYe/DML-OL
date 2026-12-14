from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "datasets"
WEIGHTS = ROOT / "checkpoints"
RUNS = ROOT / "results" / "runs"
REFERENCE = ROOT / "results" / "reference"
DATASETS = ("cub", "cars", "inshop")
METHODS = ("dgml", "contextual", "margin", "proxynca", "multisimilarity",
           "arcface", "contrastive", "snr", "softmax", "quadruplet")


def model_path(kind, dataset, method):
    return Path(kind) / dataset / f"{method}.pt"
