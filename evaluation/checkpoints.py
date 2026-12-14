import hashlib
import json

import torch

from baselines.retrieval import retrieval_model
from dml_ol.bboxnn import BBoxNN
from dml_ol.crnn import CRNN
from paths import REFERENCE
from scripts.checkpoints import RELEASE_URL, ensure


def load_baseline(path, dataset, method, cars_split):
    """Load a local train.py run, independently of the release manifest."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if (state.get("dataset"), state.get("method")) != (dataset, method):
        raise ValueError(f"Expected a train.py checkpoint for {dataset}/{method}: {path}")
    if dataset == "cars" and state["cars_split"] != cars_split:
        raise ValueError("Use the same --cars-split as the baseline training run")
    with torch.device("meta"):
        model = retrieval_model(method)
    model.load_state_dict(state["retrieval"], strict=True, assign=True)
    return model.eval(), state


def load_model(root, relative, device, *, download=False):
    manifest = json.loads((REFERENCE / "checkpoints.json").read_text())
    expected = manifest[relative.as_posix()]
    path = root / relative
    if not path.is_file():
        ensure(root, relative, expected, RELEASE_URL if download else None)
    with path.open("rb") as file:
        if hashlib.file_digest(file, "sha256").hexdigest() != expected["sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch: {path}")
        file.seek(0)
        weights = torch.load(file, map_location="cpu", weights_only=True)
    kind = relative.parts[0]
    with torch.device("meta"):
        if kind == "baselines":
            model = retrieval_model(relative.stem)
        elif kind == "localization":
            model = BBoxNN()
        else:
            model = CRNN()
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval().to(device)


def load_locator(path, dataset, method, cars_split):
    """Load a local training checkpoint or a legacy inference state dict."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    if "locator" in state:
        if (state.get("dataset"), state.get("method")) != (dataset, method):
            raise ValueError(f"Expected a locator checkpoint for {dataset}/{method}: {path}")
        if dataset == "cars" and state["cars_split"] != cars_split:
            raise ValueError("Use the same --cars-split as the locator training run")
        weights = state["locator"]
        metadata = {key: state[key] for key in ("dataset", "method", "epoch", "cars_split", "smoke")}
    else:
        weights, metadata = state, {}
    with torch.device("meta"):
        model = BBoxNN()
    model.load_state_dict(weights, strict=True, assign=True)
    return model.eval(), metadata
