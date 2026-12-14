import hashlib
import json

import torch

from baselines.retrieval import retrieval_model
from dml_ol.bboxnn import BBoxNN
from dml_ol.crnn import CRNN
from paths import REFERENCE


def load_model(root, relative, device):
    manifest = json.loads((REFERENCE / "checkpoints.json").read_text())
    expected = manifest[relative.as_posix()]
    path = root / relative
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
