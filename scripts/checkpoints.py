"""Verify local checkpoints, or fetch selected assets from a specified release."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

from paths import DATASETS, METHODS, REFERENCE, WEIGHTS, model_path

RELEASE_URL = "https://github.com/ChangxinYe/DML-OL/releases/download/v1.0.0"


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def asset_name(relative):
    return "-".join(relative.parts)


def ensure(root, relative, entry, source):
    dest = root / relative
    if dest.is_file():
        if sha256(dest) != entry["sha256"]:
            raise ValueError(f"Checksum mismatch, not overwriting: {dest}")
        return
    if not source:
        raise FileNotFoundError(f"Missing {dest}. Use --download to fetch the model.")
    url = source.rstrip("/") + "/" + asset_name(relative)
    print(f"Downloading {asset_name(relative)} ({entry['bytes'] / 2**20:.1f} MiB)", flush=True)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as directory:
        temp = Path(directory) / "download"
        with urlopen(url, timeout=60) as response, temp.open("wb") as file:
            shutil.copyfileobj(response, file)
        if temp.stat().st_size != entry["bytes"] or sha256(temp) != entry["sha256"]:
            raise ValueError(f"Invalid download: {url}")
        temp.replace(dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--download", action="store_const", const=RELEASE_URL, dest="source",
                        help="Download missing weights from the v1.0.0 release")
    source.add_argument("--source", help="Use a custom directory URL instead of GitHub")
    parser.add_argument("--checkpoint-root", type=Path, default=WEIGHTS)
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--method", choices=METHODS)
    parser.add_argument("--protocol", choices=["all", "base", "joint", "fixed"], default="all")
    args = parser.parse_args()
    manifest = json.loads((REFERENCE / "checkpoints.json").read_text())
    if args.dataset and args.method:
        selected = {model_path("baselines", args.dataset, args.method)}
        if args.protocol in ("all", "joint"):
            selected.add(model_path("localization", args.dataset, args.method))
        if args.protocol in ("all", "fixed"):
            selected.add(model_path("localization", args.dataset, "dgml"))
    elif args.dataset or args.method or args.protocol != "all":
        parser.error("Select both --dataset and --method, or neither for the complete manifest")
    else:
        selected = {Path(key) for key in manifest}
    for relative in sorted(selected):
        ensure(args.checkpoint_root, relative, manifest[relative.as_posix()], args.source)
        print("Verified", relative)


if __name__ == "__main__":
    main()
