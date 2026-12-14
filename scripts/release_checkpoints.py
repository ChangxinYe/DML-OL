"""Verify the DML-OL weights locally. Use --upload-draft to stage them on GitHub."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

from paths import DATASETS, METHODS, REFERENCE, WEIGHTS, model_path
from scripts.checkpoints import asset_name, sha256


REPO = "ChangxinYe/DML-OL"
TAG = "v1.0.0"
RELEASES = f"repos/{REPO}/releases"
TITLE = f"DML-OL {TAG}: inference checkpoints"
URL = f"https://github.com/{REPO}"
NOTES = f"""30 retrieval baselines, 30 object locators and 3 CRNN checkpoints.

After [setup]({URL}/tree/{TAG}#readme), download and verify only the weights
needed to evaluate Margin on CUB:

```bash
python -m scripts.checkpoints --source {URL}/releases/download/{TAG} --dataset cub --method margin
python evaluate.py cub margin
```

Omit both filters to download all 63 files. See the
[SHA-256 manifest]({URL}/blob/{TAG}/results/reference/checkpoints.json) and
[protocol notes]({URL}/blob/{TAG}/results/reference/README.md).
The archived Cars DGML split and In-Shop DGML gallery preprocessing differ
from standard evaluation.
"""


def verify_local():
    manifest = json.loads((REFERENCE / "checkpoints.json").read_text())
    expected = {model_path(kind, dataset, method)
                for kind in ("baselines", "localization")
                for dataset in DATASETS for method in METHODS}
    expected.update(Path(f"crnn/cars_{pct}pct.pt") for pct in (1, 10, 30))
    if set(manifest) != {p.as_posix() for p in expected}:
        raise ValueError("Unexpected checkpoint manifest for this release")
    assets = {}
    for relative in sorted(expected):
        path = WEIGHTS / relative
        entry = manifest[relative.as_posix()]
        name = asset_name(relative)
        if name in assets or path.resolve() != path or not path.is_file():
            raise ValueError(f"Duplicate name, symlink or missing file: {path}")
        if path.stat().st_size != entry["bytes"] or sha256(path) != entry["sha256"]:
            raise ValueError(f"Invalid checkpoint: {path}")
        assets[name] = (path, entry)
    return assets


def api(endpoint, *args, body=None):
    gh = shutil.which("gh") or Path.home() / ".local/bin/gh"
    cmd = [gh, "api", "--hostname", "github.com", endpoint, *args]
    if body is not None:
        cmd.extend(["--method", "POST", "--input", "-"])
    result = subprocess.run(
        cmd, input=json.dumps(body) if body is not None else None,
        env=dict(os.environ, GH_PROMPT_DISABLED="1"), text=True,
        stdout=subprocess.PIPE, check=True, timeout=900,
    )
    return json.loads(result.stdout)


def check_draft(release):
    if (release["draft"] is not True or release["tag_name"] != TAG
            or release["name"] != TITLE):
        raise ValueError(f"Not the expected {TAG} draft. Refusing to modify it.")
    return release["id"]


def find_or_create_draft():
    pages = api(f"{RELEASES}?per_page=100", "--paginate", "--slurp")
    matches = [r for page in pages for r in page if r["tag_name"] == TAG]
    if len(matches) > 1:
        raise ValueError(f"Multiple releases found for {TAG}")
    if matches:
        return check_draft(matches[0])
    return check_draft(api(RELEASES, body={
        "tag_name": TAG, "target_commitish": "master", "draft": True,
        "name": TITLE, "body": NOTES,
    }))


def verified_assets(release_id, assets):
    release = api(f"{RELEASES}/{release_id}")
    if check_draft(release) != release_id:
        raise ValueError("Release ID changed")
    verified = set()
    for remote in release["assets"]:
        name = remote["name"]
        if name not in assets or name in verified:
            raise ValueError(f"Unexpected or duplicate asset: {name}")
        _, entry = assets[name]
        if (remote["state"] != "uploaded" or remote["size"] != entry["bytes"]
                or remote.get("digest") != "sha256:" + entry["sha256"]):
            raise ValueError(f"Unverified remote asset, not overwriting: {name}")
        verified.add(name)
    return verified


def upload_draft(assets):
    release_id = find_or_create_draft()
    endpoint = f"https://uploads.github.com/{RELEASES}/{release_id}/assets"
    for index, (name, (path, _)) in enumerate(assets.items(), 1):
        for attempt in range(3):
            # A dropped connection can hide a successful upload. Recheck before retrying.
            if name in verified_assets(release_id, assets):
                print(f"[{index}/{len(assets)}] Already verified: {name}")
                break
            print(f"[{index}/{len(assets)}] Uploading {name}", flush=True)
            try:
                api(f"{endpoint}?name={name}", "--method", "POST",
                    "-H", "Content-Type: application/octet-stream", "--input", str(path))
                break
            except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
                if attempt == 2:
                    raise
                time.sleep(2 ** (attempt + 1))
    if verified_assets(release_id, assets) != set(assets):
        raise ValueError("Incomplete draft. Run again to resume.")
    print(f"Verified {len(assets)} draft assets. Not published. {URL}/releases")


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--upload-draft", action="store_true",
                        help=f"Create or resume the {REPO} {TAG} draft. Never publishes.")
    args = parser.parse_args()
    try:
        assets = verify_local()
        size = sum(entry["bytes"] for _, entry in assets.values())
        print(f"Verified {len(assets)} local checkpoints ({size / 2**30:.2f} GiB).", flush=True)
        if args.upload_draft:
            upload_draft(assets)
        else:
            print("Local check only. No requests sent to GitHub.")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
