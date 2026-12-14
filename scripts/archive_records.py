"""Collect archived evidence, not predictions. Run from the DML-OL checkout."""
import argparse
import ast
import csv
import hashlib
import json
import re
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from paths import REFERENCE, ROOT

OUT = REFERENCE / "history"
PRIVATE = ROOT / "archive"
DATASETS = {"cub200": "cub", "cars196": "cars", "in_shop": "inshop"}
CONTEXTUAL = {
    "cub": ("2025-02-15-21-39-56", "2024-12-23-07-26-26", 49),
    "cars": ("2025-02-15-21-40-11", "2025-02-17-10-48-47", 42),
    "inshop": ("2025-02-15-21-40-20", "2025-02-17-10-48-58", 101),
}


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(fields.split())
        writer.writerows(rows)


def clean(text):
    # Preserve line numbering. Never publish machine paths or tracker credentials.
    text = re.sub(r"(?:[A-Za-z]:)?[/\\](?:data|home|root|mnt|Users|workspace)[/\\]\S*", "<local>", text)
    text = re.sub(r"\b[A-Za-z]:[/\\]\S+", "<local>", text)
    return re.sub(r"(?im)^([ \t]*\w*(?:password|token|api_key|wandb_key|secret)\w*)[: \t\n]+[^\n]+",
                  r"\1: <redacted>", text)


def snapshot(source, relative):
    """Keep byte-identical originals private and never silently replace a previous copy."""
    data = source.read_bytes()
    path = PRIVATE / "originals" / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Source differs from local snapshot: {relative}")
    else:
        path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def parse_retrieval(lines, number, map_line=""):
    line = lines[number - 1]
    if lines[0].startswith("e_recall@"):
        fields = next(csv.DictReader([lines[0], line]))
        values = {k.replace("e_recall", "R"): float(v) * 100 for k, v in fields.items()}
        if map_line:
            values["mAP"] = float(map_line) * 100
    elif "e_recall@" in line:
        metrics = re.findall(r"'(e_recall@\d+|mAP)':\s*(?:np.float64\()?([\d.]+)", line)
        values = {k.replace("e_recall", "R"): float(v) * 100 for k, v in metrics}
    else:
        metrics = re.findall(r"(R@\d+|mAP):([\d.]+)", line)
        values = {k: float(v) * (1 if k == "mAP" else 100) for k, v in metrics}
    return values


def check_metrics(expected, actual, label):
    for metric, value in expected.items():
        if metric not in actual or abs(float(value) - actual[metric]) > 0.00000051:
            raise ValueError(f"{label} {metric}: expected {value}, got {actual.get(metric)}")


def training_dir(root, rel, filename):
    kind, dataset = rel.parts[:2]
    if rel.stem == "contextual":
        base, joint, epoch = CONTEXTUAL[dataset]
        path = root / "MLUCS"
        if kind == "baselines":
            return path / "results" / dataset / base, str(epoch)
        if dataset == "cub":
            path /= "224x224"
        return path / "bboxNN_results" / dataset / joint, ""
    if kind == "crnn" or (kind == "localization" and rel.stem == "dgml"):
        return filename.parent.parent, filename.stem.removeprefix("E")
    return filename.parent, ""


def training(root):
    weights = {w["sha256"]: w for w in read_csv(PRIVATE / "weights.csv")}
    manifest = json.loads((REFERENCE / "checkpoints.json").read_text())
    records, lookup = [], {}
    for key, info in manifest.items():
        rel = Path(key)
        weight = weights[info["source_sha256"]]
        source = root / weight["path"]
        folder, epoch = training_dir(root, rel, source)
        lookup[weight["path"]] = key
        target = OUT / rel.with_suffix(".txt")
        target.parent.mkdir(parents=True, exist_ok=True)
        association = "checkpoint directory"
        if rel.stem == "contextual":
            association = "tensor fingerprint"
            if key == "localization/cub/contextual.pt":
                association = "matching scores only; different tensor fingerprint"
        files = [folder / name for name in (
            "args.txt", "Parameter_Info.txt", "train_losses.txt", "train_log.txt",
            "test_log.txt", "eval_results.txt")]
        for pattern in ("Data_Train_loss.csv", "Data_Train_epochs.csv",
                        "Data_*_e_recall.csv", "Data_*_mAP_1000.csv", "Data_*_mAP.csv"):
            files.extend(sorted((folder / "CSV_Logs").glob(pattern)))
        parts = [f"Run: {folder.name}", f"Candidate: {key}", f"Association: {association}"]
        for path in files:
            if path.is_file():
                digest = snapshot(path, rel.with_suffix("") / path.name)
                parts.extend(["", f"=== {path.name} | source sha256: {digest} ===",
                              clean(path.read_text()).rstrip()])
        if len(parts) < 9:
            raise ValueError(f"Insufficient training records in {folder}")
        target.write_text("\n".join(parts) + "\n")
        records.append([key, folder.name, epoch or weight["epoch_if_extracted"], association,
                        target.relative_to(OUT), info["source_sha256"]])
    write_csv(OUT / "training.csv", "checkpoint run epoch association record source_sha256", records)
    return lookup


def retrieval(root, lookup):
    reference = {}
    for row in read_csv(REFERENCE / "retrieval.csv"):
        key = row["dataset"], row["method"], row["protocol"]
        reference.setdefault(key, {})[row["metric"]] = row["log"]
    entries = []
    for r in read_csv(PRIVATE / "results.csv"):
        key = DATASETS[r["dataset"]], r["baseline"], r["protocol"]
        dataset, method, mode = key
        path = root / r["recall_log"]
        folder = path.parent.parent if path.suffix == ".csv" else path.parent
        private = Path("evaluation", *key)
        for name in ("args.txt", "Parameter_Info.txt", "training_summary.txt"):
            if (folder / name).is_file():
                snapshot(folder / name, private / name)
        number = int(r["line_1based"])
        digest = snapshot(path, private / path.name)
        lines = path.read_text().splitlines()
        map_line = map_digest = ""
        if r["mAP_log_if_separate"]:
            map_file = root / r["mAP_log_if_separate"]
            map_digest = snapshot(map_file, private / map_file.name)
            map_line = map_file.read_text().splitlines()[number - 1]
        values = parse_retrieval(lines, number, map_line)
        check_metrics(reference.pop(key), values, key)
        locator = r["localizer_candidate"]
        if key == ("inshop", "dgml", "base"):
            # The archived baseline crops only the gallery with the joint locator.
            locator = next(p for p, k in lookup.items() if k == "localization/inshop/dgml.pt")
        entries.append([*key, folder.name, path.name, number, lines[number - 1], map_line,
                        lookup[r["retrieval_checkpoint"]], lookup[locator] if locator else "",
                        digest, map_digest])
    if reference:
        raise ValueError(f"Missing retrieval records: {list(reference)}")
    write_csv(OUT / "evaluation.csv",
              "dataset method protocol run source line original_line mAP_1000_line "
              "retriever locator_candidate source_sha256 mAP_sha256", entries)
    return entries


def reconstruction(root, lookup):
    records = []
    reference = {}
    for row in read_csv(REFERENCE / "reconstruction.csv"):
        reference.setdefault((row["cars_train_pct"], row["test"]), {})[row["metric"]] = row["log"]
    for row in read_csv(PRIVATE / "crnn.csv"):
        path = root / row["log"]
        key = row["train_Cars_pct"], row["test"]
        private = Path("reconstruction", path.parent.name)
        digest = snapshot(path, private / path.name)
        snapshot(path.parent / "args.txt", private / "args.txt")
        values = {}
        for i, line in enumerate(path.read_text().splitlines(), 1):
            if line.startswith("Eval "):
                label, value = line.split(": ")
                metric = label.split()[1]
                values[metric] = float(value)
                records.append([*key, metric, path.parent.name, i, line,
                                lookup[row["checkpoint_candidate"]], digest])
        check_metrics(reference.pop(key), values, key)
    if reference:
        raise ValueError("Missing reconstruction records")
    write_csv(OUT / "reconstruction.csv",
              "cars_train_pct test metric run line original_line checkpoint source_sha256", records)
    alternatives = []
    for split in ("cars", "cub"):
        folder = root / "Jaxon/2_CRNN/test_results" / split
        path, = folder.glob("2025-07-14 05-*_train_pro=0.1/test_summary.txt")
        for name in ("args.txt", "test_summary.txt"):
            snapshot(path.parent / name, Path("reconstruction", path.parent.name, name))
        alternatives.extend([f"=== {split}: {path.parent.name} ===", path.read_text().strip()])
    (OUT / "alternate_crnn.txt").write_text("\n".join(alternatives) + "\n")


def stage_history(root):
    folder = root / "MLUCS/224x224/plot_epoch_origin_and_fixed_bboxNN"
    records = []
    for dataset in CONTEXTUAL:
        for variant in ("Origin", "Fix_Contextual_BBoxNN", "Fix_DGML_BBoxNN"):
            for epoch in range(150):
                path = folder / dataset / variant / f"epoch{epoch}" / "test_log.txt"
                digest = snapshot(path, Path("stages") / path.relative_to(folder))
                lines = path.read_text().splitlines()
                number, = [i for i, line in enumerate(lines, 1) if line.startswith("R@1:")]
                values = parse_retrieval(lines, number)
                records.append([dataset, variant, epoch, values["R@1"], number, lines[number-1], digest])
    write_csv(OUT / "stages.csv", "dataset variant epoch R1_pct line original_line source_sha256", records)


def motivation(root):
    ppt = root / "Jaxon/9_BBoxNN/9_BBoxNN.pptx"
    snapshot(ppt, ppt.name)
    records = []
    with ZipFile(ppt) as slides:
        for name, slide in [("Original", 13), ("Crop", 14), ("Padding", 17), ("Disturb", 15)]:
            xml = ElementTree.fromstring(slides.read(f"ppt/slides/slide{slide}.xml"))
            text = " ".join(t.text or "" for t in xml.findall(".//{*}t"))
            score = re.search(r"e_recall@1':\s*np.float64\(([\d.]+)\)", text)[1]
            records.append([name, slide, score, 100 * float(score)])
    write_csv(OUT / "motivation.csv", "condition slide raw_recall R1_pct", records)


def sensitivity(root):
    folder = root / "MLUCS/224x224"
    plot = folder / "plot_hyperparameter/plot_hyperparameter.py"
    snapshot(plot, plot.name)
    params = {node.targets[0].id: ast.literal_eval(node.value)
              for node in ast.parse(plot.read_bytes()).body
              if isinstance(node, ast.Assign) and isinstance(node.value, ast.List)}
    slides = root / "MLUCS/MLUCS.pptx"
    snapshot(slides, slides.name)
    records = []
    for dataset, parameter, page in (("cub", "batch", 7), ("cars", "batch", 8),
                                     ("cub", "lr", 11), ("cars", "lr", 12)):
        with ZipFile(slides) as z:
            xml = ElementTree.fromstring(z.read(f"ppt/slides/slide{page}.xml"))
        text = "".join(t.text or "" for t in xml.findall(".//{*}t")).replace(" ", "")
        axis = params["batch_sizes" if parameter == "batch" else "learning_rates"]
        for x, y in zip(axis, params[dataset + "_" + parameter], strict=True):
            if f"{y:.2f}" not in text:
                raise ValueError(f"Check MLUCS slide {page}: {y}")
            entry = [dataset, parameter, x if parameter == "batch" else f"{x / 100000:g}", y, page]
            if dataset == "cub":
                run = re.search(r"2025-\d\d-\d\d-\d\d-\d\d-\d\d", text.split(f"{y:.2f}", 1)[1])
                records.append(entry + [run[0] if run else "", "", "", "slide only"])
                continue
            if (parameter, x) in (("batch", 64), ("lr", 8)):
                directory = root / "MLUCS/bboxNN_results/cars" / CONTEXTUAL["cars"][1]
            else:
                pattern = f"batch_size/*batch_size {x}" if parameter == "batch" else f"*lr {x}e-05"
                directory, = (folder / "bboxNN_results/cars").glob(pattern)
            for name in ("args.txt", "train_log.txt", "test_log.txt"):
                snapshot(directory / name, Path("sensitivity", directory.name, name))
            lines = (directory / "test_log.txt").read_text().splitlines()
            number = lines.index("best_R1:") + 2
            score = parse_retrieval(lines, number)["R@1"]
            if abs(score - y) > 0.01:
                raise ValueError(directory.name)
            records.append(entry + [directory.name, number, lines[number-1], "slide and log"])
    write_csv(OUT / "sensitivity.csv", "dataset parameter value plot_R1_pct slide run line original_line evidence",
              records)


def archive_plots(root):
    directory = OUT / "plots"
    directory.mkdir(exist_ok=True)
    lines = ["# Original figures", "", "## Manuscript", "",
             "[Stage data](../stages.csv) | [Sensitivity data](../sensitivity.csv)", ""]
    records = []

    def include(path, subdir, run):
        relative = subdir / path.name
        digest = snapshot(path, Path("plots") / relative)
        target = directory / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())
        records.append([relative.as_posix(), run, digest])
        return relative.as_posix().replace(" ", "%20")

    figures = root / "Tem_experiment/ICME2025_extend_to_PR2026_DML-OL/figures"
    for section in ("Different_Epoch", "hyperparameter"):
        for path in sorted((figures / section).glob("*.png")):
            link = include(path, Path("paper", section), "manuscript")
            lines.append(f"![{path.stem}]({link})")
    if len(records) != 7:
        raise ValueError("Expected seven manuscript plots")

    lines.extend(["", "## Training runs", "",
                  "Original curves for the associated logs. See [training.csv](../training.csv) "
                  "for checkpoint associations. No curves were reconstructed.", "",
                  "| Run | Training loss | Test recall |", "|---|---|---|"])
    weights = {r["sha256"]: r for r in read_csv(PRIVATE / "weights.csv")}
    for row in read_csv(OUT / "training.csv"):
        rel = Path(row["checkpoint"])
        source = root / weights[row["source_sha256"]]["path"]
        folder, _ = training_dir(root, rel, source)
        if rel.parts[0] == "crnn" or (rel.stem == "dgml" and rel.parts[0] == "localization"):
            continue
        if rel.stem == "contextual":
            loss, recall = folder / "Loss_vs_Epoch.png", folder / "R1_vs_Epoch.png"
        else:
            graphs = folder / "Progression_Plots"
            loss = graphs / "Graph_Train_loss.svg"
            recall, = graphs.glob("Graph_Test_*e_recall.svg")
        links = [include(p, rel.with_suffix(""), row["run"]) for p in (loss, recall)]
        lines.append(f"| [{rel.with_suffix('')}](../{row['record']}) | [Loss]({links[0]}) "
                     f"| [Recall]({links[1]}) |")
    write_csv(directory / "manifest.csv", "file run sha256", records)
    (directory / "README.md").write_text("\n".join(lines) + "\n")


def make_index(entries):
    scores = {(r["dataset"], r["method"], r["protocol"]): r
              for r in read_csv(REFERENCE / "validation.csv") if r["metric"] == "R@1"}
    lines = ["# Archived runs", "",
             "[Original PNG and SVG plots](plots/README.md)", "",
             "Each link in the last two columns opens the corresponding training record, not a weight file.",
             "For raw evaluation excerpts use [evaluation.csv](evaluation.csv) in the same row order.",
             "The line column counts from 1 in the original source, including any CSV header.",
             "See [protocol and checkpoint caveats](../README.md) before comparing results.", "",
             "[Training inventory](training.csv) | [CRNN evaluation](reconstruction.csv) | "
             "[Motivation](motivation.csv) | [Stage curves](stages.csv) | [Sensitivity](sensitivity.csv)",
             "", "## Retrieval", "",
             "| Dataset | Method | Protocol | Paper R@1 | Log R@1 | Rerun R@1 | Retriever | Locator |",
             "|---|---|---|---:|---:|---:|---|---|"]
    for entry in entries:
        dataset, method, mode = entry[:3]
        score = scores[dataset, method, mode]
        links = []
        for path in entry[8:10]:
            links.append(f"[{Path(path).stem}]({Path(path).with_suffix('.txt')})" if path else "-")
        lines.append(f"| {dataset} | {method} | {mode} | {score['paper']} | {float(score['log']):.4f} "
                     f"| {float(score['measured']):.4f} | {links[0]} | {links[1]} |")
    lines.extend(["", "## CRNN training", ""])
    for r in read_csv(OUT / "training.csv"):
        if r["checkpoint"].startswith("crnn/"):
            lines.append(f"- [{r['checkpoint']}]({r['record']}) ({r['run']})")
    (OUT / "README.md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Original experiment directory (read-only)")
    args = parser.parse_args()
    lookup = training(args.root)
    entries = retrieval(args.root, lookup)
    reconstruction(args.root, lookup)
    stage_history(args.root)
    motivation(args.root)
    sensitivity(args.root)
    archive_plots(args.root)
    make_index(entries)
    print(f"Verified {len(entries)} retrieval runs and nine reconstruction runs.")


if __name__ == "__main__":
    main()
