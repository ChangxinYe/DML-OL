"""Verify the public record extracts without checkpoints or private archive access."""
import json
import unittest

from scripts.archive_records import OUT, REFERENCE, check_metrics, parse_retrieval, read_csv


class HistoryTests(unittest.TestCase):
    def test_training_records(self):
        weights = json.loads((REFERENCE / "checkpoints.json").read_text())
        for row in read_csv(OUT / "training.csv"):
            info = weights.pop(row["checkpoint"])
            self.assertEqual(info["source_sha256"], row["source_sha256"])
            text = (OUT / row["record"]).read_text()
            self.assertIn("Run: " + row["run"], text)
            self.assertNotRegex(text, r"/(home|data|mnt|root)/")
        self.assertFalse(weights)

    def test_original_scores(self):
        expected = {}
        for row in read_csv(REFERENCE / "retrieval.csv"):
            key = row["dataset"], row["method"], row["protocol"]
            expected.setdefault(key, {})[row["metric"]] = row["log"]
        reruns = read_csv(REFERENCE / "validation.csv")
        self.assertEqual(len(reruns), 406)
        for row in reruns:
            key = row["dataset"], row["method"], row["protocol"]
            self.assertEqual(float(expected[key][row["metric"]]), float(row["log"]))
        for row in read_csv(OUT / "evaluation.csv"):
            key = row["dataset"], row["method"], row["protocol"]
            labels = (1, 10, 20, 40) if key[0] == "inshop" else (1, 2, 4, 8)
            header = ",".join(f"e_recall@{k}" for k in labels) if row["source"].endswith(".csv") else ""
            values = parse_retrieval([header, row["original_line"]], 2, row["mAP_1000_line"])
            check_metrics(expected.pop(key), values, key)
        self.assertFalse(expected)

    def test_reconstruction(self):
        expected = {(r["cars_train_pct"], r["test"], r["metric"]): float(r["log"])
                    for r in read_csv(REFERENCE / "reconstruction.csv")}
        self.assertEqual(len(expected), 36)
        for row in read_csv(OUT / "reconstruction.csv"):
            key = row["cars_train_pct"], row["test"], row["metric"]
            self.assertEqual(expected.pop(key), float(row["original_line"].split(": ")[1]))
        self.assertFalse(expected)

    def test_figures(self):
        stages = read_csv(OUT / "stages.csv")
        self.assertEqual(len({(r["dataset"], r["variant"], r["epoch"]) for r in stages}), 1350)
        for r in stages:
            self.assertEqual(float(r["R1_pct"]), parse_retrieval([r["original_line"]], 1)["R@1"])
        self.assertEqual(len(read_csv(OUT / "motivation.csv")), 4)
        sensitivity = read_csv(OUT / "sensitivity.csv")
        self.assertEqual(len(sensitivity), 20)
        for r in sensitivity:
            if r["original_line"]:
                score = parse_retrieval([r["original_line"]], 1)["R@1"]
                self.assertAlmostEqual(score, float(r["plot_R1_pct"]), delta=0.01)
            else:
                self.assertEqual(r["evidence"], "slide only")
