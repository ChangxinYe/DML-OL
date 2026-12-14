from argparse import Namespace
from pathlib import Path
import tempfile
import unittest

import torch

from evaluation.checkpoints import load_baseline
from train import BaselineEmbedding
from training import defaults


class BaselineTests(unittest.TestCase):
    def test_dataset_specific_settings(self):
        for dataset, epochs, decay, diversity in [
                ("cub", 100, 0.003, 0.02), ("cars", 200, 0.002, 0.01),
                ("inshop", 150, 0.0003, 0.03)]:
            cfg = defaults("dgml", dataset, baseline=True)
            self.assertEqual((cfg["epochs"], cfg["decay"], cfg["diversity_weight"]),
                             (epochs, decay, diversity))
        self.assertEqual(defaults("contextual", "cub", baseline=True)["min_scale"], 0.16)
        self.assertEqual(defaults("contextual", "cars", baseline=True)["min_scale"], 0.12)
        self.assertEqual(defaults("multisimilarity", "inshop", baseline=True)["lr"], 5e-6)
        self.assertEqual(defaults("multisimilarity", "inshop")["lr"], 1e-5)

    def test_checkpoint_rejects_incompatible_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "baseline.pt"
            torch.save(dict(method="dgml", dataset="cars", cars_split="historical"), path)
            for dataset, method in [("cub", "dgml"), ("cars", "margin"), ("cars", "dgml")]:
                with self.assertRaises(ValueError):
                    load_baseline(path, dataset, method, "standard")

    @torch.no_grad()
    def test_contextual_round_trip(self):
        model = BaselineEmbedding("contextual", weights=None)
        self.assertFalse(model.retrieval.bn1.training)
        self.assertFalse(model.retrieval.bn1.weight.requires_grad)
        args = Namespace(dataset="cub", cars_split="standard", max_batches=1)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "baseline.pt"
            torch.save(model.checkpoint(args, 3), path)
            restored, state = load_baseline(path, "cub", "contextual", "standard")
            self.assertTrue(state["smoke"])
            self.assertEqual(state["epoch"], 3)
            torch.testing.assert_close(state["projector"]["weight"], model.projector.weight)
            images = torch.randn(2, 3, 64, 64)
            torch.testing.assert_close(restored(images), model.retrieval(images))
