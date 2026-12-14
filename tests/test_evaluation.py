import csv
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from dml_ol.bboxnn import AxisHead, crop_images
from dml_ol.crnn import CRNN
from evaluation.checkpoints import load_model
from evaluation.metrics import retrieval_metrics
from paths import REFERENCE
from scripts.checkpoints import RELEASE_URL, asset_name, ensure


class EvaluationTests(unittest.TestCase):
    def test_query_and_gallery_are_distinct(self):
        q = torch.eye(2)
        labels = torch.tensor([0, 1])
        metrics = retrieval_metrics(q, labels, "margin", q.flip(0), labels.flip(0))
        self.assertEqual(metrics["R@1"], 100)
        self.assertNotIn("mAP", metrics)

    def test_ap_conventions_and_self_exclusion(self):
        features = torch.eye(2).repeat_interleave(2, dim=0)
        labels = torch.tensor([0, 0, 1, 1])
        for method, expected in (("contextual", 100), ("margin", 50), ("dgml", 50)):
            scores = retrieval_metrics(features, labels, method)
            self.assertEqual(scores["mAP"], expected)
        unique = retrieval_metrics(torch.eye(2), torch.arange(2), "margin")
        self.assertEqual(unique["R@1"], 0)

    def test_single_image(self):
        head = AxisHead(True).eval()
        start, extent = head(torch.zeros(1, 1024, 14, 14))
        self.assertEqual(start.shape, (1,))
        self.assertEqual(extent.shape, (1,))
        image = torch.ones(1, 3, 224, 224)
        crop = crop_images(image, torch.tensor([[13.99, 0., 1., 14.]]))
        torch.testing.assert_close(crop, image)

    def test_crnn_gradient(self):
        model = CRNN()
        with torch.no_grad():
            model.delta_h_layer.weight.fill_(1.)
            model.delta_h_layer.bias.zero_()
        image = torch.arange(16.).view(1, 1, 4, 4)
        box = torch.tensor([[0.25, 0.25, 2., 2.]], requires_grad=True)
        result = model(image, box)
        self.assertAlmostEqual(result[0, 0, 0, 0].item(), 1.25, places=5)
        result.sum().backward()
        self.assertTrue((box.grad > 0).all())

    def test_reference_inventory(self):
        manifest = json.loads((REFERENCE / "checkpoints.json").read_text())
        self.assertEqual(len(manifest), 63)
        with (REFERENCE / "retrieval.csv").open() as file:
            groups = {(r["dataset"], r["method"], r["protocol"]) for r in csv.DictReader(file)}
        self.assertEqual(len(groups), 87)

    def test_download_verification(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rel = Path("baselines/cub/margin.pt")
            src = root / asset_name(rel)
            src.write_bytes(b"123")
            info = {"bytes": 3, "sha256": hashlib.sha256(b"123").hexdigest()}
            ensure(root, rel, info, root.as_uri())
            self.assertEqual((root / rel).read_bytes(), b"123")
            src.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                ensure(root / "other", rel, info, root.as_uri())
            self.assertFalse((root / "other" / rel).exists())

    @patch("scripts.checkpoints.urlopen")
    def test_checkpoint_download_is_opt_in(self, fetch):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rel = Path("baselines/cub/margin.pt")
            with self.assertRaisesRegex(FileNotFoundError, "--download"):
                load_model(root, rel, "cpu")
            fetch.assert_not_called()
            fetch.side_effect = OSError("offline")
            with self.assertRaisesRegex(OSError, "offline"):
                load_model(root, rel, "cpu", download=True)
            fetch.assert_called_once_with(f"{RELEASE_URL}/baselines-cub-margin.pt", timeout=60)
            self.assertFalse((root / rel).exists())
            (root / rel).write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                load_model(root, rel, "cpu", download=True)
            self.assertEqual(fetch.call_count, 1)
            self.assertEqual((root / rel).read_bytes(), b"corrupt")
