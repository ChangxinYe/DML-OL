from argparse import Namespace
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from baselines.contextual.loss import HybridLoss
from baselines.contextual.sampler import BalancedBatches
from baselines.dgml.loss import GroupLoss, diversity
from baselines.losses import METHODS, MetricLoss, mine_pairs
from baselines.retrieval import retrieval_model
from data_loaders.retrieval import ClassPairs, test_samples as retrieval_splits, train_samples
from dml_ol.crnn import CRNN
from dml_ol.joint import JointEmbedding
from evaluation.checkpoints import load_locator
from scripts.checkpoints import training_initializer, training_manifest, training_path
from training import defaults


class LocatorTests(unittest.TestCase):
    def test_locator_checkpoint_round_trip_and_legacy(self):
        model = JointEmbedding(CRNN(), pretrained=False, method="margin")
        args = Namespace(dataset="cars", method="margin", cars_split="historical", max_batches=0,
                         initialization_smoke=True)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "locator.pt"
            torch.save(model.checkpoint(args, 2), path)
            restored, metadata = load_locator(path, "cars", "margin", "historical")
            self.assertTrue(metadata["smoke"])
            self.assertEqual(metadata["epoch"], 2)
            for key, value in model.locator.state_dict().items():
                torch.testing.assert_close(restored.state_dict()[key], value)
            for dataset, method, split in [("cub", "margin", "standard"),
                                            ("cars", "contextual", "historical"),
                                            ("cars", "margin", "standard")]:
                with self.assertRaises(ValueError):
                    load_locator(path, dataset, method, split)
            torch.save(model.locator.state_dict(), path)
            _, metadata = load_locator(path, "cars", "margin", "historical")
            self.assertEqual(metadata, {})

    def test_training_initializers(self):
        files = training_manifest()
        self.assertEqual(len(files), 4)
        for dataset in ("cub", "cars", "inshop"):
            path = training_path(dataset, "contextual")
            self.assertEqual(path.as_posix(), f"projectors/{dataset}.pt")
            self.assertIn(path.as_posix(), files)
        self.assertIsNone(training_path("cars", "dgml"))
        self.assertIsNone(training_path("cub", "margin"))
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(FileNotFoundError):
                training_initializer(root, "cub", "dgml", False)
            path = root / "initialization/cub-dgml.pt"
            path.parent.mkdir()
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                training_initializer(root, "cub", "dgml", True)
            self.assertEqual(path.read_bytes(), b"bad")

    def test_method_defaults(self):
        self.assertEqual(defaults("dgml", "inshop")["epochs"], 300)
        self.assertEqual(defaults("dgml", "cub")["seed"], 4)
        self.assertEqual(defaults("contextual", "cars")["batch_size"], 64)
        self.assertEqual(defaults("contextual", "cub")["lr"], 1.4e-4)
        self.assertEqual(defaults("margin", "cub")["min_scale"], 0.08)

    def test_contextual_sampler(self):
        samples = [(i, i // 4) for i in range(16)]
        sampler = BalancedBatches(samples, 8)
        for indices in sampler:
            self.assertEqual(len(set(indices)), 8)
            labels = [samples[i][1] for i in indices]
            self.assertEqual(len(set(labels)), 2)
            self.assertEqual(labels.count(labels[0]), 4)
        with self.assertRaises(ValueError):
            BalancedBatches(samples, 6)
        small = [(i, i // 2) for i in range(8)]
        self.assertEqual(len(next(iter(BalancedBatches(small, 8, inshop=True)))), 8)

    def test_contextual_dense_neighborhoods(self):
        # When all four nearest neighbors tie, even the complement can be empty.
        x = torch.ones(8, 16, requires_grad=True)
        loss = HybridLoss(0.05, 0.04)(x, torch.arange(8) // 4)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_independent_dgml_groups(self):
        x = torch.randn(8, 3, 170, requires_grad=True)
        groups = F.normalize(x, dim=-1)
        objective = GroupLoss(4)
        objective(groups, torch.arange(8) // 2).backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        for margin in objective.margins:
            self.assertIsNotNone(margin.beta.grad)
        self.assertGreater(diversity(groups[:, :1].expand_as(groups)), diversity(groups))

    def test_specialized_joint_heads(self):
        for method, shape in [("dgml", (2, 3, 170)), ("contextual", (2, 2048))]:
            with self.subTest(method=method), torch.no_grad():
                model = JointEmbedding(CRNN(), method=method, retrieval=retrieval_model(method))
                output = model(torch.randn(2, 3, 224, 224))
                self.assertEqual(output.shape, shape)
                torch.testing.assert_close(output.norm(dim=-1), torch.ones(shape[:-1]))
                self.assertEqual(model.locator.backbone1[1].weight.requires_grad, method == "dgml")
                self.assertTrue(model.locator.h_nn.model[1].training)

    def test_cub_class_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cub = root / "cub200"
            cub.mkdir()
            (cub / "images.txt").write_text("1 a.jpg\n2 b.jpg\n3 c.jpg\n")
            (cub / "image_class_labels.txt").write_text("1 100\n2 1\n3 101\n")
            self.assertEqual(train_samples(root, "cub"),
                             [(cub / "images/a.jpg", 1), (cub / "images/b.jpg", 0)])
            self.assertEqual(retrieval_splits(root, "cub")["test"], [(cub / "images/c.jpg", 101)])

    def test_sampler_and_miner(self):
        samples = [(i, i // 2) for i in range(16)]
        for batch in ClassPairs(samples, 4):
            labels = torch.tensor([samples[i][1] for i in batch])
            self.assertGreaterEqual(labels.unique().numel(), 2)
            pos, neg = mine_pairs(F.normalize(torch.randn(4, 512)), labels[:, None] == labels)
            self.assertTrue((pos != torch.arange(4)).all())
            self.assertTrue((labels[pos] == labels).all())
            self.assertTrue((labels[neg] != labels).all())

    def test_objectives_have_finite_gradients(self):
        for method in METHODS:
            with self.subTest(method=method):
                x = torch.randn(8, 512, requires_grad=True)
                objective = MetricLoss(method, 4)
                loss = objective(F.normalize(x), torch.arange(4).repeat_interleave(2))
                loss.backward()
                self.assertTrue(torch.isfinite(loss))
                for param in [x, *objective.parameters()]:
                    self.assertTrue(torch.isfinite(param.grad).all())

    def test_joint_gradients_and_frozen_statistics(self):
        torch.manual_seed(1)
        crnn = CRNN()
        with torch.no_grad():
            crnn.delta_h_layer.weight.fill_(1)
            crnn.delta_h_layer.bias.zero_()
        model = JointEmbedding(crnn, pretrained=False).train()
        self.assertFalse(model.locator.backbone1[1].training)
        self.assertFalse(model.tail[0][0].bn1.training)
        self.assertTrue(model.locator.h_nn.model[1].training)
        embedding = model(torch.randn(2, 3, 224, 224))
        self.assertEqual(embedding.shape, (2, 512))
        torch.testing.assert_close(embedding.norm(dim=1), torch.ones(2))
        embedding[:, 0].sum().backward()
        for head in (model.locator.h_nn, model.locator.w_nn):
            self.assertGreater(head.model[0].weight.grad.abs().sum().item(), 0)
        self.assertTrue(all(p.grad is None and not p.requires_grad for p in crnn.parameters()))
