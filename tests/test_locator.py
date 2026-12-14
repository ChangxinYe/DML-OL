from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F

from baselines.losses import METHODS, MetricLoss, mine_pairs
from data_loaders.retrieval import ClassPairs, test_samples as retrieval_splits, train_samples
from dml_ol.crnn import CRNN
from dml_ol.joint import JointEmbedding


class LocatorTests(unittest.TestCase):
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
