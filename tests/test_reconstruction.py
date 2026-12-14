import contextlib
import csv
import io
import unittest

import torch

from data_loaders.reconstruction import BOXES, crop_batch, split_paths
from paths import REFERENCE
from reconstruct import parse_args


class ReconstructionTests(unittest.TestCase):
    def test_nested_cars_splits(self):
        paths = range(16185)
        previous = set()
        for percent, count in [(1, 161), (10, 1618), (30, 4855)]:
            train, test = split_paths(paths, percent, 1)
            self.assertEqual(len(train), count)
            self.assertTrue(previous.issubset(train))
            self.assertFalse(set(train).intersection(test))
            self.assertEqual(set(train).union(test), set(paths))
            previous = set(train)

    def test_reject_overlapping_splits(self):
        for options in (["--train-pct", "30", "--test-pct", "90"], ["--seed", "2"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(["eval", "cars", *options])

    def test_crop_order(self):
        images = torch.arange(224.).expand(2, 3, 224, 224).clone()
        images[1] += 1
        inputs, boxes, targets = crop_batch(images)
        self.assertEqual(len(BOXES), 12)
        self.assertEqual(boxes[1].tolist(), [5, 5, 100, 150])
        self.assertEqual(inputs.shape, targets.shape)
        self.assertEqual(targets.shape, (24, 3, 224, 224))
        self.assertEqual(targets[1, 0, 0, -1].item(), 104)
        self.assertEqual(targets[13, 0, 0, -1].item(), 105)

    def test_validation_coverage(self):
        with (REFERENCE / "reconstruction.csv").open() as file:
            expected = list(csv.DictReader(file))
        with (REFERENCE / "reconstruction_validation.csv").open() as file:
            measured = list(csv.DictReader(file))
        self.assertEqual(len(measured), 36)
        self.assertEqual([{key: row[key] for key in expected[0]} for row in measured], expected)
