from argparse import Namespace
import csv
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch

from training import fit


class TinyModel(torch.nn.Linear):
    def checkpoint(self, args, epoch):
        return self.state_dict()


class TrainingTests(unittest.TestCase):
    def test_scheduler_tracks_successful_updates(self):
        for overflow in (True, False):
            with self.subTest(overflow=overflow), tempfile.TemporaryDirectory() as tmp:
                model = TinyModel(2, 2)
                optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
                scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 1, gamma=0.5)
                scaler = unittest.mock.Mock()
                scaler.scale.side_effect = lambda loss: loss
                scaler.get_scale.side_effect = [8., 4.] if overflow else [8., 8.]
                scaler.step.side_effect = (lambda opt: None) if overflow else lambda opt: opt.step()
                args = Namespace(data_root=Path(tmp), dataset="cub", method="margin",
                                 cars_split="standard", batch_size=4, min_scale=0.08,
                                 workers=0, max_batches=1, device="cpu", epochs=1,
                                 baseline_training=True, output_dir=Path(tmp), save_every=0)
                batch = [(torch.ones(4, 2), torch.tensor([0, 0, 1, 1]))]
                with patch("training.train_samples", return_value=[(i, i // 2) for i in range(4)]), \
                        patch("training.DataLoader", return_value=batch), \
                        patch("training.training_setup", return_value=(
                            torch.nn.CrossEntropyLoss(), optimizer, scheduler)), \
                        patch("training.torch.amp.GradScaler", return_value=scaler):
                    out = fit(args, model)
                with (out / "loss.csv").open() as file:
                    row = next(csv.DictReader(file))
                self.assertEqual(int(row["updates"]), int(not overflow))
                self.assertEqual(optimizer.param_groups[0]["lr"], 0.1 if overflow else 0.05)
