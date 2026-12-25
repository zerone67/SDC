# SPDX-License-Identifier: BSD-3-Clause

import json
import unittest
from pathlib import Path

import torch

from sdc.swe.__main__ import validate_cache
from sdc.weatherbench.__main__ import summarize
from sdc.weatherbench.metrics import family_acc
from sdc.weatherbench.model import SDC
from sdc.weatherbench.training import GRID, INPUT_FIELDS, build_model

ROOT = Path(__file__).resolve().parents[1]


class CalibrationTests(unittest.TestCase):
    def test_zero_start_and_gradients(self):
        torch.manual_seed(0)
        cfg = json.loads((ROOT / "configs/weatherbench.json").read_text())
        model = SDC(build_model(), cfg["current_rank"], cfg["spectral_rank"])
        model.train()
        self.assertFalse(model.base_model.training)
        self.assertFalse(any(p.requires_grad for p in model.base_model.parameters()))
        x = torch.randn(1, len(INPUT_FIELDS), *GRID)
        pred = model(x)
        torch.testing.assert_close(pred, model.base_prediction(x), rtol=0, atol=1e-5)
        pred.square().mean().backward()
        for p in (model.spectral_lora[0].up, model.current_up[0].weight):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().max().item(), 0)
        self.assertTrue(all(p.grad is None for p in model.base_model.parameters()))

    def test_weatherbench_aggregation(self):
        scores = family_acc([1, 2, 3] + [4] * 7 + [5] * 7 + [6] * 7)
        self.assertEqual(scores["Average"], 3.5)
        results = [
            {
                name: {"24": {"relative_l2": v, "acc_percent": scores}}
                for name in ("gsno", "sdc")
            }
            for v in (1, 2, 3)
        ]
        self.assertEqual(
            summarize(results, [24])[0]["relative_l2"], {"mean": 2.0, "std": 1.0}
        )

    def test_cache_manifest(self):
        from tempfile import TemporaryDirectory

        data = json.loads((ROOT / "configs/swe.json").read_text())["data"]
        protocol = dict(data)
        protocol["train_examples_per_epoch"] = protocol.pop("train_examples")
        protocol["validation_examples_per_epoch"] = protocol.pop("val_examples")
        with TemporaryDirectory() as folder:
            cache = Path(folder)
            (cache / "manifest.json").write_text(
                json.dumps({"status": "complete", "protocol": protocol})
            )
            validate_cache(cache, data)
            with self.assertRaises(ValueError):
                validate_cache(cache, dict(data, test_seed=0))
