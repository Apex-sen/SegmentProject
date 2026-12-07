import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from torch import nn

from fundus_benchmark import reproduce_vptta_rim as benchmark


class BenchmarkCheckpointSelectionTests(unittest.TestCase):
    def test_evaluation_loads_the_earlier_best_checkpoint(self):
        def dataset(examples, official):
            image = np.linspace(0, 255, 3 * 8 * 8, dtype=np.float32).reshape(3, 8, 8)
            label = np.full((1, 8, 8), 2, dtype=np.uint8)
            return [(image, label, example.domain, example.sample_id) for example in examples]

        def check_evaluation_weights(model, cohorts, official, args, device, output, **kwargs):
            best = torch.load(output / "best-Res_Unet.pth", map_location="cpu", weights_only=True)
            last = torch.load(output / "last-Res_Unet.pth", map_location="cpu", weights_only=True)
            self.assertEqual(best._metadata[""]["epoch"], 1)
            self.assertEqual(last._metadata[""]["epoch"], 2)
            self.assertFalse(torch.equal(best["bias"], last["bias"]))
            torch.testing.assert_close(model.state_dict()["bias"], best["bias"])
            return evaluate(model, cohorts, official, args, device, output, **kwargs)

        evaluate = benchmark.evaluate_methods
        fundus = replace(benchmark.FUNDUS, dataset=dataset)
        data_path = Path("sample.png")
        cohort = {
            "RIM-ONE-r3": [benchmark.Example("RIM-ONE-r3", f"sample-{i}", data_path, data_path, patient)
                           for i, patient in enumerate(("case-a", "case-a", "case-b", "case-b"))],
            "ORIGA": [benchmark.Example("ORIGA", "target", data_path, data_path)],
        }
        args = SimpleNamespace(official_data_root=Path.cwd(), targets=["C"], max_target_samples=None,
                               validation_fraction=0.5, seed=42, checkpoint=None, backbone_weights=None,
                               epochs=2, workers=0, cpu_threads=1, methods=["source_only"])
        with TemporaryDirectory() as folder:
            output = Path(folder) / "run"
            with patch.object(benchmark, "SIZE", 8), \
                    patch.object(benchmark, "VPTTAResUNet34", side_effect=lambda channels: nn.Conv2d(3, channels, 1)), \
                    patch.object(benchmark, "validate_source", side_effect=[90.0, 80.0]), \
                    patch.object(benchmark, "evaluate_methods", side_effect=check_evaluation_weights):
                benchmark.run_source("A", cohort, args, torch.device("cpu"), output, benchmark=fundus)

            split = benchmark.read_csv(output / "source_split.csv")
            train = {row["patient_id"] for row in split if row["split"] == "train"}
            validation = {row["patient_id"] for row in split if row["split"] == "val"}
            self.assertEqual(len(split), 4)
            self.assertEqual(len(train), 1)
            self.assertEqual(len(validation), 1)
            self.assertTrue(train.isdisjoint(validation))
            provenance = json.loads((output / "provenance.json").read_text(encoding="utf-8"))
            self.assertEqual(provenance["checkpoint_epoch"], 1)
            self.assertEqual(provenance["checkpoint_val_mean_dice"], 90.0)
            self.assertEqual(provenance["evaluated_checkpoint_sha256"], benchmark.sha256(output / "best-Res_Unet.pth"))
