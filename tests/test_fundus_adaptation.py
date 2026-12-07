import random
import unittest
from copy import deepcopy
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from ctta.grata import GraTaContinual
from ctta.method_state import optimizer_digest, tensor_digest
from ctta.tact import TACT
from fundus_benchmark.reproduce_vptta_prostate import PROSTATE
from fundus_benchmark.reproduce_vptta_rim import evaluate


class FundusHead(nn.Module):
    def __init__(self, foreground_channels=2):
        super().__init__()
        self.features = nn.Conv2d(3, 2, 1, bias=False)
        self.norm = nn.BatchNorm2d(2)
        self.head = nn.Conv2d(2, foreground_channels, 1)
        with torch.no_grad():
            self.features.weight.fill_(0.3)
            self.head.weight.fill_(0.35)
            self.head.weight[0, 0] = 1e-5
            self.head.bias.copy_(torch.tensor([-0.1, 0.1])[:foreground_channels])

    def forward(self, image, *, return_features=False):
        features = self.features(image)
        logits = self.head(self.norm(features))
        return (logits, features) if return_features else logits


class FundusAdaptationTests(unittest.TestCase):
    def setUp(self):
        self.image = torch.linspace(-1, 1, 3 * 12 * 12).reshape(1, 3, 12, 12)
        self.valid = torch.ones((1, 12, 12), dtype=torch.bool)

    def test_tact_refines_only_sample_prediction(self):
        adapt = TACT(FundusHead())
        start = adapt.state_summary()
        adapt.align_domain(self.image, self.valid)
        adapt.model.eval()
        with torch.no_grad():
            persistent_prediction = adapt.model(self.image)
        model_before = tensor_digest(adapt.model.state_dict().items())
        optimizer_before = optimizer_digest(adapt.optimizer)
        refined = adapt.refine_sample(self.image, self.valid)

        self.assertFalse(torch.allclose(refined, persistent_prediction))
        self.assertEqual(tensor_digest(adapt.model.state_dict().items()), model_before)
        self.assertEqual(optimizer_digest(adapt.optimizer), optimizer_before)
        self.assertEqual(adapt.state_summary()["fixed_entries_sha256"], start["fixed_entries_sha256"])
        self.assertEqual(tensor_digest(adapt.anchor.state_dict().items()), start["anchor_sha256"])

        result = adapt(self.image.flip(-1), self.valid)
        self.assertTrue(torch.isfinite(result).all())
        adapt.verify_run(start, adapt.state_summary(), 1)

    def test_grata_uses_local_augmentation_state_and_updates_only_bn(self):
        self.addCleanup(random.setstate, random.getstate())
        self.addCleanup(np.random.set_state, np.random.get_state())
        first = GraTaContinual(FundusHead(), seed=10)
        second = GraTaContinual(deepcopy(first.model), seed=10)
        fixed_before = tensor_digest((name, value) for name, value in first.model.named_parameters()
                                     if name not in first.adapted_parameter_names)
        start = first.state_summary()

        for scale in (1, 0.5, 0.6):
            random.seed(44)
            np.random.seed(45)
            python_state = random.getstate()
            numpy_state = np.random.get_state()
            actual = first(self.image * scale, self.valid)
            self.assertEqual(random.getstate(), python_state)
            np.testing.assert_equal(np.random.get_state(), numpy_state)
            random.seed(62)
            np.random.seed(63)
            expected = second(self.image * scale, self.valid)
            torch.testing.assert_close(actual, expected)

        end = first.state_summary()
        first.verify_run(start, end, 3)
        self.assertNotEqual(start["optimizer_sha256"], end["optimizer_sha256"])
        self.assertNotEqual(start["rng_sha256"], end["rng_sha256"])
        fixed_after = tensor_digest((name, value) for name, value in first.model.named_parameters()
                                    if name not in first.adapted_parameter_names)
        self.assertEqual(fixed_after, fixed_before)

    def test_binary_tact_refines_without_changing_persistent_weights_or_optimizer(self):
        adapt = TACT(FundusHead(1), foreground_channels=1)
        adapt.align_domain(self.image, self.valid)
        before = tensor_digest(adapt.model.state_dict().items())
        optimizer_before = optimizer_digest(adapt.optimizer)
        refined = adapt.refine_sample(self.image, self.valid)
        self.assertEqual(refined.shape, (1, 1, 12, 12))
        self.assertTrue(torch.isfinite(refined).all())
        self.assertEqual(tensor_digest(adapt.model.state_dict().items()), before)
        self.assertEqual(optimizer_digest(adapt.optimizer), optimizer_before)
        self.assertEqual(len(adapt.pixel_memory), 2)
        torch.testing.assert_close(adapt.labels(torch.tensor([[[False, True]]])),
                                   torch.tensor([[0, 1]]))

    def test_tact_masks_all_three_mri_planes_equally(self):
        adapt = TACT(FundusHead(1), foreground_channels=1, replicated_grayscale=True)
        image = torch.ones_like(self.image)
        uncertainty = torch.zeros((1, 1, 12, 12))
        uncertainty[:, :, 4:8, 4:8] = 1
        uncertainty[:, :, 0:3] = 0.25
        # A nonzero lower quantile permits the uncertainty peaks to be selected.
        uncertainty.clamp_min_(0.1)
        perturbed = adapt.mask_structure(image, uncertainty)
        self.assertTrue((perturbed == 0).any())
        torch.testing.assert_close(perturbed[0, 0], perturbed[0, 1])
        torch.testing.assert_close(perturbed[0, 0], perturbed[0, 2])

    def test_grata_updates_a_single_foreground_channel(self):
        adapt = GraTaContinual(FundusHead(1))
        start = adapt.state_summary()
        logits = adapt(self.image, self.valid)
        self.assertEqual(logits.shape, (1, 1, 12, 12))
        self.assertTrue(torch.isfinite(logits).all())
        end = adapt.state_summary()
        adapt.verify_run(start, end, 1)
        self.assertNotEqual(start["optimizer_sha256"], end["optimizer_sha256"])

    def test_prostate_scoring_distinguishes_empty_targets_from_missed_foreground(self):
        model = nn.Conv2d(3, 1, 1)
        with torch.no_grad():
            model.weight.zero_()
            model.bias.fill_(-1)
        image = self.image[0]
        background = torch.zeros((1, 12, 12), dtype=torch.uint8)
        foreground = background.clone()
        foreground[0, 4:8, 4:8] = 1
        benchmark = replace(PROSTATE, dataset=lambda examples, official: examples)
        cohorts = {"BIDMC": [(image, background, "BIDMC", "empty")],
                   "BMC": [(image, foreground, "BMC", "present")]}
        with TemporaryDirectory() as folder:
            rows = evaluate(model, cohorts, True, SimpleNamespace(workers=0), torch.device("cpu"),
                            Path(folder), benchmark=benchmark)
        self.assertEqual([row["n_empty_foreground"] for row in rows], [1, 1, 2, 2])
        self.assertEqual([row["n_missed_foreground"] for row in rows], [0, 1, 1, 1])
        self.assertAlmostEqual(rows[0]["mean_dice"], 100)
        self.assertAlmostEqual(rows[1]["mean_dice"], 100e-6 / (16 + 1e-6))
