import math
import unittest

import torch

from ctta.data import IGNORE
from ctta.model import (STRUCTURES, decode_prediction, fundus_structure_targets,
                        image_dice, segmentation_loss)


class FundusSigmoidTests(unittest.TestCase):
    def test_cup_is_a_training_target_for_both_structures(self):
        labels = torch.tensor([[[0, 1, 2, IGNORE]]])
        expected = torch.tensor([[[[False, True, True, False]],
                                  [[False, False, True, False]]]])
        torch.testing.assert_close(fundus_structure_targets(labels), expected)

        logits = torch.zeros((1, 2, 1, 4), requires_grad=True)
        loss = segmentation_loss(logits, labels, output_mode="sigmoid")
        expected_dice = ((2 + 1e-6) / (3.5 + 1e-6) + (1 + 1e-6) / (2.5 + 1e-6)) / 2
        self.assertAlmostEqual(loss.item(), math.log(2) + 1 - expected_dice, places=6)
        loss.backward()
        torch.testing.assert_close(logits.grad[..., -1], torch.zeros(1, 2, 1))

    def test_scoring_thresholds_od_and_oc_independently(self):
        logits = torch.tensor([[[[-1., 0., 1., -1.]],
                                 [[0., 0., 1., -1.]]]])
        prediction = decode_prediction(logits, "sigmoid")[0]
        labels = torch.tensor([[2, 1, IGNORE, 0]])
        groups = STRUCTURES["fundus"].values()
        self.assertEqual(image_dice(prediction, labels, groups, output_mode="sigmoid"), [2 / 3, 2 / 3])
