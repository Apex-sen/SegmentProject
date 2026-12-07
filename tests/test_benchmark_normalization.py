import unittest
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from torch import nn

from ctta.model import image_tensor
from fundus_benchmark.reproduce_vptta_prostate import PROSTATE
from fundus_benchmark.reproduce_vptta_rim import (FUNDUS, Example, SourceAugmentation, evaluate, normalize_batch,
                                                 save_source_checkpoint, verify_checkpoint_normalization)


class BenchmarkNormalizationTests(unittest.TestCase):
    def test_minmax_uses_a_separate_range_for_each_image(self):
        images = np.array([[[[10]], [[20]], [[30]]], [[[40]], [[40]], [[40]]]], dtype=np.float32)
        expected = np.array([[[[0]], [[0.5]], [[1]]], [[[0]], [[0]], [[0]]]], dtype=np.float32)
        np.testing.assert_array_equal(normalize_batch(images), expected)

    def test_source_and_target_use_the_same_selected_transform(self):
        rgb = np.array([[[30, 60, 120], [80, 160, 240]]], dtype=np.uint8)
        pixels = rgb.transpose(2, 0, 1).astype(np.float32)
        mask = np.zeros((1, 1, 2), dtype=np.uint8)
        samples = [(pixels, mask, "ORIGA", "sample")]
        benchmark = replace(FUNDUS, dataset=lambda rows, official: rows)

        with TemporaryDirectory() as folder:
            for mode in ("minmax", "imagenet"):
                with self.subTest(mode=mode):
                    collate = SourceAugmentation(image_normalization=mode)
                    collate.augment = lambda **data: data
                    source_images, _ = collate(samples)
                    expected = image_tensor(rgb, mode).unsqueeze(0)
                    torch.testing.assert_close(source_images, expected)

                    model = nn.Conv2d(3, 2, 1)
                    with patch.object(model, "forward", wraps=model.forward) as forward:
                        args = SimpleNamespace(workers=0, image_normalization=mode)
                        evaluate(model, {"ORIGA": samples}, True, args, torch.device("cpu"),
                                 Path(folder), benchmark=benchmark)
                    torch.testing.assert_close(forward.call_args.args[0], expected)

    def test_checkpoint_keeps_its_mode_in_the_raw_state_dict(self):
        model = nn.Conv2d(3, 1, 1)
        buffer = BytesIO()
        save_source_checkpoint(model, buffer, "imagenet")
        buffer.seek(0)
        state = torch.load(buffer, weights_only=True)

        self.assertEqual(set(state), set(model.state_dict()))
        model.load_state_dict(state, strict=True)
        verify_checkpoint_normalization(state, "imagenet")
        with self.assertRaisesRegex(ValueError, "evaluation requested 'minmax'"):
            verify_checkpoint_normalization(state, "minmax")

        legacy = dict(model.state_dict())
        verify_checkpoint_normalization(legacy, "minmax")
        with self.assertRaisesRegex(ValueError, "evaluation requested 'imagenet'"):
            verify_checkpoint_normalization(legacy, "imagenet")

    def test_imagenet_uses_a_fixed_scale_for_16_bit_prostate_images(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            pixels = np.full((2, 2), 32768, dtype=np.uint16)
            Image.fromarray(pixels).save(path / "image.png")
            Image.new("L", (2, 2), 255).save(path / "mask.png")
            examples = [Example("UCL", "sample", path / "image.png", path / "mask.png")]

            with patch("fundus_benchmark.reproduce_vptta_rim.SIZE", 2):
                legacy, *_ = PROSTATE.make_dataset(examples, True, "minmax")[0]
                scaled, *_ = PROSTATE.make_dataset(examples, True, "imagenet")[0]

        np.testing.assert_array_equal(legacy, np.full((3, 2, 2), 32768, dtype=np.float32))
        np.testing.assert_allclose(scaled, legacy * (255 / 65535))


if __name__ == "__main__":
    unittest.main()
