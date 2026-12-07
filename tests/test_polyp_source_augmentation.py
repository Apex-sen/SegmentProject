import unittest
from importlib.util import find_spec
from unittest.mock import patch

import numpy as np
import torch

from fundus_benchmark.reproduce_vptta_polyp import POLYP
from fundus_benchmark.reproduce_vptta_rim import SourceAugmentation


@unittest.skipUnless(find_spec("batchgenerators"), "Polyp training requires BatchGenerators")
class PolypSourceAugmentationTests(unittest.TestCase):
    def test_mirror_transforms_polyp_mask_in_paired_mode(self):
        mask = np.zeros((1, 24, 24), dtype=np.uint8)
        mask[0, 3:6, 5:9] = 1
        image = 255 * np.repeat(mask.astype(np.float32), 3, axis=0)
        batch = [(image, mask, "BKAI", "test-image")]
        original = torch.from_numpy(mask[None]).bool()
        flipped = original.flip((-2,))

        for mode, expected in ((POLYP.source_augmentation, flipped), ("legacy", original)):
            with self.subTest(mode=mode):
                collate = SourceAugmentation(POLYP.targets, mode=mode)
                mirror = collate.augment.transforms[1]
                mirror.axes = (0,)
                collate.augment.transforms = [mirror]

                with patch("numpy.random.uniform", return_value=0.25):
                    images, targets = collate(batch)

                torch.testing.assert_close(images[:, :1] > 0.5, flipped)
                torch.testing.assert_close(targets, expected.to(torch.float32))


if __name__ == "__main__":
    unittest.main()
