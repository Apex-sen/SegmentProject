"""Four-domain polyp benchmark using the same training and adaptation protocol as RIM."""

import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from torch import nn
from torch.nn import functional as F
from torch.utils.data import Dataset

from ctta.data import IMAGE_EXTENSIONS, index_domain_files, load_mask
from fundus_benchmark import reproduce_vptta_rim as shared
from fundus_benchmark.polyp_networks.pranet import PraNet


DOMAIN_KEYS = dict(A="BKAI", B="CVC-ClinicDB", C="ETIS-LaribPolypDB", D="Kvasir-SEG")
DOMAIN_COUNTS = dict(zip(DOMAIN_KEYS.values(), (1000, 612, 196, 1000)))
MODEL_NAMES = ("resunet34", "pranet", "segformer_b0")
LOCAL_PATHS = {
    "BKAI": ("BKAI-IGH-NeoPolyp-Small/train/train", "BKAI-IGH-NeoPolyp-Small/train_gt/train_gt"),
    "CVC-ClinicDB": ("CVC-ClinicDB/PNG/Original", "CVC-ClinicDB/PNG/Ground Truth"),
    "ETIS-LaribPolypDB": ("ETIS-LaribPolypDB/images", "ETIS-LaribPolypDB/masks"),
    "Kvasir-SEG": ("kvasir-seg/images", "kvasir-seg/masks"),
}


def load_cohorts(args):
    root = (args.official_data_root or args.local_data_root).resolve()
    cohorts = {}
    for domain in DOMAIN_KEYS.values():
        if args.official_data_root is not None:
            examples = []
            for split in ("train", "test"):
                for row in shared.read_csv(root / f"{domain}_{split}.csv"):
                    image, mask = root / row["image"], root / row["mask"]
                    examples.append(shared.Example(domain, image.stem, image, mask, row.get("patient_id")))
        else:
            image_dir, mask_dir = LOCAL_PATHS[domain]
            images = index_domain_files(root, image_dir, IMAGE_EXTENSIONS)
            masks = index_domain_files(root, mask_dir, IMAGE_EXTENSIONS)
            if images.keys() != masks.keys():
                missing = sorted(images.keys() - masks.keys())[:5]
                extra = sorted(masks.keys() - images.keys())[:5]
                raise ValueError(f"{domain}: missing masks={missing}, unmatched masks={extra}.")
            examples = [shared.Example(domain, image.stem, image, masks[key]) for key, image in images.items()]

        # A canonical order holds the test stream constant across both dataset versions.
        cohorts[domain] = sorted(examples, key=lambda example: example.sample_id.casefold())
    return shared.validate_cohorts(cohorts, DOMAIN_COUNTS)


class PolypDataset(Dataset):
    def __init__(self, rows, official):
        self.rows = rows
        self.official = official

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        size = shared.SIZE
        with Image.open(row.image) as original:
            image = ImageOps.exif_transpose(original).convert("RGB")
            geometry = (image.size, size, size, 0, 0)
            pixels = np.asarray(image.resize((size, size), Image.Resampling.BICUBIC),
                                dtype=np.float32).transpose(2, 0, 1)
        encoding = "binary_red_green" if row.domain == "BKAI" and not self.official else "binary_gray"
        labels = load_mask(row.mask, size, geometry, encoding=encoding)
        return pixels, labels[None], row.domain, row.sample_id


class SegFormerB0(nn.Module):
    encoder_path = "network.encoder"
    checkpoint_name = "SegFormer-B0"

    def __init__(self):
        super().__init__()
        from segmentation_models_pytorch import Segformer

        self.network = Segformer(encoder_name="mit_b0", encoder_weights=None, classes=1)

    def forward(self, image, *, return_features=False):
        output_size = image.shape[-2:]
        features = self.network.decoder(self.network.encoder(image))
        logits = self.network.segmentation_head(features)
        if logits.shape[-2:] != output_size:
            logits = F.interpolate(logits, size=output_size, mode="bilinear", align_corners=False)
        if return_features:
            features = F.interpolate(features, size=output_size, mode="bilinear", align_corners=False)
            return logits, features
        return logits


def build_polyp_model(name):
    models = {"resunet34": lambda: shared.VPTTAResUNet34(1), "pranet": PraNet, "segformer_b0": SegFormerB0}
    return models[name]()


POLYP = shared.Benchmark("polyp", DOMAIN_KEYS, PolypDataset, shared.foreground_targets,
                        (("mean_dice", "DSC"),), "local_polyp_data", source_augmentation="paired",
                        model_factory=build_polyp_model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--official-data-root", type=Path, help="VPTTA Polyp data with the authors' CSV files.")
    data.add_argument("--local-data-root", type=Path, help="Local PolypData directory with all four datasets.")
    parser.add_argument("--model", choices=MODEL_NAMES, default="resunet34", help="Source segmentation architecture.")
    parser.add_argument("--vptta-encoder-only", action="store_true",
                        help="Use encoder BN alignment and the original polyp prompt learning rate.")
    parser.add_argument("--source-augmentation", choices=("paired", "legacy"), default=POLYP.source_augmentation,
                        help="Joint image/mask geometry (paired, default) or the historical training control (legacy).")
    shared.add_experiment_arguments(parser, DOMAIN_KEYS, shared.ROOT / "runs/vptta_polyp")
    shared.run_benchmark(parser, POLYP, load_cohorts)


if __name__ == "__main__":
    main()
