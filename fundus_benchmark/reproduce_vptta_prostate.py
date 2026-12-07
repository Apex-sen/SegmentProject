"""Six-domain prostate MRI slice benchmark with the shared RIM training and adaptation protocol."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from fundus_benchmark import reproduce_vptta_rim as shared


DOMAIN_KEYS = dict(A="BIDMC", B="BMC", C="HK", D="I2CVB", E="RUNMC", F="UCL")
DOMAIN_COUNTS = dict(zip(DOMAIN_KEYS.values(), (261, 384, 158, 468, 421, 175)))


def load_cohorts(args):
    cohorts = {domain: [] for domain in DOMAIN_KEYS.values()}
    if args.official_data_root is not None:
        root = args.official_data_root.resolve()
        for domain, examples in cohorts.items():
            for split in ("train", "test"):
                for row in shared.read_csv(root / f"{domain}_{split}.csv"):
                    image, mask = root / row["image"], root / row["mask"]
                    # Case and slice numbers start over in each published CSV split.
                    case, _, slice_number = image.stem.rpartition("_")
                    patient_id = row.get("patient_id") or (f"{split}/{case}" if case and slice_number.isdecimal() else None)
                    examples.append(shared.Example(domain, f"{split}/{image.stem}", image, mask, patient_id))
        return shared.validate_cohorts(cohorts, DOMAIN_COUNTS)

    root = args.local_data_root.resolve()
    for row in shared.read_csv(args.local_manifest):
        domain = row["domain"]
        if domain not in cohorts:
            raise ValueError(f"Unknown prostate domain {domain} in {args.local_manifest}.")
        cohorts[domain].append(shared.Example(domain, row["sample_id"], root / row["image"], root / row["mask"],
                                               row.get("patient_id")))
    empty_domains = [domain for domain, examples in cohorts.items() if not examples]
    if empty_domains:
        raise ValueError(f"Missing prostate domains in {args.local_manifest}: {', '.join(empty_domains)}.")
    return shared.validate_cohorts(cohorts, {domain: len(examples) for domain, examples in cohorts.items()})


class ProstateDataset(Dataset):
    def __init__(self, rows, official, *, scale_for_imagenet=False):
        self.rows = rows
        self.official = official
        self.scale_for_imagenet = scale_for_imagenet

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        size = (shared.SIZE, shared.SIZE)
        with Image.open(row.image) as image, Image.open(row.mask) as mask:
            if image.size != mask.size:
                raise ValueError(f"Unaligned prostate image and mask: {row.image}, {row.mask}")

            # Keep the shared three-channel ImageNet encoder and FFT prompt.
            mode = "F" if image.mode == "I" or image.mode.startswith("I;16") else "L"
            gray = np.asarray(image.convert(mode).resize(size, Image.Resampling.BICUBIC), dtype=np.float32)
            if self.scale_for_imagenet and mode == "F":
                # Older Pillow versions may open 16-bit PNGs in mode I.
                integer_type = np.uint16 if image.mode.startswith("I;16") or image.format == "PNG" else np.int32
                gray = gray * (255 / np.iinfo(integer_type).max)
            pixels = np.repeat(gray[None], 3, axis=0)
            if self.official:
                labels = np.asarray(mask.convert("L").resize(size, Image.Resampling.NEAREST)) < 255
            else:
                labels = np.asarray(mask.resize(size, Image.Resampling.NEAREST))
                if labels.ndim != 2 or not np.isin(labels, (0, 1, 255)).all():
                    raise ValueError(f"Expected a local mask with background 0 and foreground 1 or 255: {row.mask}")
                labels = labels > 0
        return pixels, labels[None].astype(np.uint8), row.domain, row.sample_id


PROSTATE = shared.Benchmark("prostate", DOMAIN_KEYS, ProstateDataset, shared.foreground_targets,
                            (("mean_dice", "DSC"),), "local_prostate_manifest",
                            imagenet_dataset=partial(ProstateDataset, scale_for_imagenet=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--official-data-root", type=Path, help="Extracted TACT ProstateSlice directory with domain CSVs.")
    data.add_argument("--local-manifest", type=Path, help="Prepared 2D slice CSV: domain,sample_id,image,mask.")
    parser.add_argument("--local-data-root", type=Path, default=shared.ROOT / "data/ProstateData")
    shared.add_experiment_arguments(parser, DOMAIN_KEYS, shared.ROOT / "runs/vptta_prostate")
    shared.run_benchmark(parser, PROSTATE, load_cohorts)


if __name__ == "__main__":
    main()
