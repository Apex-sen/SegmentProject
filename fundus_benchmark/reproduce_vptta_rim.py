"""VPTTA-style five-domain fundus benchmark with continual adaptation.

Reference: https://github.com/Chen-Ziyang/VPTTA/tree/main/OPTIC
Pass the authors' CSV dataset and source checkpoint for reference inference.
For source training, use ImageNet backbone weights or explicit random initialization.
In summary.csv, image_weighted averages the OD/OC mean DSC of every test image equally.
Use --methods all to compare the project's fundus methods from the same source checkpoint.
Use --sources B C D E to run the remaining rotations after the original RIM (A) experiment.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path, PureWindowsPath
from shutil import copy2
from statistics import mean
from tempfile import mkdtemp
from time import perf_counter
from typing import Callable

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.models import resnet34

from ctta.data import split_source


ROOT = Path(__file__).resolve().parents[1]
DOMAIN_KEYS = dict(A="RIM-ONE-r3", B="REFUGE-Train", C="ORIGA", D="REFUGE-Val-Test", E="Drishti-GS")
DOMAIN_COUNTS = dict(zip(DOMAIN_KEYS.values(), (159, 400, 650, 800, 101)))
REFERENCE_CSV_NAMES = dict(zip(DOMAIN_KEYS.values(),
                               ("RIM_ONE_r3", "REFUGE", "ORIGA", "REFUGE_Valid", "Drishti_GS")))
REFERENCE_EPOCHS = 200
REFERENCE_BACKBONE_SHA256 = "333f7ec4c6338da2cbed37f1fc0445f9624f1355633fa1d7eab79a91084c6cef"
SIZE = 512
DEFAULT_IMAGE_NORMALIZATION = "minmax"
IMAGE_NORMALIZATIONS = (DEFAULT_IMAGE_NORMALIZATION, "imagenet")
IMAGENET_MEAN = np.array((0.485, 0.456, 0.406), dtype=np.float32)[None, :, None, None]
IMAGENET_STD = np.array((0.229, 0.224, 0.225), dtype=np.float32)[None, :, None, None]
AUDITED_METHODS = ("tact", "grata_continual")
METHODS = ("source_only", "empty_prediction_bn_retry", "tent_continual", "cotta", "sar", "vptta", *AUDITED_METHODS)
PREVIOUS_NEW_METHODS_OUTPUT = "tact_grata_continual"


@dataclass(frozen=True)
class Example:
    domain: str
    sample_id: str
    image: Path
    mask: Path
    patient_id: str | None = None


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    temporary = path.with_suffix(".csv.tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_provenance(path, record):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_cohorts(args):
    cohorts = {name: [] for name in REFERENCE_CSV_NAMES}
    if args.official_data_root:
        root = args.official_data_root.resolve()
        for domain, prefix in REFERENCE_CSV_NAMES.items():
            csv_names = ["REFUGE_Valid.csv"] if prefix == "REFUGE_Valid" else [
                f"{prefix}_train.csv", f"{prefix}_test.csv"]
            for name in csv_names:
                for row in read_csv(root / name):
                    image, mask = root / row["image"], root / row["mask"]
                    if mask.suffix == ".tif":
                        mask = mask.with_name(f"{mask.stem}-1.tif")
                    patient_id = row.get("patient_id")
                    if not patient_id and prefix == "RIM_ONE_r3" and image.stem.endswith(("-L", "-R")):
                        patient_id = image.stem.rsplit("-", 1)[0]
                    cohorts[domain].append(Example(domain, image.stem, image, mask, patient_id))
    else:
        root = args.local_data_root.resolve()
        for row in read_csv(args.local_manifest):
            domain = row["domain"]
            if domain not in cohorts:
                raise ValueError(f"Unknown domain for {row['sample_id']}: {domain}")
            # The original RIM manifest's split describes its first rotation only.
            # Each run assigns the training and test roles using the domain column.
            cohorts[domain].append(Example(domain, row["sample_id"], root / row["image"], root / row["mask"],
                                           row.get("patient_id")))

    return validate_cohorts(cohorts, DOMAIN_COUNTS)


def validate_cohorts(cohorts, domain_counts):
    for domain, count in domain_counts.items():
        rows = cohorts[domain]
        if len(rows) != count or len({row.sample_id.casefold() for row in rows}) != count:
            raise ValueError(f"{domain}: expected {count} unique image-mask pairs, found {len(rows)} rows.")
        for row in rows:
            if not row.image.is_file() or not row.mask.is_file():
                raise FileNotFoundError(f"Missing image or mask for {domain}/{row.sample_id}: {row.image}, {row.mask}")
    return cohorts


class FundusDataset(Dataset):
    def __init__(self, rows, official):
        self.rows = rows
        self.official = official

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        with Image.open(row.image) as image, Image.open(row.mask) as mask:
            pixels = np.asarray(image.convert("RGB").resize((SIZE, SIZE), Image.Resampling.BICUBIC),
                                dtype=np.float32).transpose(2, 0, 1)
            if self.official:
                grayscale = np.asarray(mask.convert("L").resize((SIZE, SIZE), Image.Resampling.NEAREST))
                labels = np.where(grayscale == 0, 2, grayscale < 255).astype(np.uint8)
            else:
                if image.size != (SIZE, SIZE) or mask.size != (SIZE, SIZE):
                    raise ValueError(f"Expected a prepared 512 x 512 ROI for {row.domain}/{row.sample_id}.")
                local = np.asarray(mask)
                value_by_label = (255, 128, 0) if row.domain.startswith("REFUGE-") else (0, 1, 2)
                if not set(np.unique(local)).issubset(value_by_label):
                    raise ValueError(f"Unexpected local mask values in {row.mask}.")
                labels = np.zeros(local.shape, dtype=np.uint8)
                labels[local == value_by_label[1]] = 1
                labels[local == value_by_label[2]] = 2
        return pixels, labels[None], row.domain, row.sample_id


def normalize_batch(images, image_normalization=DEFAULT_IMAGE_NORMALIZATION):
    if image_normalization == "imagenet":
        return (images.astype(np.float32, copy=False) / 255 - IMAGENET_MEAN) / IMAGENET_STD
    if image_normalization != DEFAULT_IMAGE_NORMALIZATION:
        raise ValueError(f"Unknown image normalization: {image_normalization!r}.")

    low = images.min(axis=(1, 2, 3), keepdims=True)
    high = images.max(axis=(1, 2, 3), keepdims=True)
    return (images - low) / np.maximum(high - low, 1e-6)


def structure_targets(labels):
    cup = labels[:, 0] == 2
    disc = (labels[:, 0] == 1) | cup
    return np.stack((disc, cup), axis=1).astype(np.float32)


def foreground_targets(labels):
    return labels.astype(np.float32, copy=False)


@dataclass(frozen=True)
class Benchmark:
    task: str
    domains: dict[str, str]
    dataset: type[Dataset]
    targets: Callable[[np.ndarray], np.ndarray]
    dice_columns: tuple[tuple[str, str], ...]
    local_data_mode: str
    source_augmentation: str = "legacy"
    imagenet_dataset: Callable | None = None
    model_factory: Callable[[str], nn.Module] | None = None

    def make_dataset(self, rows, official, image_normalization):
        dataset = self.imagenet_dataset if image_normalization == "imagenet" else None
        return (dataset or self.dataset)(rows, official)


FUNDUS = Benchmark("fundus", DOMAIN_KEYS, FundusDataset, structure_targets,
                   (("od_dice", "OD"), ("oc_dice", "OC")), "local_roi_manifest")


class SourceAugmentation:
    def __init__(self, targets=structure_targets, *, mode="legacy", image_normalization=DEFAULT_IMAGE_NORMALIZATION):
        from batchgenerators.transforms.abstract_transforms import Compose
        from batchgenerators.transforms.color_transforms import BrightnessMultiplicativeTransform
        from batchgenerators.transforms.noise_transforms import GaussianNoiseTransform
        from batchgenerators.transforms.spatial_transforms import MirrorTransform, SpatialTransform_2

        self.targets = targets
        self.image_normalization = image_normalization
        # BatchGenerators transforms `seg` with the image. The published OPTIC collate used `mask`.
        self.label_key = "seg" if mode == "paired" else "mask"
        rotation = (-15 * 2 * np.pi / 360, 15 * 2 * np.pi / 360)
        self.augment = Compose([
            SpatialTransform_2((SIZE, SIZE), (SIZE // 2, SIZE // 2), do_elastic_deform=True,
                               deformation_scale=(0, 0.25), do_rotation=True, angle_x=rotation, angle_y=rotation,
                               do_scale=True, scale=(0.75, 1.25), border_mode_data="constant", border_cval_data=0,
                               border_mode_seg="constant", border_cval_seg=0, order_seg=1, order_data=3,
                               random_crop=True, p_el_per_sample=0.1, p_rot_per_sample=0.1, p_scale_per_sample=0.1),
            MirrorTransform(axes=(0, 1, 2)),
            BrightnessMultiplicativeTransform((0.7, 1.5), per_channel=True, p_per_sample=0.15),
            GaussianNoiseTransform(noise_variance=(0, 0.05), p_per_sample=0.15),
        ])

    def __call__(self, batch):
        images, labels, _, _ = zip(*batch)
        augmented = self.augment(**{"data": np.stack(images), self.label_key: np.stack(labels)})
        image = torch.from_numpy(normalize_batch(augmented["data"], self.image_normalization))
        target = torch.from_numpy(self.targets(augmented[self.label_key]))
        return image, target


class DecoderBlock(nn.Module):
    def __init__(self, lower: int, skip: int):
        super().__init__()
        self.x_conv = nn.Conv2d(skip, 128, kernel_size=1)
        self.tr_conv = nn.ConvTranspose2d(lower, 128, kernel_size=2, stride=2)
        self.bn = nn.BatchNorm2d(256)

    def forward(self, lower, skip):
        return self.bn(F.relu(torch.cat((self.tr_conv(lower), self.x_conv(skip)), dim=1)))


class VPTTAResUNet34(nn.Module):
    encoder_path = "res"

    def __init__(self, out_channels=2):
        super().__init__()
        # Attribute names match the official state dictionary, including the encoder classifier.
        self.res = resnet34(weights=None)
        self.up1 = DecoderBlock(512, 256)
        self.up2 = DecoderBlock(256, 128)
        self.up3 = DecoderBlock(256, 64)
        self.up4 = DecoderBlock(256, 64)
        self.up5 = nn.ConvTranspose2d(256, 32, kernel_size=2, stride=2)
        self.bnout = nn.BatchNorm2d(32)
        self.seg_head = nn.Conv2d(32, out_channels, kernel_size=1)

    def forward(self, image, *, return_features=False):
        encoder = self.res
        stem = encoder.relu(encoder.bn1(encoder.conv1(image)))
        level1 = encoder.layer1(encoder.maxpool(stem))
        level2 = encoder.layer2(level1)
        level3 = encoder.layer3(level2)
        deepest = F.relu(encoder.layer4(level3))
        feature = self.up4(self.up3(self.up2(self.up1(deepest, level3), level2), level1), stem)
        feature = self.up5(feature)
        logits = self.seg_head(F.relu(self.bnout(feature)))
        return (logits, feature) if return_features else logits


def source_loss(logits, target):
    probabilities = logits.sigmoid()
    intersection = (probabilities * target).sum()
    dice = (2 * intersection + 1.) / (probabilities.sum() + target.sum() + 1.)
    return F.binary_cross_entropy(probabilities, target) + (1 - dice)


def save_source_checkpoint(model, path, image_normalization, **metadata):
    state = model.state_dict()
    # Keep the raw state dict loadable by existing tools and carry the mode with copied weights.
    state._metadata[""].update(image_normalization=image_normalization, **metadata)
    torch.save(state, path)


def verify_checkpoint_normalization(state, image_normalization):
    metadata = getattr(state, "_metadata", {}).get("", {})
    trained_with = metadata.get("image_normalization", DEFAULT_IMAGE_NORMALIZATION)
    if trained_with != image_normalization:
        raise ValueError(f"Source checkpoint normalization is {trained_with!r}, but evaluation requested "
                         f"{image_normalization!r}. Use a matching --image-normalization and source checkpoint.")


def segmentation_scores(logits, labels, targets):
    pred = (logits.sigmoid() >= 0.5).cpu().numpy()
    actual = targets(labels.numpy()).astype(bool)
    overlap = (pred & actual).sum(axis=(2, 3))
    predicted_pixels = pred.sum(axis=(2, 3))
    target_pixels = actual.sum(axis=(2, 3))
    dice = 100 * (2 * overlap + 1e-6) / (predicted_pixels + target_pixels + 1e-6)
    empty = predicted_pixels == 0
    return dice, empty, empty & (target_pixels > 0)


@torch.no_grad()
def validate_source(model, loader, device, image_normalization, targets):
    model.eval()
    scores = []
    for image, label, _, _ in loader:
        tensor = torch.from_numpy(normalize_batch(image.numpy(), image_normalization)).to(device)
        dice, _, _ = segmentation_scores(model(tensor), label, targets)
        scores.extend(dice.mean(axis=1))
    return float(mean(scores))


def train(model, source, args, device, output, *, targets=structure_targets, source_augmentation="legacy",
          validation=None):
    image_normalization = getattr(args, "image_normalization", DEFAULT_IMAGE_NORMALIZATION)
    architecture = getattr(args, "model", "resunet34")
    checkpoint_name = getattr(model, "checkpoint_name", "Res_Unet")
    loader = DataLoader(source, batch_size=8, shuffle=True, num_workers=args.workers,
                        collate_fn=SourceAugmentation(targets, mode=source_augmentation,
                                                      image_normalization=image_normalization),
                        pin_memory=device.type == "cuda")
    val_loader = DataLoader(validation, batch_size=8, num_workers=args.workers) if validation is not None else None
    optimizer = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.99, weight_decay=5e-4, nesterov=True)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: (1 - epoch / REFERENCE_EPOCHS) ** 0.9)
    history = []
    best_loss = float("inf")
    best_dice = -1.0
    best_checkpoint = output / f"best-{checkpoint_name}.pth"
    last_metrics = {}
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        lr = optimizer.param_groups[0]["lr"]
        start = perf_counter()
        for step, (image, target) in enumerate(loader, 1):
            optimizer.zero_grad(set_to_none=True)
            loss = source_loss(model(image.to(device)), target.to(device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss at epoch {epoch}, batch {step}.")
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            if step % 5 == 0:
                print(f"epoch {epoch}/{args.epochs}, batch {step}/{len(loader)}, loss {mean(losses):.5f}", flush=True)
        scheduler.step()
        epoch_loss = mean(losses)
        if epoch_loss < best_loss:
            best_loss = epoch_loss
            save_source_checkpoint(model, output / f"pretrain-{checkpoint_name}.pth", image_normalization,
                                   architecture=architecture)
        validation_log = ""
        if val_loader is not None:
            val_dice = validate_source(model, val_loader, device, image_normalization, targets)
            last_metrics["val_mean_dice"] = val_dice
            validation_log = f", source validation DSC {val_dice:.4f}%"
            if val_dice > best_dice:
                best_dice = val_dice
                temporary = best_checkpoint.with_suffix(".pth.tmp")
                save_source_checkpoint(model, temporary, image_normalization, architecture=architecture,
                                       epoch=epoch, **last_metrics)
                temporary.replace(best_checkpoint)
        history.append(dict(epoch=epoch, lr=lr, train_loss=epoch_loss, seconds=round(perf_counter() - start, 2),
                            **last_metrics))
        write_csv(output / "source_training.csv", history)
        print(f"epoch {epoch}/{args.epochs} complete, mean loss {epoch_loss:.5f}{validation_log}", flush=True)
    last_checkpoint = output / f"last-{checkpoint_name}.pth"
    if val_loader is not None:
        last_metrics["epoch"] = args.epochs
    save_source_checkpoint(model, last_checkpoint, image_normalization, architecture=architecture, **last_metrics)
    return best_checkpoint if val_loader is not None else last_checkpoint


@torch.no_grad()
def evaluate(model, cohorts, official, args, device, output, *, predict=None, benchmark=FUNDUS,
             record_state=None):
    if predict is None:
        model.eval()
    image_normalization = getattr(args, "image_normalization", DEFAULT_IMAGE_NORMALIZATION)
    rows = []
    summary = []
    dice_keys = tuple(key for key, _ in benchmark.dice_columns)
    metrics = tuple(dict.fromkeys((*dice_keys, "mean_dice")))
    structures = tuple(label.lower() for _, label in benchmark.dice_columns) if len(dice_keys) > 1 else ("foreground",)
    empty_keys = tuple(f"empty_{structure}" for structure in structures)
    missed_keys = tuple(f"missed_{structure}" for structure in structures)
    count_keys = (*empty_keys, *missed_keys)
    for domain, examples in cohorts.items():
        if record_state is not None:
            record_state(domain, "before")
        expected = len(examples)
        rows_in_domain = []
        dataset = benchmark.make_dataset(examples, official, image_normalization)
        loader = DataLoader(dataset, batch_size=1, num_workers=args.workers)
        for index, (image, label, _, sample_id) in enumerate(loader, start=1):
            tensor = torch.from_numpy(normalize_batch(image.numpy(), image_normalization)).to(device)
            if predict is None:
                logits = model(tensor)
            else:
                # The ROI contains no ignored pixels. Target labels are used only for scoring.
                valid = torch.ones_like(tensor[:, 0], dtype=torch.bool)
                logits = predict(tensor, valid)
            dice, empty, missed = segmentation_scores(logits, label, benchmark.targets)
            row = dict(domain=domain, sample_id=sample_id[0], **dict(zip(dice_keys, dice[0])))
            row["mean_dice"] = dice[0].mean()
            row.update((key, int(value)) for key, value in zip(empty_keys, empty[0]))
            row.update((key, int(value)) for key, value in zip(missed_keys, missed[0]))
            rows_in_domain.append(row)
            if predict is not None and index % 100 == 0:
                print(f"{domain}: evaluated {index}/{expected} images", flush=True)
        if record_state is not None:
            record_state(domain, "after")
        rows.extend(rows_in_domain)
        scores = {metric: mean(row[metric] for row in rows_in_domain) for metric in metrics}
        counts = {f"n_{key}": sum(row[key] for row in rows_in_domain) for key in count_keys}
        summary.append(dict(domain=domain, n=expected, **scores, **counts))
        details = ", ".join(f"{label} {scores[key]:.2f}" for key, label in benchmark.dice_columns
                            if key != "mean_dice")
        message = f"{domain}: n={expected}, "
        if details:
            message += f"{details}, "
        print(f"{message}DSC {scores['mean_dice']:.2f}", flush=True)
    counts = {f"n_{key}": sum(row[f"n_{key}"] for row in summary) for key in count_keys}
    image_weighted = dict(domain="image_weighted", n=len(rows),
                          **{metric: mean(row[metric] for row in rows) for metric in metrics}, **counts)
    domain_macro = dict(domain="domain_macro", n=len(rows),
                        **{metric: mean(row[metric] for row in summary) for metric in metrics}, **counts)
    summary.extend((image_weighted, domain_macro))
    write_csv(output / "per_image.csv", rows)
    write_csv(output / "summary.csv", summary)
    print(f"Per-image mean DSC over {image_weighted['n']} images: {image_weighted['mean_dice']:.2f}%", flush=True)
    print(f"Domain-macro DSC over {len(cohorts)} domains: {domain_macro['mean_dice']:.2f}%", flush=True)
    return summary


def evaluate_methods(model, cohorts, official, args, device, output, *, benchmark=FUNDUS):
    if args.methods == ["source_only"]:
        return evaluate(model, cohorts, official, args, device, output, benchmark=benchmark), {}

    from ctta.method_state import tensor_digest
    from ctta.methods import METHOD_REGISTRY

    registry = dict(METHOD_REGISTRY)
    if any(method in AUDITED_METHODS for method in args.methods):
        from ctta.grata import GraTaContinual
        from ctta.tact import TACT

        registry.update(tact=TACT, grata_continual=GraTaContinual)

    # Keep a reference model on CPU and start each method with an independent copy.
    model.cpu()
    method_options = {
        "empty_prediction_bn_retry": dict(task=benchmark.task, output_mode="sigmoid"),
        "tent_continual": dict(learning_rate=0.0001, momentum=0.9, output_mode="sigmoid"),
        "cotta": dict(seed=args.seed, bn_stats="current_batch", output_mode="sigmoid"),
        "sar": dict(output_mode="sigmoid"),
        "tact": dict(seed=args.seed, foreground_channels=len(benchmark.dice_columns),
                     replicated_grayscale=benchmark.task == "prostate"),
        "grata_continual": dict(seed=args.seed),
    }
    if "vptta" in args.methods and (getattr(args, "vptta_encoder_only", False) or
                                    getattr(args, "model", None) == "pranet"):
        method_options["vptta"] = dict(encoder_path=model.encoder_path, learning_rate=0.01)

    def method_state(predict):
        return dict(model_sha256=tensor_digest(predict.model.state_dict().items()), **predict.state_summary())

    rows = []
    states = {}
    sample_count = sum(len(examples) for examples in cohorts.values())
    for method in args.methods:
        print(f"Evaluating {method}", flush=True)
        method_output = output / method
        method_output.mkdir()
        options = method_options.get(method, {})
        predict = registry[method](deepcopy(model).to(device), **options)
        before = method_state(predict)
        boundaries = {}

        def record_state(domain, phase):
            state = method_state(predict)
            if phase == "before":
                previous = next(reversed(boundaries.values()))["after"] if boundaries else before
                if state != previous:
                    raise RuntimeError(f"{method}: adaptation state changed before {domain}.")
                boundaries[domain] = {"before": state}
            else:
                predict.verify_run(boundaries[domain]["before"], state, len(cohorts[domain]))
                boundaries[domain]["after"] = state

        scores = evaluate(predict.model, cohorts, official, args, device, method_output,
                          predict=predict, benchmark=benchmark,
                          record_state=record_state if method in AUDITED_METHODS else None)
        after = next(reversed(boundaries.values()))["after"] if boundaries else method_state(predict)
        predict.verify_run(before, after, sample_count)
        rows.extend(dict(method=method, **row) for row in scores)
        states[method] = dict(options=options, sample_count=sample_count,
                              adapted_parameters=sorted(predict.adapted_parameter_names), before=before, after=after)
        if boundaries:
            states[method]["domain_boundaries"] = boundaries
        del predict

    baseline = {row["domain"]: row["mean_dice"] for row in rows if row["method"] == "source_only"}
    for row in rows:
        source_dsc = baseline.get(row["domain"])
        row["delta_vs_source_only_pp"] = row["mean_dice"] - source_dsc if source_dsc is not None else None
    write_csv(output / "summary.csv", rows)
    return rows, states


def split_training_examples(examples, validation_fraction, seed, *, require_patient_ids=False):
    patients = [(example.patient_id or "").strip().casefold() for example in examples]
    if require_patient_ids and not all(patients):
        raise ValueError("Prostate validation requires patient IDs for all source slices.")
    groups = [(bool(patient), patient or example.sample_id.casefold()) for patient, example in zip(patients, examples)]
    splits = split_source(list(dict.fromkeys(groups)), seed, validation_fraction)
    validation_groups = set(splits["val"])
    training, validation = [], []
    for group, example in zip(groups, examples):
        (validation if group in validation_groups else training).append(example)
    return training, validation


def run_source(code, cohorts, args, device, output, *, benchmark=FUNDUS):
    architecture = getattr(args, "model", "resunet34")
    source = benchmark.domains[code]
    target_names = ([benchmark.domains[target] for target in args.targets] if args.targets else
                    [name for name in cohorts if name != source])
    targets = {name: cohorts[name][:args.max_target_samples] for name in target_names}
    target_counts = {name: len(examples) for name, examples in targets.items()}
    official = args.official_data_root is not None
    image_normalization = getattr(args, "image_normalization", DEFAULT_IMAGE_NORMALIZATION)
    validation_fraction = getattr(args, "validation_fraction", 0.0)
    source_examples = cohorts[source]
    training_examples, validation_examples = source_examples, []
    if validation_fraction:
        training_examples, validation_examples = split_training_examples(
            source_examples, validation_fraction, args.seed, require_patient_ids=benchmark.task == "prostate")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    weight_file = args.checkpoint or args.backbone_weights
    weight_digest = sha256(weight_file) if weight_file is not None else None
    local_mode = "local ROI manifest" if benchmark.task == "fundus" else f"local {benchmark.task} data"
    data_description = "official data" if official else local_mode
    print(f"{device}, {architecture}, {data_description}, source {code} ({source}) n={len(cohorts[source])}, "
          f"target n={sum(target_counts.values())}, image normalization={image_normalization}", flush=True)

    model = (benchmark.model_factory(architecture) if benchmark.model_factory is not None
             else VPTTAResUNet34(len(benchmark.dice_columns)))
    # The exact, SHA-256-pinned PyTorch ImageNet file uses the older tar format.
    trusted_legacy_backbone = args.backbone_weights is not None and weight_digest == REFERENCE_BACKBONE_SHA256
    initialization = "random"
    checkpoint_metadata = {}
    if weight_file is not None:
        if weight_file.suffix == ".safetensors":
            from safetensors.torch import load_file

            state = load_file(str(weight_file), device="cpu")
        else:
            state = torch.load(weight_file, map_location="cpu", weights_only=not trusted_legacy_backbone)
        if args.checkpoint:
            verify_checkpoint_normalization(state, image_normalization)
            checkpoint_metadata = getattr(state, "_metadata", {}).get("", {})
            checkpoint_architecture = checkpoint_metadata.get("architecture", "resunet34")
            if checkpoint_architecture != architecture:
                raise ValueError(f"Checkpoint architecture is {checkpoint_architecture!r}, expected {architecture!r}.")
            model.load_state_dict(state, strict=True)
            initialization = "checkpoint"
        else:
            model.get_submodule(model.encoder_path).load_state_dict(state)
            initialization = "backbone_weights"
    print(f"initialization={initialization}", flush=True)
    model = model.to(device=device, memory_format=torch.channels_last)
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = args.checkpoint
    source_augmentation = None
    split_metadata = {}
    if checkpoint is None:
        source_augmentation = getattr(args, "source_augmentation", benchmark.source_augmentation)
        source_dataset = benchmark.make_dataset(training_examples, official, image_normalization)
        validation = None
        if validation_examples:
            validation = benchmark.make_dataset(validation_examples, official, image_normalization)
            split_manifest = output / "source_split.csv"
            write_csv(split_manifest, [dict(split=split, sample_id=example.sample_id, patient_id=example.patient_id or "")
                                       for split, examples in (("train", training_examples), ("val", validation_examples))
                                       for example in examples])
            split_metadata = dict(source_train_count=len(training_examples), source_validation_count=len(validation_examples),
                                  source_split_sha256=sha256(split_manifest))
            print(f"Source split: {len(training_examples)} training, {len(validation_examples)} validation", flush=True)
        checkpoint = train(model, source_dataset, args, device, output, targets=benchmark.targets,
                           source_augmentation=source_augmentation, validation=validation)
        if validation is not None:
            state = torch.load(checkpoint, map_location="cpu", weights_only=True)
            model.load_state_dict(state, strict=True)
            checkpoint_metadata = state._metadata[""]
            print(f"Using {checkpoint.name} from epoch {checkpoint_metadata['epoch']}, "
                  f"source validation DSC {checkpoint_metadata['val_mean_dice']:.4f}%", flush=True)
    scores, method_states = evaluate_methods(model, targets, official, args, device, output, benchmark=benchmark)
    input_data = args.official_data_root or getattr(args, "local_manifest", None) or args.local_data_root
    target_stream = [(domain, row.sample_id) for domain, rows in targets.items() for row in rows]
    provenance = dict(data_mode="authors_preprocessed" if official else benchmark.local_data_mode,
                      data_path=str(input_data.resolve()),
                      architecture=architecture,
                      image_normalization=image_normalization,
                      source_code=code, source_domain=source, source_count=len(cohorts[source]),
                      target_counts=target_counts,
                      target_stream_sha256=hashlib.sha256(json.dumps(target_stream).encode("utf-8")).hexdigest(),
                      train_epochs=0 if args.checkpoint else args.epochs, reference_schedule_epochs=REFERENCE_EPOCHS,
                      source_augmentation=source_augmentation,
                      original_imagenet_weights=None if args.checkpoint else bool(trusted_legacy_backbone),
                      initialization=initialization,
                      input_weights=str(weight_file.resolve()) if weight_file is not None else None,
                      input_weights_sha256=weight_digest,
                      evaluated_checkpoint=str(checkpoint.resolve()), evaluated_checkpoint_sha256=sha256(checkpoint),
                      cpu_threads=args.cpu_threads, workers=args.workers, seed=args.seed, device=str(device),
                      torch_version=str(torch.__version__), methods=args.methods, method_states=method_states,
                      **split_metadata)
    if "val_mean_dice" in checkpoint_metadata:
        provenance.update(checkpoint_epoch=checkpoint_metadata["epoch"],
                          checkpoint_val_mean_dice=checkpoint_metadata["val_mean_dice"])
    write_provenance(output / "provenance.json", provenance)
    return scores


def sample_sequence(path):
    return [(row["domain"], row["sample_id"]) for row in read_csv(path)]


def append_source_results(source_dir, methods, evaluate_source, *, rerun=False):
    old_summary = source_dir / "summary.csv"
    old_provenance = source_dir / "provenance.json"
    previous_rows = read_csv(old_summary)
    previous = json.loads(old_provenance.read_text(encoding="utf-8"))
    expected = sample_sequence(source_dir / "source_only" / "per_image.csv")
    if not previous_rows or not expected:
        raise ValueError(f"Missing original results in {source_dir}.")

    legacy_stage = source_dir / PREVIOUS_NEW_METHODS_OUTPUT
    if rerun:
        print(f"{source_dir.name}: starting a fresh evaluation of {', '.join(methods)}.", flush=True)
        stage = evaluate_source(source_dir, previous, expected)
    else:
        stages = [legacy_stage, *sorted(source_dir.glob(".append-methods-*/results"))]
        stage = next((path for path in stages if (path / "provenance.json").is_file()
                      and (path / "summary.csv").is_file()), None)
        if stage is None:
            if all(method in previous["methods"] and (source_dir / method / "summary.csv").is_file()
                   and any(row["method"] == method for row in previous_rows) for method in methods):
                print(f"{source_dir.name}: methods already merged.", flush=True)
                return
            stage = evaluate_source(source_dir, previous, expected)
        else:
            print(f"{source_dir.name}: using existing results in {stage}.", flush=True)

    new = json.loads((stage / "provenance.json").read_text(encoding="utf-8"))
    for key in ("source_code", "source_domain", "data_mode", "target_counts", "seed",
                "evaluated_checkpoint_sha256"):
        if key not in previous or new.get(key) != previous[key]:
            raise ValueError(f"{source_dir.name}: staged results differ from the original in {key}.")
    normalization = previous.get("image_normalization", DEFAULT_IMAGE_NORMALIZATION)
    if new.get("image_normalization", DEFAULT_IMAGE_NORMALIZATION) != normalization:
        raise ValueError(f"{source_dir.name}: staged results use different image normalization.")
    if set(new["methods"]) != set(methods):
        raise ValueError(f"{stage}: staged methods do not match --methods.")

    new_rows = read_csv(stage / "summary.csv")
    baseline = {row["domain"]: row for row in previous_rows if row["method"] == "source_only"}
    expected_domains = {(domain, int(row["n"])) for domain, row in baseline.items()}
    archive = source_dir / methods[0] / "append_record"
    if not rerun and archive.exists():
        raise FileExistsError(f"An append record already exists at {archive}.")
    for method in methods:
        candidates = [row for row in new_rows if row["method"] == method]
        if len(candidates) != len(expected_domains) or {
            (row["domain"], int(row["n"])) for row in candidates
        } != expected_domains:
            raise ValueError(f"{stage}: incomplete or different summary for {method}.")
        if method not in new["method_states"]:
            raise ValueError(f"{stage}: missing verification state for {method}.")
        staged_dir, destination = stage / method, source_dir / method
        if not rerun and staged_dir.exists() and destination.exists():
            raise FileExistsError(f"Both staged and final results exist for {destination}.")
        candidate_dir = staged_dir if rerun or staged_dir.exists() else destination
        if not (candidate_dir / "summary.csv").is_file() or sample_sequence(
            candidate_dir / "per_image.csv"
        ) != expected:
            raise ValueError(f"{candidate_dir}: target images or order differ from Source Only.")

    columns = list(previous_rows[0])
    merged = [row for row in previous_rows if row["method"] not in methods]
    for row in new_rows:
        if row["method"] in methods:
            row["delta_vs_source_only_pp"] = float(row["mean_dice"]) - float(baseline[row["domain"]]["mean_dice"])
            merged.append({key: row.get(key, "") for key in columns})
    previous["methods"] = list(dict.fromkeys([*previous["methods"], *methods]))
    previous.setdefault("method_states", {}).update((method, new["method_states"][method]) for method in methods)

    if rerun:
        backup = Path(mkdtemp(prefix=".previous-methods-", dir=source_dir))
        for path in (old_summary, old_provenance):
            copy2(path, backup / path.name)
        previous_dirs = [source_dir / method for method in methods if (source_dir / method).exists()]
        if legacy_stage != stage and (legacy_stage / "provenance.json").is_file():
            previous_dirs.append(legacy_stage)

    moves = []
    try:
        if rerun:
            for path in previous_dirs:
                moves.append((path, path.rename(backup / path.name)))
        for method in methods:
            path = stage / method
            if path.exists():
                moves.append((path, path.rename(source_dir / method)))
        write_csv(old_summary, merged)
        write_provenance(old_provenance, previous)
        stage.rename(archive)
    except BaseException:
        if rerun:
            for original, moved in reversed(moves):
                moved.rename(original)
            for path in (old_summary, old_provenance):
                copy2(backup / path.name, path)
        raise
    if stage.parent.name.startswith(".append-methods-"):
        stage.parent.rmdir()
    print(f"{source_dir.name}: merged {', '.join(methods)} into {old_summary}.", flush=True)


def refresh_combined_summary(output, domains):
    path = output / "summary.csv"
    rows = read_csv(path) if path.exists() else []
    by_key = {(row["source_code"], row["method"], row["domain"]): row for row in rows}
    columns = list(rows[0]) if rows else None
    for code, domain in domains.items():
        summary = output / f"{code}_{domain}" / "summary.csv"
        if summary.is_file():
            for row in read_csv(summary):
                key = (code, row["method"], row["domain"])
                combined = {**by_key.get(key, {}), "source_code": code, "source_domain": domain, **row}
                if columns is None:
                    columns = list(combined)
                by_key[key] = {column: combined.get(column, "") for column in columns}
    if by_key:
        write_csv(path, list(by_key.values()))


def append_benchmark_results(args, benchmark, load_data):
    output = args.output.resolve()
    if not output.is_dir():
        raise ValueError(f"Append mode requires an existing experiment directory: {output}.")
    cohorts = None
    device = resolve_device(args)
    lock = output / ".append-methods.lock"
    with lock.open("x", encoding="utf-8"):
        pass
    try:
        failures = []
        for code in args.sources:
            source_dir = output / f"{code}_{benchmark.domains[code]}"

            def evaluate_source(directory, previous, expected):
                nonlocal cohorts
                checkpoint_name = PureWindowsPath(previous.get("evaluated_checkpoint", "last-Res_Unet.pth")).name
                checkpoint = directory / checkpoint_name
                if not checkpoint.is_file():
                    raise FileNotFoundError(f"Restore the original source checkpoint: {checkpoint}.")
                if sha256(checkpoint) != previous["evaluated_checkpoint_sha256"]:
                    raise ValueError(f"Checkpoint hash differs from the original experiment: {checkpoint}.")
                data_mode = "authors_preprocessed" if args.official_data_root else benchmark.local_data_mode
                if data_mode != previous["data_mode"]:
                    raise ValueError(f"{directory.name}: use the original data mode.")
                if cohorts is None:
                    cohorts = load_data(args)
                stream = [(domain, example.sample_id) for domain, examples in cohorts.items()
                          if domain != benchmark.domains[code] for example in examples]
                if stream != expected:
                    raise ValueError(f"{directory.name}: the requested data differ from the original target stream.")
                if args.seed != previous["seed"] or args.image_normalization != previous.get(
                    "image_normalization", DEFAULT_IMAGE_NORMALIZATION
                ):
                    raise ValueError(f"{directory.name}: use the original seed and image normalization.")
                stage = Path(mkdtemp(prefix=".append-methods-", dir=directory)) / "results"
                run_source(code, cohorts, argparse.Namespace(**{**vars(args), "checkpoint": checkpoint}),
                           device, stage, benchmark=benchmark)
                return stage

            try:
                append_source_results(source_dir, args.methods, evaluate_source, rerun=args.rerun_methods)
            except (OSError, ValueError) as exc:
                failures.append(f"{source_dir.name}: {exc}")
            else:
                refresh_combined_summary(output, benchmark.domains)
        if failures:
            raise SystemExit("\n".join(failures))
    finally:
        lock.unlink()


def resolve_device(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else torch.device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(args.cpu_threads)
    return device


def add_experiment_arguments(parser, domains, output):
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--checkpoint", type=Path, help="Evaluate an existing source segmentation state dictionary.")
    weights.add_argument("--backbone-weights", type=Path, help="ImageNet state dictionary for source training.")
    weights.add_argument("--random-init", action="store_true", help="Train the entire model from random initialization.")
    parser.add_argument("--output", type=Path, default=output)
    parser.add_argument("--append-methods", action="store_true",
                        help="Add TACT and GraTa to an existing experiment using its original source checkpoints.")
    parser.add_argument("--rerun-methods", action="store_true",
                        help="With --append-methods, rerun both methods for every selected source.")
    parser.add_argument("--epochs", type=int, default=REFERENCE_EPOCHS,
                        help="Source training epochs. Short runs still follow the 200-epoch reference schedule.")
    parser.add_argument("--validation-fraction", type=float, default=0.0,
                        help="Fraction of source groups held out for validation. A positive value saves and evaluates "
                             "the checkpoint with the highest source validation Dice (default: 0).")
    parser.add_argument("--image-normalization", choices=IMAGE_NORMALIZATIONS, default=DEFAULT_IMAGE_NORMALIZATION,
                        help="Input normalization for both source training and target evaluation (default: minmax).")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cpu-threads", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sources", nargs="+", choices=("all", *domains), default=["A"],
                        help=f"Source domains to run in order. Default: A ({domains['A']}).")
    parser.add_argument("--targets", nargs="+", choices=tuple(domains),
                        help="Target domains in stream order. Default: all non-source domains.")
    parser.add_argument("--max-target-samples", type=int, help="Limit each target domain for a pilot run.")
    parser.add_argument("--methods", nargs="+", choices=("all", *METHODS), default=["source_only"],
                        help="Methods to evaluate from the same source checkpoint. Default: source_only.")


def run_benchmark(parser, benchmark, load_data):
    args = parser.parse_args()
    if not 1 <= args.epochs <= REFERENCE_EPOCHS or args.workers < 0 or args.cpu_threads < 1:
        parser.error("Use 1–200 epochs, non-negative workers and at least one CPU thread.")
    if not 0 <= args.validation_fraction < 1:
        parser.error("--validation-fraction must be in [0, 1).")
    if args.validation_fraction and (args.checkpoint or args.append_methods):
        parser.error("--validation-fraction applies to source training only.")
    if args.methods == ["all"]:
        args.methods = list(METHODS)
    elif "all" in args.methods or len(set(args.methods)) != len(args.methods):
        parser.error("Use --methods all by itself or list distinct method names.")
    architecture = getattr(args, "model", "resunet34")
    if architecture == "segformer_b0" and "vptta" in args.methods:
        parser.error("The polyp VPTTA protocol requires an encoder with BatchNorm2d. Select explicit methods for SegFormer-B0.")
    if args.append_methods and architecture != "resunet34":
        parser.error("Historical append mode expects ResUNet-34 checkpoints.")
    if args.sources == ["all"]:
        args.sources = list(benchmark.domains)
    elif "all" in args.sources or len(set(args.sources)) != len(args.sources):
        parser.error("Use --sources all by itself or list distinct source domains.")
    if args.checkpoint and len(args.sources) != 1:
        parser.error("An existing --checkpoint can only be evaluated for one --sources domain at a time.")
    if args.targets and (len(args.targets) != len(set(args.targets)) or set(args.targets) & set(args.sources)):
        parser.error("Select distinct target domains that are absent from --sources.")
    if args.max_target_samples is not None and args.max_target_samples < 1:
        parser.error("--max-target-samples must be positive.")

    has_weights = args.checkpoint or args.backbone_weights or args.random_init
    if args.rerun_methods and not args.append_methods:
        parser.error("--rerun-methods requires --append-methods.")
    if args.append_methods:
        if has_weights or args.targets or args.max_target_samples is not None:
            parser.error("--append-methods uses the original checkpoint and full target stream for each source.")
        if set(args.methods) != set(AUDITED_METHODS):
            parser.error("--append-methods requires --methods tact grata_continual.")
        append_benchmark_results(args, benchmark, load_data)
        return
    if not has_weights:
        parser.error("Specify --checkpoint, --backbone-weights, or --random-init.")

    device = resolve_device(args)
    cohorts = load_data(args)
    output = args.output.resolve()
    if len(args.sources) == 1:
        run_source(args.sources[0], cohorts, args, device, output, benchmark=benchmark)
        return

    output.mkdir(parents=True, exist_ok=False)
    combined = []
    for code in args.sources:
        domain = benchmark.domains[code]
        scores = run_source(code, cohorts, args, device, output / f"{code}_{domain}", benchmark=benchmark)
        combined.extend({"source_code": code, "source_domain": domain, "method": "source_only", **row}
                        for row in scores)
        write_csv(output / "summary.csv", combined)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    data = parser.add_mutually_exclusive_group(required=True)
    data.add_argument("--official-data-root", type=Path, help="Authors' preprocessed data with the OPTIC CSV files.")
    data.add_argument("--local-manifest", type=Path, help="Prepared local 512px ROI manifest for a local comparison.")
    parser.add_argument("--local-data-root", type=Path, default=ROOT / "data/FundData")
    add_experiment_arguments(parser, FUNDUS.domains, ROOT / "runs/vptta_reference_rim")
    run_benchmark(parser, FUNDUS, load_cohorts)


if __name__ == "__main__":
    main()
