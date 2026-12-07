"""Train the three polyp architectures on matched splits and compare target scores."""

import argparse
import json
from pathlib import Path

from fundus_benchmark import reproduce_vptta_polyp as polyp
from fundus_benchmark import reproduce_vptta_rim as shared


WEIGHTS = {"resunet34": "resunet34.pth", "pranet": "pranet.pth", "segformer_b0": "segformer_b0.safetensors"}
METHODS = {"resunet34": ["source_only", "cotta", "vptta"], "pranet": ["source_only", "cotta", "vptta"],
           "segformer_b0": ["source_only", "cotta"]}
MATCHED_FIELDS = ("source_split_sha256", "target_stream_sha256", "train_epochs", "seed",
                  "image_normalization", "source_augmentation", "source_train_count", "source_validation_count")


def compare_source(source_dir, code):
    rows = []
    protocol = None
    for architecture in polyp.MODEL_NAMES:
        directory = source_dir / architecture
        metadata = json.loads((directory / "provenance.json").read_text(encoding="utf-8"))
        if (metadata["architecture"], metadata["source_code"], metadata["methods"]) != (
                architecture, code, METHODS[architecture]):
            raise ValueError(f"Unexpected architecture, source or methods in {directory}.")
        settings = {field: metadata[field] for field in MATCHED_FIELDS}
        if protocol is not None and settings != protocol:
            differences = [field for field in MATCHED_FIELDS if settings[field] != protocol[field]]
            raise ValueError(f"Unmatched experiment settings for {directory}: {differences}.")
        protocol = settings
        scores = shared.read_csv(directory / "summary.csv")
        expected = {(method, domain) for method in METHODS[architecture]
                    for domain in (*metadata["target_counts"], "image_weighted", "domain_macro")}
        if len(scores) != len(expected) or {(row["method"], row["domain"]) for row in scores} != expected:
            raise ValueError(f"Incomplete or duplicated evaluation rows in {directory}.")
        rows.extend(dict(source=metadata["source_domain"], architecture=architecture, **row) for row in scores)
    shared.write_csv(source_dir / "summary.csv", rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-data-root", type=Path, required=True)
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sources", nargs="+", choices=tuple(polyp.DOMAIN_KEYS), default=list("DABC"))
    parser.add_argument("--epochs", type=int, choices=range(1, shared.REFERENCE_EPOCHS + 1),
                        metavar="1–200", default=shared.REFERENCE_EPOCHS)
    parser.add_argument("--max-target-samples", type=int, help="Limit each target domain for a pilot run.")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    args = parser.parse_args()
    if len(set(args.sources)) != len(args.sources) or args.workers < 0:
        parser.error("Use distinct source domains and non-negative workers.")
    if args.max_target_samples is not None and args.max_target_samples < 1:
        parser.error("--max-target-samples must be positive.")
    args.official_data_root = None
    args.cpu_threads = 12
    args.seed = 42
    args.targets = None
    args.checkpoint = None
    args.validation_fraction = 0.2
    args.vptta_encoder_only = True
    args.image_normalization = shared.DEFAULT_IMAGE_NORMALIZATION
    weights = {name: args.weights_dir / filename for name, filename in WEIGHTS.items()}
    for path in weights.values():
        if not path.is_file():
            parser.error(f"Missing ImageNet encoder weights: {path}.")
    device = shared.resolve_device(args)
    cohorts = polyp.load_cohorts(args)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for code in args.sources:
        source_dir = output / f"{code}_{polyp.DOMAIN_KEYS[code]}"
        for architecture in polyp.MODEL_NAMES:
            run = argparse.Namespace(**vars(args))
            run.model = architecture
            run.backbone_weights = weights[architecture]
            run.methods = METHODS[architecture]
            shared.run_source(code, cohorts, run, device, source_dir / architecture, benchmark=polyp.POLYP)
        rows.extend(compare_source(source_dir, code))
        summary = output / "summary.csv"
        temporary = summary.with_suffix(".csv.tmp")
        shared.write_csv(temporary, rows)
        temporary.replace(summary)


if __name__ == "__main__":
    main()
