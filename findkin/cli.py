import argparse
import json
from dataclasses import replace
from pathlib import Path

from torch.utils.data import ConcatDataset

from findkin.config import FindKinConfig
from findkin.data import split_gallery_probes, stratified_identity_split
from findkin.configured_evaluation import evaluate_checkpoint
from findkin.train import create_dataset, train


def main():
    parser = argparse.ArgumentParser(description="FindKin pipeline")
    sub = parser.add_subparsers(dest="command", required=True)
    train_parser = sub.add_parser("train")
    train_parser.add_argument("--config", type=Path, help="Config JSON for an explicit dataset")
    train_parser.add_argument("--epochs", type=int)
    train_parser.add_argument("--output", required=True, help="Fresh directory for this run")
    train_parser.add_argument("--device")
    train_parser.add_argument("--seed", type=int)
    eval_parser = sub.add_parser("evaluate")
    eval_parser.add_argument("--model", default="outputs/findkin_embedding.pt")
    eval_parser.add_argument("--threshold", type=float)
    eval_parser.add_argument("--examples", type=int, default=0)
    eval_parser.add_argument("--partition", choices=("validation", "test"), default="test")
    eval_parser.add_argument("--validation-scores", type=Path, help="New local JSON of validation scores")
    eval_parser.add_argument(
        "--protocol", choices=("retrieval", "unknown", "open-set"), default="retrieval",
        help="Rank enrolled probes, assess unknown rejection, or measure both on one CelebA gallery",
    )
    args = parser.parse_args()

    if args.command == "train":
        base = FindKinConfig.load(args.config) if args.config is not None else FindKinConfig()
        updates = {key: value for key, value in vars(args).items()
                   if key in ("epochs", "device", "seed") and value is not None}
        config = replace(base, output_dir=args.output, **updates)
        print(json.dumps(train(config), indent=2))
        return

    if args.examples < 0:
        parser.error("--examples must be nonnegative")
    config_path = Path(args.model).parent / "config.json"
    config = FindKinConfig.load(config_path) if config_path.is_file() else FindKinConfig()
    threshold = config.reject_threshold if args.threshold is None else args.threshold
    if args.validation_scores and (config.dataset_kind not in ("celeba", "lfw") or args.partition != "validation"
                                   or args.protocol != "open-set" or args.validation_scores.exists()):
        parser.error("--validation-scores needs a new path and the CelebA validation open-set protocol")
    if config.dataset_kind in ("celeba", "lfw"):
        if not config.face_source[2] or config.training_identity_ids is None:
            parser.error("CelebA evaluation requires checkpoint training provenance")
        if args.partition == "validation":
            gallery_split, known, unknown = "val_gallery", "val", "val_unknown"
        else:
            gallery_split, known, unknown = "gallery", "in_dist_test", "ood_unknown"
        probe_splits = (known, unknown) if args.protocol == "open-set" else (
            known if args.protocol == "retrieval" else unknown,
        )
        selected = create_dataset(config, (gallery_split, *probe_splits))
        gallery = selected[gallery_split]
        probes = (ConcatDataset([selected[split] for split in probe_splits])
                  if len(probe_splits) > 1 else selected[probe_splits[0]])
    else:
        if args.partition != "test" or args.protocol == "open-set":
            parser.error("Validation and the mixed open-set protocol require CelebA")
        train_set, val_set, test_set = stratified_identity_split(
            create_dataset(config), config.train_split, config.val_split, config.seed
        )
        if args.protocol == "retrieval":
            gallery, probes = split_gallery_probes(test_set)
        else:
            gallery, probes = ConcatDataset([train_set, val_set]), test_set
    metrics = evaluate_checkpoint(args.model, config, gallery, probes, threshold, args.examples,
                                  include_validation_scores=args.validation_scores is not None)
    if args.validation_scores:
        rows = metrics.pop("validation_scores")
        args.validation_scores.parent.mkdir(parents=True, exist_ok=True)
        with args.validation_scores.open("x", encoding="utf-8") as handle:
            json.dump({"partition": "validation", "protocol": "open-set",
                       "manifest_sha256": config.face_source[2], "scores": rows},
                      handle, indent=2, allow_nan=False)
            handle.write("\n")
    print(json.dumps({"dataset": config.dataset_kind, "partition": args.partition,
                      "protocol": args.protocol, **metrics}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
