import argparse
import json

from findkin.evaluate import evaluate
from findkin.config import FindKinConfig
from findkin.data import split_gallery_probes, stratified_identity_split
from findkin.train import create_dataset
from pathlib import Path


def run_demo(model_path: str, threshold: float | None = None) -> dict:
    """Headless sample of retrieval on distinct query and gallery views."""
    config_path = Path(model_path).parent / "config.json"
    config = FindKinConfig.load(config_path) if config_path.is_file() else FindKinConfig()
    threshold = config.reject_threshold if threshold is None else threshold
    if config.dataset_kind in ("celeba", "lfw"):
        demo_splits = create_dataset(config, ("val_gallery", "val"))
        gallery, probes = demo_splits["val_gallery"], demo_splits["val"]
    else:
        _, _, test_set = stratified_identity_split(create_dataset(config), config.train_split, config.val_split,
                                                   config.seed)
        gallery, probes = split_gallery_probes(test_set)
    return evaluate(model_path, gallery, probes, threshold, example_count=3)


def main() -> None:
    parser = argparse.ArgumentParser(description="FindKin headless synthetic retrieval demo")
    parser.add_argument("--model", default="outputs/findkin_embedding.pt")
    parser.add_argument("--threshold", type=float)
    args = parser.parse_args()
    print(json.dumps(run_demo(args.model, args.threshold), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
