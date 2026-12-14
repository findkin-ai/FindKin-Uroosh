"""Run the approved CelebA pilot without loading the locked shifted test."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from findkin.config import FindKinConfig
from findkin.data import seed_everything
from findkin.evaluate import summarize_retrieval
from findkin.demo_inference import load_configured_encoder
from findkin.models import FindKinEmbedding
from findkin.retrieval import build_gallery
from findkin.train import create_dataset, train


def select_candidate_cutoff(scores, enrolled, correct, max_unknown_far):
    """Maximize correctly accepted known queries subject to a validation FAR ceiling."""
    scores = np.asarray(scores, dtype=np.float64)
    enrolled, correct = np.asarray(enrolled, dtype=bool), np.asarray(correct, dtype=bool)
    if (scores.ndim != 1 or scores.shape != enrolled.shape or scores.shape != correct.shape
            or not enrolled.any() or enrolled.all() or not np.isfinite(scores).all()
            or not 0 <= max_unknown_far <= 1):
        raise ValueError("Need finite validation scores, enrolled and unknown queries, and a valid FAR")
    endpoints = np.r_[np.unique(scores), np.nextafter(scores.max(), np.inf)]
    feasible = []
    for threshold in endpoints:
        accepted = scores >= threshold
        far = float(accepted[~enrolled].mean())
        if far <= max_unknown_far:
            tar = float((accepted[enrolled] & correct[enrolled]).mean())
            feasible.append((tar, float(threshold), far))
    tar, threshold, far = max(feasible)
    return {"threshold": threshold, "validation_unknown_far": far,
            "validation_correct_accept_rate": tar}


@torch.inference_mode()
def corner_rgb(dataset):
    """Embed using RGB means from four corner patches."""
    vectors, labels = [], []
    for images, batch_labels, _ in DataLoader(dataset, batch_size=64):
        width = max(1, images.shape[-1] // 8)
        patches = (
            images[:, :, :width, :width], images[:, :, :width, -width:],
            images[:, :, -width:, :width], images[:, :, -width:, -width:],
        )
        features = torch.cat([patch.mean(dim=(2, 3)) for patch in patches], dim=1)
        vectors.append(torch.nn.functional.normalize(features, dim=1).numpy())
        labels.extend(batch_labels.tolist())
    return np.vstack(vectors), np.asarray(labels)


@torch.inference_mode()
def eval_brightness(model, dataset, device, factor):
    vectors, labels = [], []
    for images, batch_labels, _ in DataLoader(dataset, batch_size=64):
        vectors.append(model((images * factor).to(device)).cpu().numpy())
        labels.extend(batch_labels.tolist())
    return np.vstack(vectors), np.asarray(labels)


def operating_point(embed, gallery, probes, max_far):
    g, gl = embed(gallery)
    q, ql = embed(probes)
    scores = q @ g.T
    best = scores.argmax(axis=1)
    return select_candidate_cutoff(scores[np.arange(len(scores)), best],
                                   np.isin(ql, gl), gl[best] == ql, max_far)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def run(config, output, model_output, max_far):
    if config.dataset_kind != "celeba":
        raise ValueError("The real pilot requires explicit CelebA configuration")
    if output.exists() or model_output.exists():
        raise FileExistsError("Choose fresh model and report directories")
    if not 0 <= max_far <= 1:
        raise ValueError("The maximum validation FAR must be in [0, 1]")
    config.output_dir = str(model_output)
    started = perf_counter()
    trained = train(config)
    seconds = perf_counter() - started
    checkpoint = model_output / "findkin_embedding.pt"

    model = load_configured_encoder(checkpoint, config).to(config.device)
    seed_everything(config.seed)
    untrained = FindKinEmbedding(config.embedding_dim, spatial_bins=config.spatial_bins).to(config.device).eval()
    embedders = {
        "trained_cnn": lambda dataset: build_gallery(model, dataset, config.device),
        "untrained_cnn": lambda dataset: build_gallery(untrained, dataset, config.device),
        "corner_rgb": corner_rgb,
    }

    validation = create_dataset(config, ("val_gallery", "val", "val_unknown"))
    val_probes = ConcatDataset((validation["val"], validation["val_unknown"]))
    cutoffs = {name: operating_point(embed, validation["val_gallery"], val_probes, max_far)
               for name, embed in embedders.items()}
    output.mkdir(parents=True, exist_ok=False)
    operating = {
        "partition": "validation",
        "objective": "maximize correct known accepts at fixed unknown FAR ceiling",
        "target_unknown_far": max_far,
        "manifest_sha256": config.celeba_manifest_sha256,
        "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "models": cutoffs,
    }
    write_json(output / "operating-point.json", operating)

    test = create_dataset(config, ("gallery", "in_dist_test", "ood_unknown"))
    probes = ConcatDataset((test["in_dist_test"], test["ood_unknown"]))
    comparisons = {}
    for name, embed in embedders.items():
        g, gl = embed(test["gallery"])
        q, ql = embed(probes)
        comparisons[name], _ = summarize_retrieval(q, ql, g, gl, cutoffs[name]["threshold"])
    g, gl = embedders["trained_cnn"](test["gallery"])
    q, ql = eval_brightness(model, probes, config.device, factor=0.55)
    dimmed, _ = summarize_retrieval(q, ql, g, gl, cutoffs["trained_cnn"]["threshold"])

    report = {
        "dataset": "CelebA aligned-face held-out identity pilot",
        "device": config.device, "torch": str(torch.__version__),
        "seed": config.seed, "epochs": config.epochs, "train_seconds": seconds,
        "train_history": trained["history"], "operating_point": operating,
        "clean_test": comparisons, "query_brightness_55pct_trained_cnn": dimmed,
    }
    write_json(output / "metrics.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-output", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--max-validation-far", type=float, required=True)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    config = FindKinConfig.load(args.config)
    report = run(config, args.output, args.model_output, args.max_validation_far)
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
