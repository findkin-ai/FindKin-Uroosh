"""Run the three-seed synthetic audit and write evidence to a fresh directory."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import matplotlib
import numpy as np
import torch
from torch.utils.data import Dataset

from findkin.config import FindKinConfig
from findkin.data import seed_everything, split_gallery_probes, stratified_identity_split
from findkin.efficiency import measure_latency
from findkin.evaluate import summarize_retrieval
from findkin.models import FindKinEmbedding
from findkin.retrieval import build_gallery, select_similarity_threshold
from findkin.robustness import corruption
from findkin.train import create_dataset, train


SEEDS = (42, 123, 2026)


class ProbeTransform(Dataset):
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, index):
        image, label, metadata = self.dataset[index]
        return self.transform(image), label, metadata


def background_rgb(dataset):
    return np.stack([dataset[i][0][:, :16, :16].mean(dim=(1, 2)).numpy()
                     for i in range(len(dataset))])


def center_background(image):
    color = image[:, :16, :16].mean(dim=(1, 2), keepdim=True)
    return (image - color + 0.5).clamp(0, 1)


def rank1(probe_vectors, probe_labels, gallery_vectors, gallery_labels):
    return float(np.mean(gallery_labels[(probe_vectors @ gallery_vectors.T).argmax(axis=1)]
                         == probe_labels))


def audit_seed(seed: int, epochs: int, output: Path) -> dict:
    config = FindKinConfig(seed=seed, epochs=epochs, output_dir=str(output))
    start = perf_counter()
    history = train(config)["history"]
    training_seconds = perf_counter() - start
    data = create_dataset(config)
    _, val_set, test_set = stratified_identity_split(data, config.train_split, config.val_split, seed)
    val_gallery, val_probes = split_gallery_probes(val_set)
    gallery, probes = split_gallery_probes(test_set)

    trained = FindKinEmbedding.load(output / "findkin_embedding.pt", config.embedding_dim)
    seed_everything(seed)
    random_model = FindKinEmbedding(config.embedding_dim)
    g, gl = build_gallery(trained, gallery)
    q, ql = build_gallery(trained, probes)
    metrics, scores = summarize_retrieval(q, ql, g, gl, config.reject_threshold)
    random_g, _ = build_gallery(random_model, gallery)
    random_q, _ = build_gallery(random_model, probes)
    bg_query, bg_gallery = background_rgb(probes), background_rgb(gallery)
    distances = np.linalg.norm(bg_query[:, None] - bg_gallery[None], axis=2)

    val_g, val_gl = build_gallery(trained, val_gallery)
    val_q, val_ql = build_gallery(trained, val_probes)
    val_pair_labels = val_ql[:, None] == val_gl[None]
    pair_cutoff = select_similarity_threshold(val_q @ val_g.T, val_pair_labels)
    test_pair_labels = ql[:, None] == gl[None]
    test_accepted = scores.astype(np.float64) >= pair_cutoff["threshold"]
    validation_ids = sorted(set(val_ql.tolist()))
    test_ids = sorted(set(ql.tolist()))
    assert not set(config.training_identity_ids) & (set(validation_ids) | set(test_ids))
    assert not set(validation_ids) & set(test_ids)
    assert not set(gallery.indices) & set(probes.indices)
    assert not set(val_gallery.indices) & set(val_probes.indices)

    controls = {}
    rng = torch.Generator().manual_seed(seed)
    for name, transform in (
        ("background_centered", center_background),
        ("grayscale", lambda x: x.mean(dim=0, keepdim=True).expand_as(x)),
    ):
        control_g, _ = build_gallery(trained, ProbeTransform(gallery, transform))
        control_q, _ = build_gallery(trained, ProbeTransform(probes, transform))
        controls[name] = rank1(control_q, ql, control_g, gl)
    for name, transform in (
        ("blur_5x5", lambda x: corruption(x[None], "blur", 5)[0]),
        ("brightness_55pct", lambda x: x * 0.55),
        ("noise_std_0_15", lambda x: (x + 0.15 * torch.randn(x.shape, generator=rng)).clamp(0, 1)),
        ("occlusion", lambda x: corruption(x[None], "occlusion", 2)[0]),
    ):
        control_q, _ = build_gallery(trained, ProbeTransform(probes, transform))
        controls[name] = rank1(control_q, ql, g, gl)

    wrong = np.flatnonzero(gl[scores.argmax(axis=1)] != ql)
    return {
        "seed": seed,
        "train_ids": config.training_identity_ids,
        "val_ids": validation_ids,
        "test_ids": test_ids,
        "test_gallery_indices": gallery.indices,
        "test_probe_indices": probes.indices,
        "training_wall_seconds": training_seconds,
        "history": history,
        "trained_retrieval": metrics,
        "untrained_rank1": rank1(random_q, ql, random_g, gl),
        "background_rgb_rank1": float(np.mean(gl[distances.argmin(axis=1)] == ql)),
        "control_rank1": controls,
        "clean_wrong_query_indices": [probes.indices[i] for i in wrong],
        "pair_threshold_test": {
            "validation_youden": pair_cutoff,
            "test_pair_far": float(test_accepted[~test_pair_labels].mean()),
            "test_pair_frr": float((~test_accepted[test_pair_labels]).mean()),
            "test_genuine_pairs": int(test_pair_labels.sum()),
            "test_impostor_pairs": int((~test_pair_labels).sum()),
        },
        "cpu_latency": measure_latency(trained, image_size=config.image_size, repeats=20),
    }


def plot(results, output):
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (loss, controls) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    for row in results:
        loss.plot([x["epoch"] for x in row["history"]], [x["loss"] for x in row["history"]],
                  "o-", label=str(row["seed"]))
    loss.set(xlabel="Epoch", ylabel="Training cross-entropy", title="Training loss")
    loss.set_xticks([x["epoch"] for x in results[0]["history"]])
    loss.legend(title="Seed")

    label_keys = (
        ("Clean", None), ("Centered", "background_centered"), ("Grayscale", "grayscale"),
        ("Blur", "blur_5x5"), ("Low brightness", "brightness_55pct"),
        ("Noise", "noise_std_0_15"), ("Occlusion", "occlusion"),
    )
    for index, row in enumerate(results):
        values = [row["control_rank1"][key] if key else row["trained_retrieval"]["rank1_accuracy"]
                  for _, key in label_keys]
        positions = np.arange(len(values)) + (index - (len(results) - 1) / 2) * 0.22
        controls.bar(positions, values, width=0.2, label=str(row["seed"]))
    controls.set_xticks(range(len(label_keys)), [label for label, _ in label_keys], rotation=32,
                       ha="right")
    controls.set(ylim=(0, 1.06), ylabel="Rank-1 hit rate", title="Synthetic held-out views")
    fig.savefig(output / "pilot.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    if args.threads < 1 or args.epochs < 1:
        parser.error("Epochs and threads must be positive")
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in SEEDS:
        print(f"Running seed {seed}", flush=True)
        result = audit_seed(seed, args.epochs, args.output / f"seed-{seed}")
        rows.append(result)
        report = {"torch": str(torch.__version__), "numpy": np.__version__,
                  "device": "cpu", "threads": args.threads, "epochs": args.epochs,
                  "dataset": "deterministic synthetic images; population changes with seed",
                  "pair_threshold_scope": "pair verification only; excluded from the demo", "runs": rows}
        (args.output / "metrics.json").write_text(json.dumps(report, indent=2, allow_nan=False),
                                                  encoding="utf-8")
        print(f"Seed {seed} trained in {result['training_wall_seconds']:.1f}s", flush=True)
    plot(rows, args.output)


if __name__ == "__main__":
    main()
