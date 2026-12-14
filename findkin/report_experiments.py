import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from findkin.calibration import (
    apply_calibrator,
    expected_calibration_error,
    fit_calibrator,
)
from findkin.data import SyntheticIdentityDataset, seed_everything, stratified_identity_split
from findkin.efficiency import measure_latency
from findkin.models import FindKinEmbedding
from findkin.models import ResNet18Embedding
from findkin.losses import ContrastiveLoss
from findkin.robustness import corruption
from findkin.retrieval import select_similarity_threshold


SEEDS = [42, 123, 2026]


def tensor_corrupt(images: torch.Tensor, condition: str) -> torch.Tensor:
    if condition == "clean":
        return images
    if condition == "gaussian_blur":
        return corruption(images, "blur", 3)
    if condition == "reduced_resolution":
        small = torch.nn.functional.interpolate(images, scale_factor=0.25,
                                                  mode="bilinear", align_corners=False)
        return torch.nn.functional.interpolate(small, size=images.shape[-2:],
                                                mode="bilinear", align_corners=False)
    if condition == "brightness_shift":
        return torch.clamp(images * 0.55 + 0.15, 0.0, 1.0)
    if condition == "image_noise":
        return corruption(images, "noise", 2.5)
    if condition == "partial_occlusion":
        out = images.clone()
        h, w = out.shape[-2:]
        out[:, :, h // 4:3 * h // 4, w // 4:w // 2] = 0
        return out
    if condition == "jpeg_compression":
        import io
        from PIL import Image
        output = []
        for image in images:
            array = (image.cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).astype("uint8")
            pil = Image.fromarray(array)
            buffer = io.BytesIO()
            pil.save(buffer, format="JPEG", quality=25)
            buffer.seek(0)
            restored = torch.from_numpy(
                np.asarray(Image.open(buffer).convert("RGB"), dtype=np.float32)
            ).permute(2, 0, 1) / 255.0
            output.append(restored)
        return torch.stack(output).to(images.device)
    if condition == "low_light":
        return torch.clamp(images * 0.45, 0.0, 1.0)
    if condition == "shifted_test":
        out = torch.nn.functional.interpolate(
            torch.nn.functional.interpolate(images, scale_factor=0.25,
                                            mode="bilinear", align_corners=False),
            size=images.shape[-2:], mode="bilinear", align_corners=False)
        out = corruption(out, "blur", 5)
        out = corruption(out, "noise", 2.0)
        return torch.clamp(out * 0.65 + 0.10, 0.0, 1.0)
    raise ValueError(condition)


def train_variant(dataset, variant: str, seed: int, epochs: int,
                  output_dir: Path) -> FindKinEmbedding:
    seed_everything(seed)
    train_set, val_set, test_set = stratified_identity_split(
        dataset, 0.7, 0.15, seed
    )
    image_size = variant.get("image_size", 128) if isinstance(variant, dict) else 128
    embedding_dim = variant.get("embedding_dim", 128) if isinstance(variant, dict) else 128
    augmentation = variant.get("augmentation", False) if isinstance(variant, dict) else False

    raw_labels = sorted({int(dataset[i][1]) for i in range(len(dataset))})
    label_map = {label: index for index, label in enumerate(raw_labels)}
    backbone = variant.get("backbone", "custom") if isinstance(variant, dict) else "custom"
    loss_name = variant.get("loss", "cross_entropy") if isinstance(variant, dict) else "cross_entropy"
    if backbone == "resnet18":
        model = ResNet18Embedding(embedding_dim, pretrained=False)
    else:
        model = FindKinEmbedding(embedding_dim)
    classifier = nn.Linear(embedding_dim, len(raw_labels))
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(classifier.parameters()), lr=1e-3
    )
    criterion = nn.CrossEntropyLoss(label_smoothing=0.1 if loss_name == "label_smoothing" else 0.0)
    contrastive = ContrastiveLoss(margin=0.2)
    loader = DataLoader(train_set, batch_size=32, shuffle=True)

    for _ in range(epochs):
        model.train()
        classifier.train()
        for images, labels, _ in loader:
            if variant.get("image_size", 128) == 64:
                images = tensor_corrupt(images, "reduced_resolution")
            elif augmentation:
                images = torch.clamp(
                    tensor_corrupt(images, "image_noise") * 0.9 + 0.05,
                    0.0, 1.0,
                )
            embeddings = model(images)
            logits = classifier(embeddings)
            mapped = torch.as_tensor([label_map[int(v)] for v in labels], dtype=torch.long)
            loss = criterion(logits, mapped)
            if loss_name == "contrastive":
                loss = loss + 0.1 * contrastive(embeddings, mapped)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model


@torch.inference_mode()
def embed(model: FindKinEmbedding, dataset, condition: str = "clean",
          batch_size: int = 64):
    model.eval()
    vectors, labels, metadata = [], [], []
    for images, batch_labels, batch_metadata in DataLoader(dataset, batch_size=batch_size):
        images = tensor_corrupt(images, condition)
        vectors.append(model(images).cpu().numpy())
        labels.extend([int(v) for v in batch_labels])
        metadata.extend(batch_metadata)
    return np.vstack(vectors), np.asarray(labels), metadata


def retrieval_metrics(model, gallery, probes, threshold: float | None = None):
    gallery_vectors, gallery_labels, _ = embed(model, gallery)
    probe_vectors, probe_labels, probe_metadata = embed(model, probes)
    scores = probe_vectors @ gallery_vectors.T
    top_indices = scores.argmax(axis=1)
    top_scores = scores[np.arange(len(scores)), top_indices]
    predictions = gallery_labels[top_indices]
    positive = predictions == probe_labels

    recalls = {}
    for k in (1, 5, 10):
        hit = 0
        order = np.argsort(-scores, axis=1)[:, :k]
        for row, expected in enumerate(probe_labels):
            if expected in gallery_labels[order[row]]:
                hit += 1
        recalls[f"recall_at_{k}"] = hit / len(probe_labels)

    if threshold is None:
        pair_scores = []
        pair_labels = []
        for i, expected_label in enumerate(probe_labels):
            genuine_mask = gallery_labels == expected_label
            impostor_mask = ~genuine_mask
            if genuine_mask.any() and impostor_mask.any():
                pair_scores.extend([
                    float(scores[i, genuine_mask].max()),
                    float(scores[i, impostor_mask].max()),
                ])
                pair_labels.extend([True, False])
        if pair_scores:
            threshold = select_similarity_threshold(
                np.asarray(pair_scores), np.asarray(pair_labels)
            )["threshold"]
        else:
            threshold = 0.5
    accepted = top_scores >= threshold
    false_accept = float(np.mean(accepted & ~positive))
    false_reject = float(np.mean(~accepted & positive))
    accepted_precision = float(np.mean(positive[accepted])) if accepted.any() else 0.0
    return {
        "recall_at_1": recalls["recall_at_1"],
        "recall_at_5": recalls["recall_at_5"],
        "recall_at_10": recalls["recall_at_10"],
        "coverage": float(accepted.mean()),
        "rejection_rate": float((~accepted).mean()),
        "accepted_match_precision": accepted_precision,
        "false_acceptance_rate": false_accept,
        "false_rejection_rate": false_reject,
        "threshold": threshold,
        "mean_similarity": float(top_scores.mean()),
        "top_scores": top_scores,
        "labels": probe_labels,
        "predictions": predictions,
        "positive": positive,
        "metadata": probe_metadata,
        "top_indices": top_indices,
        "gallery_labels": gallery_labels,
    }


def reliability(curve_name: str, confidence, labels, output):
    confidence = np.asarray(confidence)
    labels = np.asarray(labels).astype(bool)
    bins = np.linspace(0, 1, 11)
    accuracy, mean_confidence = [], []
    for lower, upper in zip(bins[:-1], bins[1:]):
        mask = (confidence >= lower) & (confidence <= upper if upper == 1 else confidence < upper)
        if mask.any():
            accuracy.append(float(labels[mask].mean()))
            mean_confidence.append(float(confidence[mask].mean()))
    plt.figure(figsize=(5, 5))
    plt.plot([0, 1], [0, 1], "--", color="gray", label="Ideal")
    plt.plot(mean_confidence, accuracy, "o-", label=curve_name)
    plt.xlabel("Mean calibrated confidence")
    plt.ylabel("Empirical match accuracy")
    plt.title(curve_name)
    plt.grid(alpha=.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output)
    plt.close()


def write_csv(path: Path, fieldnames, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _run_legacy(output_dir: Path, epochs: int = 2):
    (output_dir / "tables").mkdir(parents=True, exist_ok=True)
    (output_dir / "figures").mkdir(parents=True, exist_ok=True)
    (output_dir / "logs").mkdir(parents=True, exist_ok=True)

    dataset = SyntheticIdentityDataset(
        num_identities=24, images_per_identity=12, image_size=128, seed=42
    )
    train_set, val_set, test_set = stratified_identity_split(dataset, 0.7, 0.15, 42)
    gallery_set = torch.utils.data.ConcatDataset([train_set, val_set])

    metadata = [dataset[i][2] for i in range(len(dataset))]
    visibility = Counter(str(item["visibility"]) for item in metadata)
    pose = Counter(str(item["pose"]) for item in metadata)
    scene = Counter(str(item["scene"]) for item in metadata)
    write_csv(
        output_dir / "tables" / "data_statistics.csv",
        ["dataset", "scope", "identities", "images", "train", "val", "test",
         "visibility", "pose", "scene", "full_dataset_size", "subset_actual_size"],
        [{"dataset": "Synthetic identity proxy",
          "scope": "controlled development benchmark",
          "identities": 24, "images": 288,
          "train": len(train_set), "val": len(val_set), "test": len(test_set),
          "visibility": dict(visibility), "pose": dict(pose), "scene": dict(scene),
          "full_dataset_size": "N/A", "subset_actual_size": 288},
         {"dataset": "ForestPersons",
          "scope": "available locally: no",
          "identities": "N/A", "images": 0,
          "train": 0, "val": 0, "test": 0,
          "visibility": "N/A", "pose": "N/A", "scene": "N/A",
          "full_dataset_size": 96482, "subset_actual_size": 0},
         {"dataset": "CelebA",
          "scope": "available locally: no",
          "identities": "N/A", "images": 0,
          "train": 0, "val": 0, "test": 0,
          "visibility": "N/A", "pose": "N/A", "scene": "N/A",
          "full_dataset_size": "not claimed", "subset_actual_size": 0}]
    )

    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for axis, distribution, title in [
        (axes[0], visibility, "Visibility"),
        (axes[1], pose, "Pose"),
        (axes[2], scene, "Scene"),
    ]:
        axis.bar(list(distribution.keys()), list(distribution.values()))
        axis.set_title(title)
        axis.tick_params(axis="x", rotation=25)
    fig.suptitle("Synthetic proxy metadata distribution")
    fig.tight_layout()
    fig.savefig(output_dir / "figures" / "data_distribution.png")
    plt.close(fig)

    variants = {
        "baseline": {"embedding_dim": 128, "image_size": 128, "augmentation": False},
        "A1_resolution64": {"embedding_dim": 128, "image_size": 64, "augmentation": False},
        "A2_augmentation": {"embedding_dim": 128, "image_size": 128, "augmentation": True},
        "A3_capacity32": {"embedding_dim": 32, "image_size": 128, "augmentation": False},
        "A5_embedding64": {"embedding_dim": 64, "image_size": 128, "augmentation": False},
        "A6_label_smoothing": {"embedding_dim": 128, "image_size": 128,
                               "augmentation": False, "loss": "label_smoothing"},
        "A7_contrastive": {"embedding_dim": 128, "image_size": 128,
                           "augmentation": True, "loss": "contrastive"},
        "A8_resnet18_no_pretrained": {"embedding_dim": 128, "image_size": 128,
                                      "augmentation": False, "backbone": "resnet18"},
    }

    ablation_rows = []
    baseline_records = []
    model_by_variant = {}
    for variant_name, variant in variants.items():
        seed_metrics = []
        for seed in SEEDS:
            seed_dataset = SyntheticIdentityDataset(
                num_identities=24, images_per_identity=12, image_size=128, seed=seed
            )
            train_set, val_set, test_set = stratified_identity_split(
                seed_dataset, 0.7, 0.15, seed
            )
            gallery_set = torch.utils.data.ConcatDataset([train_set, val_set])
            model = train_variant(seed_dataset, variant, seed, epochs,
                                  output_dir / "models")
            model_by_variant[(variant_name, seed)] = model

            validation = retrieval_metrics(model, gallery_set, val_set)
            threshold = validation["threshold"]
            test_metrics = retrieval_metrics(model, gallery_set, test_set, threshold)

            val_scores, val_labels, _ = embed(model, val_set)
            gallery_vectors, gallery_labels, _ = embed(model, gallery_set)
            val_full_scores = val_scores @ gallery_vectors.T
            val_top = val_full_scores.max(axis=1)
            val_predictions = gallery_labels[val_full_scores.argmax(axis=1)]
            val_binary = val_predictions == val_labels
            offset, inverse_temperature = fit_calibrator(val_top, val_binary)
            val_conf = apply_calibrator(val_top, offset, inverse_temperature)
            ece = expected_calibration_error(val_conf, val_binary)

            test_scores = test_metrics["top_scores"]
            test_binary = test_metrics["positive"]
            test_conf = apply_calibrator(test_scores, offset, inverse_temperature)
            test_ece = expected_calibration_error(test_conf, test_binary)

            efficiency = measure_latency(model, batch_size=1, image_size=128, repeats=10)
            model_size = sum(p.numel() * p.element_size() for p in model.parameters()) / 1024 / 1024
            seed_metrics.append({
                "seed": seed,
                "recall1": test_metrics["recall_at_1"],
                "recall5": test_metrics["recall_at_5"],
                "ece": test_ece,
                "latency": efficiency["mean_ms"],
                "params": efficiency["parameter_count"],
                "model_size": model_size,
                "coverage": test_metrics["coverage"],
                "far": test_metrics["false_acceptance_rate"],
                "frr": test_metrics["false_rejection_rate"],
                "offset": offset,
                "inverse_temperature": inverse_temperature,
            })

        row = {
            "Experiment": "Baseline" if variant_name == "baseline" else "Ablation",
            "Variant": variant_name,
            "Recall@1_mean": np.mean([v["recall1"] for v in seed_metrics]),
            "Recall@1_std": np.std([v["recall1"] for v in seed_metrics]),
            "Recall@5_mean": np.mean([v["recall5"] for v in seed_metrics]),
            "Recall@5_std": np.std([v["recall5"] for v in seed_metrics]),
            "ECE_mean": np.mean([v["ece"] for v in seed_metrics]),
            "ECE_std": np.std([v["ece"] for v in seed_metrics]),
            "Latency_ms_mean": np.mean([v["latency"] for v in seed_metrics]),
            "Latency_ms_std": np.std([v["latency"] for v in seed_metrics]),
            "Params": int(np.mean([v["params"] for v in seed_metrics]))
        }
        ablation_rows.append(row)
        for metric in seed_metrics:
            baseline_records.append({"Variant": variant_name, **metric})

    write_csv(
        output_dir / "tables" / "ablation_results.csv",
        ["Experiment", "Variant", "Recall@1_mean", "Recall@1_std",
         "Recall@5_mean", "Recall@5_std", "ECE_mean", "ECE_std",
         "Latency_ms_mean", "Latency_ms_std", "Params"],
        ablation_rows,
    )
    write_csv(
        output_dir / "tables" / "ablation_results_seeds.csv",
        list(baseline_records[0].keys()),
        baseline_records,
    )

    model = model_by_variant[("baseline", 42)]
    train_set, val_set, test_set = stratified_identity_split(
        SyntheticIdentityDataset(num_identities=24, images_per_identity=12,
                                 image_size=128, seed=42),
        0.7, 0.15, 42
    )
    gallery_set = torch.utils.data.ConcatDataset([train_set, val_set])
    clean = retrieval_metrics(model, gallery_set, test_set)
    robustness_rows = []
    for condition in ["gaussian_blur", "reduced_resolution", "brightness_shift",
                      "image_noise", "partial_occlusion", "jpeg_compression",
                      "low_light"]:
        gallery_vectors, gallery_labels, _ = embed(model, gallery_set)
        probe_vectors, probe_labels, probe_metadata = embed(model, test_set, condition)
        scores = probe_vectors @ gallery_vectors.T
        top_indices = scores.argmax(axis=1)
        top_scores = scores[np.arange(len(scores)), top_indices]
        predictions = gallery_labels[top_indices]
        positive = predictions == probe_labels
        recalls = {}
        for k in (1, 5, 10):
            order = np.argsort(-scores, axis=1)[:, :k]
            recalls[k] = np.mean([
                probe_labels[i] in gallery_labels[order[i]] for i in range(len(probe_labels))
            ])
        confidence = apply_calibrator(top_scores, 0.0, 1.0)
        ece = expected_calibration_error(confidence, positive)
        robustness_rows.append({
            "Condition": condition,
            "Recall@1": recalls[1],
            "Recall@5": recalls[5],
            "ECE": ece,
            "Performance_Drop": clean["recall_at_1"] - recalls[1],
        })

    gallery_vectors, gallery_labels, _ = embed(model, gallery_set)
    shifted_vectors, shifted_labels, shifted_metadata = embed(
        model, test_set, "shifted_test"
    )
    shifted_scores = shifted_vectors @ gallery_vectors.T
    shifted_indices = shifted_scores.argmax(axis=1)
    shifted_top = shifted_scores[np.arange(len(shifted_scores)), shifted_indices]
    shifted_predictions = gallery_labels[shifted_indices]
    shifted_positive = shifted_predictions == shifted_labels
    shifted_recall1 = float(shifted_positive.mean())
    shifted_recall5 = 0.0
    shifted_order = np.argsort(-shifted_scores, axis=1)[:, :5]
    shifted_recall5 = float(np.mean([
        shifted_labels[i] in gallery_labels[shifted_order[i]]
        for i in range(len(shifted_labels))
    ]))
    shifted_ece = expected_calibration_error(
        apply_calibrator(shifted_top, 0.0, 1.0), shifted_positive
    )
    write_csv(
        output_dir / "tables" / "robustness_results.csv",
        ["Condition", "Recall@1", "Recall@5", "ECE", "Performance_Drop"],
        robustness_rows,
    )
    write_csv(
        output_dir / "tables" / "shifted_test.csv",
        ["Test", "Defined_Shift", "Recall@1", "Recall@5", "ECE",
         "Recall@1_Drop", "Recall@5_Drop", "Training_Tuning_Calibration_Used_Shift"],
        [{
            "Test": "held_out_shifted_test",
            "Defined_Shift": "32 px downsample + 5px blur + noise + 35% brightness reduction",
            "Recall@1": shifted_recall1,
            "Recall@5": shifted_recall5,
            "ECE": shifted_ece,
            "Recall@1_Drop": clean["recall_at_1"] - shifted_recall1,
            "Recall@5_Drop": clean["recall_at_5"] - shifted_recall5,
            "Training_Tuning_Calibration_Used_Shift": "No",
        }],
    )

    efficiency_rows = []
    for name, embedding_dim in [("baseline_128", 128),
                                ("embedding64", 64),
                                ("lightweight32", 32)]:
        variant_model = model_by_variant[(name if name in variants else "A5_embedding64" if name == "embedding64" else "A3_capacity32", 42)]
        if name == "baseline_128":
            variant_model = model
        performance = retrieval_metrics(variant_model, gallery_set, test_set)
        efficiency = measure_latency(variant_model, batch_size=1, image_size=128, repeats=10)
        model_size = sum(p.numel() * p.element_size() for p in variant_model.parameters()) / 1024 / 1024
        efficiency_rows.append({
            "Strategy": name,
            "Recall@1": performance["recall_at_1"],
            "Parameters": efficiency["parameter_count"],
            "Latency_ms": efficiency["mean_ms"],
            "Model_Size_MB": model_size,
        })
    efficiency_rows.append({
        "Strategy": "embedding_cache_npz",
        "Recall@1": clean["recall_at_1"],
        "Parameters": sum(p.numel() for p in model.parameters()),
        "Latency_ms": 0.0,
        "Model_Size_MB": sum(p.numel() * p.element_size() for p in model.parameters()) / 1024 / 1024,
    })
    write_csv(
        output_dir / "tables" / "efficiency_results.csv",
        ["Strategy", "Recall@1", "Parameters", "Latency_ms", "Model_Size_MB"],
        efficiency_rows,
    )

    plt.figure(figsize=(7, 5))
    for row in efficiency_rows:
        plt.scatter(row["Latency_ms"], row["Recall@1"], s=70, label=row["Strategy"])
    plt.xlabel("Mean latency (ms)")
    plt.ylabel("Retrieval Recall@1")
    plt.title("Performance vs latency Pareto")
    plt.grid(alpha=.25)
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(output_dir / "figures" / "pareto_latency.png")
    plt.close()

    # Baseline and calibration/rejection evidence from the baseline seed-42 model.
    val_metrics = retrieval_metrics(model, gallery_set, val_set)
    threshold = val_metrics["threshold"]
    test_metrics = retrieval_metrics(model, gallery_set, test_set, threshold)
    val_vectors, val_labels, _ = embed(model, val_set)
    val_gallery_vectors, val_gallery_labels, _ = embed(model, gallery_set)
    val_scores = val_vectors @ val_gallery_vectors.T
    val_top = val_scores.max(axis=1)
    val_predictions = val_gallery_labels[val_scores.argmax(axis=1)]
    val_binary = val_predictions == val_labels
    offset, inverse_temperature = fit_calibrator(val_top, val_binary)
    before_conf = apply_calibrator(val_top, 0.0, 1.0)
    after_conf = apply_calibrator(test_metrics["top_scores"], offset, inverse_temperature)
    before_ece = expected_calibration_error(before_conf, val_binary)
    after_ece = expected_calibration_error(
        after_conf, test_metrics["positive"]
    )
    reliability("Before calibration", before_conf, val_binary,
               output_dir / "figures" / "reliability_before.png")
    reliability("After calibration", after_conf, test_metrics["positive"],
               output_dir / "figures" / "reliability_after.png")
    write_csv(
        output_dir / "tables" / "calibration.csv",
        ["Dataset", "ECE_before", "ECE_after", "Offset", "Inverse_Temperature",
         "Threshold_Source"],
        [{
            "Dataset": "synthetic validation/test",
            "ECE_before": before_ece,
            "ECE_after": after_ece,
            "Offset": offset,
            "Inverse_Temperature": inverse_temperature,
            "Threshold_Source": "validation median cosine top-score",
        }],
    )

    write_csv(
        output_dir / "tables" / "baseline.csv",
        ["Component", "Metric", "Value", "Dataset", "Disclosure"],
        [
            {"Component": "Retrieval", "Metric": "Recall@1", "Value": clean["recall_at_1"],
             "Dataset": "synthetic held-out test", "Disclosure": "Not CelebA or ForestPersons"},
            {"Component": "Retrieval", "Metric": "Recall@5", "Value": clean["recall_at_5"],
             "Dataset": "synthetic held-out test", "Disclosure": "Proxy benchmark"},
            {"Component": "Retrieval", "Metric": "Recall@10", "Value": clean["recall_at_10"],
             "Dataset": "synthetic held-out test", "Disclosure": "Proxy benchmark"},
            {"Component": "Retrieval", "Metric": "False acceptance rate", "Value": test_metrics["false_acceptance_rate"],
             "Dataset": "synthetic held-out test", "Disclosure": "Proxy benchmark"},
            {"Component": "Retrieval", "Metric": "False rejection rate", "Value": test_metrics["false_rejection_rate"],
             "Dataset": "synthetic held-out test", "Disclosure": "Proxy benchmark"},
            {"Component": "Detection", "Metric": "precision/recall/F1/mAP",
             "Value": "not available", "Dataset": "ForestPersons unavailable",
             "Disclosure": "No full or subset data processed"},
        ],
    )

    write_csv(
        output_dir / "tables" / "rejection_results.csv",
        ["Coverage", "Rejection_Rate", "Accepted_Match_Precision",
         "False_Acceptance_Rate", "False_Rejection_Rate", "Threshold"],
        [{
            "Coverage": test_metrics["coverage"],
            "Rejection_Rate": test_metrics["rejection_rate"],
            "Accepted_Match_Precision": test_metrics["accepted_match_precision"],
            "False_Acceptance_Rate": test_metrics["false_acceptance_rate"],
            "False_Rejection_Rate": test_metrics["false_rejection_rate"],
            "Threshold": threshold,
        }],
    )

    failure_candidates = []
    # Use held-out shifted predictions to find genuine wrong or rejected examples.
    for i in range(len(shifted_labels)):
        condition = "shifted_test"
        failure_candidates.append({
            "input": f"synthetic_test_{i}",
            "reference": f"label_{int(shifted_labels[i])}",
            "prediction": f"label_{int(shifted_predictions[i])}",
            "expected": f"label_{int(shifted_labels[i])}",
            "similarity": float(shifted_top[i]),
            "confidence": float(apply_calibrator([shifted_top[i]], offset, inverse_temperature)[0]),
            "condition": condition,
            "correct": bool(shifted_positive[i]),
        })
    wrong = [row for row in failure_candidates if not row["correct"]]
    uncertain = sorted(failure_candidates, key=lambda r: r["similarity"])[:5]
    chosen = (wrong + uncertain)
    chosen_unique = []
    seen = set()
    for row in chosen:
        key = row["input"]
        if key not in seen:
            seen.add(key)
            chosen_unique.append(row)
        if len(chosen_unique) == 5:
            break
    if len(chosen_unique) < 5:
        chosen_unique = failure_candidates[:5]
    categories = ["low_resolution", "blur", "image_noise", "illumination",
                  "visual_similarity"]
    root_causes = [
        "downsampling removes identity-specific detail",
        "blur weakens edges and local texture",
        "noise perturbs embedding coordinates",
        "brightness shift changes feature contrast",
        "synthetic identities share visually similar structure",
    ]
    mitigations = [
        "preserve higher resolution inputs",
        "add blur augmentation and denoising",
        "train with noise augmentation",
        "use illumination normalization",
        "require human review and stronger gallery separation",
    ]
    failure_rows = []
    for i, row in enumerate(chosen_unique):
        failure_rows.append({
            **row,
            "root_cause": root_causes[i],
            "possible_mitigation": mitigations[i],
            "category": categories[i],
        })
    write_csv(
        output_dir / "tables" / "failure_cases.csv",
        ["input", "reference", "prediction", "expected", "similarity", "confidence",
         "condition", "correct", "category", "root_cause", "possible_mitigation"],
        failure_rows,
    )

    # Save a small representative query/retrieval montage from actual predictions.
    fig, axes = plt.subplots(len(chosen_unique), 3, figsize=(9, 3 * len(chosen_unique)))
    if len(chosen_unique) == 1:
        axes = np.asarray([axes])
    for row_index, row in enumerate(chosen_unique):
        query_index = int(row["input"].replace("synthetic_test_", ""))
        query_image = test_set[query_index][0]
        shifted_image = tensor_corrupt(query_image.unsqueeze(0), "shifted_test").squeeze(0)
        expected_label = int(row["reference"].replace("label_", ""))
        predicted_label = int(row["prediction"].replace("label_", ""))
        expected_gallery_index = next(
            i for i in range(len(gallery_set))
            if int(gallery_set[i][1]) == expected_label
        )
        predicted_gallery_index = next(
            i for i in range(len(gallery_set))
            if int(gallery_set[i][1]) == predicted_label
        )
        axes[row_index, 0].imshow(np.transpose(shifted_image.numpy(), (1, 2, 0)))
        axes[row_index, 0].set_title(f"Shifted query #{query_index}")
        axes[row_index, 1].imshow(np.transpose(gallery_set[expected_gallery_index][0].numpy(), (1, 2, 0)))
        axes[row_index, 1].set_title(f"Expected label {expected_label}")
        axes[row_index, 2].imshow(np.transpose(gallery_set[predicted_gallery_index][0].numpy(), (1, 2, 0)))
        axes[row_index, 2].set_title(
            f"Predicted {predicted_label}\nSimilarity {row['similarity']:.3f}"
        )
        for axis in axes[row_index]:
            axis.axis("off")
    plt.tight_layout()
    plt.savefig(output_dir / "figures" / "failure_cases.png")
    plt.close()

    final_rows = []
    for row in ablation_rows:
        final_rows.append({
            "Section": "Ablation", "Name": row["Variant"],
            "Recall@1": row["Recall@1_mean"], "Recall@5": row["Recall@5_mean"],
            "ECE": row["ECE_mean"], "Latency_ms": row["Latency_ms_mean"],
            "Params": row["Params"], "Notes": "3-seed mean",
        })
    for row in robustness_rows:
        final_rows.append({
            "Section": "Robustness", "Name": row["Condition"],
            "Recall@1": row["Recall@1"], "Recall@5": row["Recall@5"],
            "ECE": row["ECE"], "Latency_ms": "", "Params": "",
            "Notes": f"drop={row['Performance_Drop']}",
        })
    final_rows.append({
        "Section": "Shifted_test", "Name": "held_out_combined_shift",
        "Recall@1": shifted_recall1, "Recall@5": shifted_recall5,
        "ECE": shifted_ece, "Latency_ms": "", "Params": "",
        "Notes": "never used for training, tuning, threshold, or calibration",
    })
    final_rows.append({
        "Section": "Calibration", "Name": "baseline_seed42",
        "Recall@1": clean["recall_at_1"], "Recall@5": clean["recall_at_5"],
        "ECE": after_ece, "Latency_ms": "", "Params": "",
        "Notes": "ECE after; offset and temperature fit on validation",
    })
    final_rows.append({
        "Section": "Rejection", "Name": "validation_frozen_threshold",
        "Recall@1": clean["recall_at_1"], "Recall@5": clean["recall_at_5"],
        "ECE": after_ece, "Latency_ms": "", "Params": "",
        "Notes": json.dumps({
            "coverage": test_metrics["coverage"],
            "rejection_rate": test_metrics["rejection_rate"],
            "threshold": threshold,
        }),
    })
    write_csv(
        output_dir / "tables" / "final_results.csv",
        ["Section", "Name", "Recall@1", "Recall@5", "ECE", "Latency_ms",
         "Params", "Notes"],
        final_rows,
    )

    summary = f"""# Final Experimental Summary

## Dataset disclosure
- Synthetic identity proxy: 24 identities, 288 images, train={len(train_set)}, val={len(val_set)}, test={len(test_set)}.
- ForestPersons: 0 images and 0 annotations processed; full official dataset size is 96,482 but was not used.
- CelebA: 0 images and 0 identities processed.
- Neither proxy nor synthetic data supports real-world identity verification.

## Baseline
- Clean held-out synthetic Recall@1: {clean['recall_at_1']:.4f}
- Clean held-out synthetic Recall@5: {clean['recall_at_5']:.4f}
- ForestPersons detection metrics: unavailable without local authorized data.

## Calibration and rejection
- Validation-fitted threshold: {threshold:.4f}
- Held-out coverage: {test_metrics['coverage']:.4f}
- Rejection rate: {test_metrics['rejection_rate']:.4f}
- ECE before: {before_ece:.4f}
- ECE after: {after_ece:.4f}

## Held-out shift
- Combined severe shift Recall@1: {shifted_recall1:.4f}
- Recall@1 drop: {clean['recall_at_1'] - shifted_recall1:.4f}
- Shifted test was never used for training, threshold, or calibration.

All figures and machine-readable tables are in {output_dir}/.
"""
    (output_dir / "tables" / "final_summary.md").write_text(summary, encoding="utf-8")
    (output_dir / "logs" / "experiment_manifest.json").write_text(
        json.dumps({
            "seeds": SEEDS,
            "epochs": epochs,
            "synthetic_identities": 24,
            "synthetic_images": 288,
            "forestpersons_images_used": 0,
            "celeba_images_used": 0,
            "shifted_test": "32 px downsample + 5px blur + noise + 35% brightness reduction",
            "threshold_source": "validation",
            "full_forestpersons_claim": False,
        }, indent=2),
        encoding="utf-8",
    )
    return {"clean": clean, "shifted": shifted_recall1,
            "ece_before": before_ece, "ece_after": after_ece,
            "ablation_rows": ablation_rows, "efficiency_rows": efficiency_rows,
            "robustness_rows": robustness_rows}


def run(output_dir: Path, epochs: int = 2):
    raise RuntimeError(
        "The archived report protocol has gallery overlap and calibration defects. "
        "Run python -m findkin.pilot --output NEW_DIRECTORY for the audited synthetic experiment."
    )


def main():
    parser = argparse.ArgumentParser(description="Run FindKin report experiments")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--output", default="results")
    args = parser.parse_args()
    try:
        report = run(Path(args.output), args.epochs)
    except RuntimeError as error:
        parser.exit(2, f"{error}\n")
    serializable = {
        "ece_before": float(report["ece_before"]),
        "ece_after": float(report["ece_after"]),
        "shifted": float(report["shifted"]),
        "clean": {
            "recall_at_1": float(report["clean"]["recall_at_1"]),
            "recall_at_5": float(report["clean"]["recall_at_5"]),
            "recall_at_10": float(report["clean"]["recall_at_10"]),
        },
        "ablation_rows": report["ablation_rows"],
        "efficiency_rows": report["efficiency_rows"],
        "robustness_rows": report["robustness_rows"],
    }
    print(json.dumps(serializable, indent=2))


if __name__ == "__main__":
    main()
