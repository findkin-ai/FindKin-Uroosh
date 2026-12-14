"""Paired uncertainty estimates from saved FEI and Flowers predictions."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


SEED = 34126
DRAWS = 10000
FLOWERS = Path("outputs/quality-study/flower-quality-followup-v2")
FEI = Path("outputs/fei-capture-condition/v2-comparison")
FEI_MANIFEST = Path("data/manifests/fei_capture_condition_v1.json")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def cluster_confusions(rows, classes):
    clusters = sorted({cluster for cluster, _, _ in rows})
    group = {value: i for i, value in enumerate(clusters)}
    labels = {value: i for i, value in enumerate(classes)}
    result = np.zeros((len(clusters), len(classes), len(classes)), dtype=np.int64)
    for cluster, actual, predicted in rows:
        result[group[cluster], labels[actual], labels[predicted]] += 1
    if not (result.sum(axis=2) == 1).all():
        raise ValueError("Expected one specimen per class per original or subject")
    return clusters, result


def scores(matrices):
    diagonal = np.diagonal(matrices, axis1=-2, axis2=-1)
    denominator = matrices.sum(axis=-2) + matrices.sum(axis=-1)
    f1 = np.divide(2 * diagonal, denominator, out=np.zeros_like(diagonal, dtype=float),
                   where=denominator > 0).mean(axis=-1)
    return np.stack((diagonal.sum(axis=-1) / matrices.sum(axis=(-2, -1)), f1), axis=-1)


def compare(left, right):
    if left[0] != right[0]:
        raise ValueError("Paired comparisons require identical original or subject IDs")
    first, second = left[1], right[1]
    count = len(first)
    counts = np.random.default_rng(SEED).multinomial(count, np.full(count, 1 / count), size=DRAWS)
    pooled_left = np.einsum("dn,nij->dij", counts, first)
    pooled_right = np.einsum("dn,nij->dij", counts, second)
    observed = scores(first.sum(axis=0)) - scores(second.sum(axis=0))
    bounds = np.percentile(scores(pooled_left) - scores(pooled_right), (2.5, 97.5), axis=0).T
    return {"clusters": count, **{
        metric: {"difference": float(observed[i]), "percentile_95_interval": bounds[i].tolist()}
        for i, metric in enumerate(("accuracy", "macro_f1"))
    }}


def flower_results():
    prediction_path = FLOWERS / "predictions.json"
    saved = read(FLOWERS / "metrics.json")
    predictions = read(prediction_path)
    arrays = {}
    for model, partitions in predictions.items():
        for role, rows in partitions.items():
            arrays[model, role] = cluster_confusions(
                [(row["source"], row["label"], row["predicted"]) for row in rows], saved["labels"],
            )
            confusions = arrays[model, role][1].sum(axis=0)
            if not np.array_equal(confusions, saved["models"][model][role]["confusion"]):
                raise ValueError(f"Confusion matrix mismatch: {model}/{role}")
    return {"prediction_sha256": digest(prediction_path),
            "standard": {"Statistics minus MobileNetV3-Small": compare(
                arrays["Statistical baseline", "test"], arrays["MobileNetV3-Small", "test"])},
            "shift": {f"Texture CNN minus {name}": compare(arrays["Texture CNN", "shift"], arrays[name, "shift"])
                      for name in ("Statistical baseline", "ResNet18", "EfficientNet-B0", "MobileNetV3-Small")},
            "paired_shift_minus_matched": {
                name: compare(arrays[name, "shift"], arrays[name, "shift_matched"]) for name in predictions
            }}


def fei_results():
    prediction_path = FEI / "predictions.csv"
    if digest(FEI_MANIFEST) != read(FEI / "config.json")["manifest_sha256"]:
        raise ValueError("FEI manifest does not match the archived experiment")
    manifest = read(FEI_MANIFEST)["records"]
    samples = {f"F{row['fold'] + 1}-{i:03}": row for i, row in enumerate(manifest, start=1)}
    labels = read(FEI / "metrics.json")["class_order"]
    models = {}
    with prediction_path.open(newline="", encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            source = samples[row["sample"]]
            if row["true_slot"] != source["slot"] or int(row["fold"]) != source["fold"] + 1:
                raise ValueError("FEI labels or fold disagree with the bound manifest")
            models.setdefault(row["model"], []).append(
                (source["group"], source["slot"], row["predicted_slot"]),
            )
    arrays = {name: cluster_confusions(rows, labels) for name, rows in models.items()}
    return {"prediction_sha256": digest(prediction_path),
            "CNN minus histogram": compare(arrays["lighting_cnn"], arrays["luminance_histogram"]),
            "CNN minus mean luminance": compare(arrays["lighting_cnn"], arrays["mean_luminance"])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="New JSON path")
    path = parser.parse_args().output
    report = {"seed": SEED, "bootstrap_draws": DRAWS,
              "scope": "Paired cluster bootstrap; fixed trained models, exploratory comparisons, no multiplicity adjustment",
              "flowers": flower_results(), "fei": fei_results()}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2)
        stream.write("\n")
    print(f"Verified saved confusion counts and wrote paired comparisons to {path}")


if __name__ == "__main__":
    main()
