"""Prepare or run a standalone FEI capture-slot classification pilot."""
import argparse
from collections import Counter
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from random import Random
import re

from PIL import Image


DEFAULT_ROOT = Path("data/raw/fei_original_images_part1")
DEFAULT_MANIFEST = Path("data/manifests/fei_capture_condition_v1.json")
PROTOCOL = "fei-capture-condition-v1"
SLOTS = ("13", "14")
SEED = 42
FOLDS = 5
NAME = re.compile(r"([0-9]{1,4})-(13|14)\.jpg")


def write_new(path, payload):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")


def source_file(root, name):
    path = (root / name).resolve(strict=True)
    if path.parent != root or not path.is_file():
        raise ValueError(f"Expected a regular image in the extracted root: {name!r}")
    return path


def prepare(root, path):
    rows = []
    for file in sorted(root.iterdir()):
        match = NAME.fullmatch(file.name)
        if match:
            subject, slot = match.groups()
            payload = source_file(root, file.name).read_bytes()
            rows.append({"file": file.name, "group": int(subject), "slot": slot,
                         "sha256": sha256(payload).hexdigest()})
    groups = list(range(1, 51))
    Random(SEED).shuffle(groups)
    fold_by_group = {group: index % FOLDS for index, group in enumerate(groups)}
    for row in rows:
        if row["group"] not in fold_by_group:
            raise ValueError("Unexpected subject number")
        row["fold"] = fold_by_group[row["group"]]
    manifest = {"protocol": PROTOCOL, "seed": SEED, "records": rows}
    check_records(manifest)
    write_new(path, manifest)
    print(f"Prepared {len(rows)} samples in {FOLDS} grouped folds at {path}")


def check_records(manifest):
    if manifest["protocol"] != PROTOCOL or manifest["seed"] != SEED:
        raise ValueError("Unexpected manifest protocol")
    rows = manifest["records"]
    expected_pairs = {(group, slot) for group in range(1, 51) for slot in SLOTS}
    if len(rows) != len(expected_pairs) or {(r["group"], r["slot"]) for r in rows} != expected_pairs:
        raise ValueError("Expected one image per capture slot for every subject")
    if len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Duplicate image hashes in manifest")
    expected_roles = Counter({(fold, slot): 10 for fold in range(FOLDS) for slot in SLOTS})
    if Counter((r["fold"], r["slot"]) for r in rows) != expected_roles:
        raise ValueError("Expected ten samples per slot per held-out fold")
    unique_folds = {r["group"]: r["fold"] for r in rows}
    if any(unique_folds[r["group"]] != r["fold"] for r in rows):
        raise ValueError("A subject appears in more than one held-out fold")
    for row in rows:
        match = NAME.fullmatch(row["file"])
        if not match or (int(match[1]), match[2]) != (row["group"], row["slot"]):
            raise ValueError("Filename, subject group and capture slot disagree")
    return rows


def load_luminance(root, row):
    payload = source_file(root, row["file"]).read_bytes()
    if sha256(payload).hexdigest() != row["sha256"]:
        raise ValueError(f"Image digest differs: {row['file']}")
    with Image.open(BytesIO(payload), formats=["JPEG"]) as source:
        if source.size != (640, 480) or source.mode != "RGB":
            raise ValueError(f"Unexpected decoded image shape: {row['file']}")
        return source.convert("L")


def intensity_features(image):
    counts = image.histogram()
    pixels = sum(counts)
    mean = sum(value * count for value, count in enumerate(counts)) / (pixels * 255)
    histogram = [sum(counts[start:start + 16]) / pixels for start in range(0, 256, 16)]
    return [mean], histogram


def image_features(root, rows):
    means, histograms = [], []
    for row in rows:
        mean, histogram = intensity_features(load_luminance(root, row))
        means.append(mean)
        histograms.append(histogram)
    return means, histograms


def train(rows, features, output, manifest_sha256):
    import numpy as np
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score, confusion_matrix
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if output.exists():
        raise FileExistsError(output)
    labels = np.asarray([SLOTS.index(row["slot"]) for row in rows])
    folds = np.asarray([row["fold"] for row in rows])
    results = {}
    for name, values in zip(("mean_luminance_baseline", "luminance_histogram"), features):
        values = np.asarray(values)
        predicted = np.empty(labels.shape, dtype=int)
        fold_scores = []
        for fold in range(FOLDS):
            held_out = folds == fold
            classifier = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
            classifier.fit(values[~held_out], labels[~held_out])
            predicted[held_out] = classifier.predict(values[held_out])
            fold_scores.append(float(balanced_accuracy_score(labels[held_out], predicted[held_out])))
        results[name] = {
            "pooled_balanced_accuracy": float(balanced_accuracy_score(labels, predicted)),
            "fold_balanced_accuracy": fold_scores,
            "pooled_confusion_matrix": confusion_matrix(labels, predicted, labels=[0, 1]).tolist(),
        }
    output.parent.mkdir(parents=True, exist_ok=True)
    write_new(output, {"protocol": PROTOCOL, "manifest_sha256": manifest_sha256,
                       "class_order": list(SLOTS), "results": results})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "check", "train"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=Path("outputs/fei-capture-condition/v1/metrics.json"))
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    if args.action == "prepare":
        prepare(root, args.manifest)
        return
    manifest_bytes = args.manifest.read_bytes()
    rows = check_records(json.loads(manifest_bytes))
    features = image_features(root, rows)
    if args.action == "check":
        print(f"Checked {len(rows)} images, 50 disjoint groups, and five balanced held-out folds.")
        print(f"Extracted {len(features[0][0])} mean-luminance and {len(features[1][0])} histogram features per image.")
        return
    train(rows, features, args.output, sha256(manifest_bytes).hexdigest())


if __name__ == "__main__":
    main()
