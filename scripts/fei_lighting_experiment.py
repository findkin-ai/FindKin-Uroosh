"""Run the isolated FEI capture-condition comparison and emit auditable results."""
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import platform
from random import Random
from statistics import mean, median, stdev
from time import perf_counter_ns

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, __version__ as pillow_version
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from scripts.fei_capture_condition import (
    DEFAULT_MANIFEST, DEFAULT_ROOT, FOLDS, SEED, SLOTS, check_records,
    intensity_features, load_luminance, write_new,
)
from scripts import fei_lighting_figures


ARCHIVE_MANIFEST_SHA256 = "decc1df1b63740ff00ee6800ca818fe51b08094a24ad7f7554cb9d9eac474a54"
MODELS = ("mean_luminance", "luminance_histogram", "lighting_cnn")
SIZE = (48, 36)
EPOCHS = 24
LR = 0.002
BATCH = 16
WEIGHT_DECAY = 0.0001
THREADS = 2
LATENCY_WARMUP = 30
LATENCY_REPEATS = 250


class LightingCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.AvgPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.AvgPool2d(2),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d((2, 2)),
            nn.Flatten(), nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.layers(x).squeeze(1)


def cnn_input(image):
    resized = image.resize(SIZE, Image.Resampling.BILINEAR)
    return torch.from_numpy(np.asarray(resized, dtype=np.float32)[None, :, :] / 255.0)


def load_inputs(root, rows):
    means, histograms, frames = [], [], []
    for row in rows:
        luminance = load_luminance(root, row)
        average, histogram = intensity_features(luminance)
        means.append(average)
        histograms.append(histogram)
        frames.append(cnn_input(luminance))
    return (np.asarray(means), np.asarray(histograms), torch.stack(frames))


def cnn_train(frames, labels, seed):
    torch.manual_seed(seed)
    random = Random(seed)
    model = LightingCNN()
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss()
    labels = torch.tensor(labels, dtype=torch.float32)
    order = list(range(len(labels)))
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        random.shuffle(order)
        for offset in range(0, len(order), BATCH):
            indices = order[offset:offset + BATCH]
            logits = model(frames[indices])
            optimizer.zero_grad(set_to_none=True)
            criterion(logits, labels[indices]).backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            logits = model(frames)
            history.append({"epoch": epoch, "train_bce": criterion(logits, labels).item(),
                            "train_accuracy": (logits >= 0).eq(labels).float().mean().item()})
    return model, history


@torch.inference_mode()
def cnn_scores(model, values):
    return model(values).sigmoid().numpy()


def scores_to_labels(scores):
    return (scores > .5).astype(int)


def metrics(labels, scores):
    predicted = scores_to_labels(scores)
    p, r, f1, _ = precision_recall_fscore_support(
        labels, predicted, labels=[0, 1], average="macro", zero_division=0,
    )
    return {"accuracy": float(accuracy_score(labels, predicted)),
            "macro_f1": float(f1), "macro_precision": float(p), "macro_recall": float(r),
            "confusion_matrix": confusion_matrix(labels, predicted, labels=[0, 1]).tolist()}


def profile(call, samples):
    for index in range(LATENCY_WARMUP):
        sample = samples[index % len(samples)]
        call(sample)
    times = []
    for index in range(LATENCY_REPEATS):
        sample = samples[index % len(samples)]
        start = perf_counter_ns()
        call(sample)
        times.append((perf_counter_ns() - start) / 1000)
    return {"median_us": median(times), "p95_us": float(np.percentile(times, 95))}


def evaluate_fold(model_name, model_index, fold, inputs, labels, held_out, directory):
    values = inputs[model_index]
    history = None
    if model_name == "lighting_cnn":
        trained, history = cnn_train(values[~held_out], labels[~held_out], SEED + fold)
        path = directory / f"{model_name}_fold{fold + 1}.pt"
        torch.save(trained.state_dict(), path)
        restored = LightingCNN()
        restored.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        restored.eval()
        call = lambda x: cnn_scores(restored, x)
        assert np.array_equal(cnn_scores(trained, values[held_out]), call(values[held_out]))
        parameters = sum(p.numel() for p in restored.parameters())
    else:
        trained = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
        trained.fit(values[~held_out], labels[~held_out])
        path = directory / f"{model_name}_fold{fold + 1}.joblib"
        joblib.dump(trained, path)
        restored = joblib.load(path)
        call = lambda x: restored.predict_proba(x)[:, 1]
        assert np.array_equal(trained.predict_proba(values[held_out])[:, 1], call(values[held_out]))
        layer = restored.named_steps["logisticregression"]
        parameters = int(layer.coef_.size + layer.intercept_.size)
    test = values[held_out]
    scores = call(test)
    perf = profile(call, [test[i:i + 1] for i in range(len(test))])
    summary = {"fold": fold + 1, "held_out": len(test), **metrics(labels[held_out], scores),
               "checkpoint": path.name, "checkpoint_sha256": sha256(path.read_bytes()).hexdigest(),
               "checkpoint_bytes": path.stat().st_size, "trainable_parameters": parameters,
               "latency_model_only": perf}
    if history is not None:
        summary["history"] = history
    return scores, summary


def fold_summary(folds):
    result = {}
    for key in ("accuracy", "macro_f1", "macro_precision", "macro_recall", "checkpoint_bytes"):
        values = [fold[key] for fold in folds]
        result[key] = {"mean": mean(values), "sd": stdev(values)}
    for key in ("median_us", "p95_us"):
        values = [fold["latency_model_only"][key] for fold in folds]
        result["latency_" + key] = {"mean": mean(values), "sd": stdev(values)}
    return result


def write_predictions(path, predictions):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)


def run(args):
    manifest_bytes = args.manifest.read_bytes()
    manifest_hash = sha256(manifest_bytes).hexdigest()
    if manifest_hash != ARCHIVE_MANIFEST_SHA256:
        raise ValueError("Expected the previously verified FEI split manifest")
    rows = check_records(json.loads(manifest_bytes))
    labels = np.asarray([SLOTS.index(row["slot"]) for row in rows])
    fold_ids = np.asarray([row["fold"] for row in rows])
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    inputs = load_inputs(args.root.resolve(strict=True), rows)
    args.output.mkdir(parents=True, exist_ok=False)
    directory = args.output / "checkpoints"
    directory.mkdir()
    config = {
        "protocol": "fei-capture-condition-comparison-v1", "class_order": list(SLOTS),
        "manifest_sha256": manifest_hash, "folds": FOLDS, "fold_seed": SEED,
        "subjects_per_fold": {"train": 40, "held_out": 10}, "cross_validation_is_exploratory": True,
        "score_decision": "Choose slot 14 only if its score exceeds 0.5",
        "sklearn": {"classifier": "train-fold StandardScaler + LogisticRegression",
                    "C": 1.0, "max_iter": 2000, "histogram_bins": 16},
        "cnn": {"model": repr(LightingCNN()), "input_wh": list(SIZE), "input": "Pillow L, bilinear, /255",
                "optimizer": "AdamW", "loss": "BCEWithLogitsLoss", "fold_seeds": list(range(SEED, SEED + FOLDS)),
                "epochs": EPOCHS, "batch": BATCH, "learning_rate": LR, "weight_decay": WEIGHT_DECAY},
        "latency": {"scope": "batch-one model score from prepared feature or tensor, excludes image decoding and feature extraction",
                    "warmup": LATENCY_WARMUP, "calls_per_fold": LATENCY_REPEATS, "units": "microseconds",
                    "torch_threads": THREADS, "torch_interop_threads": 1, "torch_deterministic": True,
                    "processor": platform.processor(), "os": platform.platform()},
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "pillow": pillow_version,
                        "numpy": np.__version__, "scikit_learn": sklearn.__version__, "joblib": joblib.__version__,
                        "matplotlib": matplotlib.__version__},
        "code_sha256": {path.name: sha256(path.read_bytes()).hexdigest()
                        for path in (Path(__file__), Path(fei_lighting_figures.__file__),
                                     Path(__file__).with_name("fei_capture_condition.py"))},
    }
    write_new(args.output / "config.json", config)
    predictions, outputs = [], {}
    probabilities = {}
    for model_index, model_name in enumerate(MODELS):
        fold_reports = []
        scores = np.empty(len(rows))
        for fold in range(FOLDS):
            held_out = fold_ids == fold
            scores[held_out], report = evaluate_fold(model_name, model_index, fold, inputs, labels, held_out, directory)
            fold_reports.append(report)
            print(f"{model_name} fold {fold + 1}: {report['accuracy']:.1%} accuracy", flush=True)
        probabilities[model_name] = scores
        predicted = scores_to_labels(scores)
        for index, (row, prediction) in enumerate(zip(rows, predicted)):
            predictions.append({"model": model_name, "sample": f"F{row['fold'] + 1}-{index + 1:03}",
                                "fold": row["fold"] + 1, "true_slot": row["slot"],
                                "predicted_slot": SLOTS[prediction], "slot_14_score": float(scores[index]),
                                "mean_luminance_0_255": float(inputs[0][index, 0] * 255)})
        outputs[model_name] = {"pooled": metrics(labels, scores), "mean_sd": fold_summary(fold_reports),
                               "folds": fold_reports}
    write_predictions(args.output / "predictions.csv", predictions)
    write_new(args.output / "metrics.json", {"class_order": list(SLOTS), "models": outputs})
    fei_lighting_figures.save(args.output, outputs, probabilities, labels, rows, inputs[:2])
    plt.close("all")
    print(f"Saved FEI outputs in {args.output.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
