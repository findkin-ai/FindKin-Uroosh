"""Compare three quality-condition classifiers on separate flower-photo sources."""
import argparse
from copy import deepcopy
from pathlib import Path
from statistics import median
from time import perf_counter_ns
import json
import platform

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn
from torchvision.models import mobilenet_v3_small

from scripts.quality_study_data import (
    ARCHIVE_SHA, LABELS, PARTITION, SEED, SIZE, digest, prepare, statistical_features,
)


WEIGHTS_SHA = "047dcff4addef86ea5bc2eff13c9614dc11f47ab1160d0a71a25e7db994f4e1f"
BATCH_SIZE = 64
THREADS = 4
MODELS = ("Statistical baseline", "Custom CNN", "MobileNetV3-Small")


class QualityCNN(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Conv2d(3, 12, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(128, len(LABELS)),
        )


class TransferNet(nn.Module):
    def __init__(self, weights=None):
        super().__init__()
        backbone = mobilenet_v3_small(weights=None)
        if weights is not None:
            if digest(weights) != WEIGHTS_SHA:
                raise ValueError("MobileNet checkpoint differs from pinned ImageNet weights")
            backbone.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.features = backbone.features.requires_grad_(False)
        self.pool = backbone.avgpool
        self.head = nn.Linear(576, len(LABELS))

    def encode(self, images):
        return self.pool(self.features(images)).flatten(1)

    def forward(self, images):
        return self.head(self.encode(images))


def normalize(images, imagenet=False):
    tensor = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous().float() / 255
    if imagenet:
        mean = torch.tensor([.485, .456, .406]).view(1, 3, 1, 1)
        std = torch.tensor([.229, .224, .225]).view(1, 3, 1, 1)
        tensor = (tensor - mean) / std
    return tensor


@torch.no_grad()
def features(model, images):
    model.eval()
    return torch.cat([model.encode(part) for part in images.split(BATCH_SIZE)])


@torch.no_grad()
def logits(model, images):
    model.eval()
    return torch.cat([model(part) for part in images.split(BATCH_SIZE)])


def train(model, train_x, train_y, val_x, val_y, epochs, learning_rate):
    generator = torch.Generator().manual_seed(SEED)
    train_y, val_y = torch.from_numpy(train_y), torch.from_numpy(val_y)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=.0001)
    loss_fn = nn.CrossEntropyLoss()
    history, best_score, selected, selected_epoch = [], -1, {}, 0
    for epoch in range(1, epochs + 1):
        model.train()
        for indices in torch.randperm(len(train_x), generator=generator).split(BATCH_SIZE):
            optimizer.zero_grad(set_to_none=True)
            loss_fn(model(train_x[indices]), train_y[indices]).backward()
            optimizer.step()
        train_logits = logits(model, train_x)
        val_logits = logits(model, val_x)
        score = float(f1_score(val_y.numpy(), val_logits.argmax(1).numpy(), average="macro", zero_division=0))
        history.append({"epoch": epoch, "train_loss": loss_fn(train_logits, train_y).item(),
                        "validation_loss": loss_fn(val_logits, val_y).item(), "validation_macro_f1": score})
        if score > best_score:
            best_score, selected, selected_epoch = score, deepcopy(model.state_dict()), epoch
    model.load_state_dict(selected)
    return history, selected_epoch


def assess(y, prob):
    prediction = prob.argmax(axis=1)
    scores = classification_report(y, prediction, labels=list(range(len(LABELS))),
                                   target_names=LABELS, zero_division=0, output_dict=True)
    return {"accuracy": scores["accuracy"], "macro": scores["macro avg"],
            "classes": {label: scores[label] for label in LABELS},
            "confusion": confusion_matrix(y, prediction, labels=list(range(len(LABELS)))).tolist()}


def profile(call, inputs):
    for index in range(25):
        call(inputs[index:index + 1])
    durations = []
    for index in range(120):
        started = perf_counter_ns()
        call(inputs[index:index + 1])
        durations.append((perf_counter_ns() - started) / 1e6)
    return {"median_ms": median(durations), "p95_ms": float(np.percentile(durations, 95))}


@torch.inference_mode()
def single_score(model, values):
    return model(values).softmax(1)


def evaluate(save_dir, name, call, values, y, checkpoint, parameters, trainable, history=None, epoch=None):
    batches = [call(values[i:i + BATCH_SIZE]) for i in range(0, len(y), BATCH_SIZE)]
    probabilities = np.concatenate([np.asarray(batch) for batch in batches])
    result = {"test": assess(y, probabilities), "parameters": int(parameters),
              "trainable_parameters": int(trainable), "checkpoint_bytes": checkpoint.stat().st_size,
              "checkpoint_sha256": digest(checkpoint), "latency": profile(call, values)}
    if history is not None:
        result.update(history=history, selected_epoch=epoch)
    print(name, result["test"]["accuracy"], result["test"]["macro"]["f1-score"], flush=True)
    return result, probabilities


def plot_results(directory, results):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    for name, result in results.items():
        if "history" not in result:
            continue
        history = result["history"]
        steps = [row["epoch"] for row in history]
        axes[0].plot(steps, [r["train_loss"] for r in history], label=name + " train")
        axes[0].plot(steps, [r["validation_loss"] for r in history], linestyle="--", label=name + " validation")
        axes[1].plot(steps, [r["validation_macro_f1"] for r in history], label=name)
        selected = result["selected_epoch"]
        axes[1].scatter([selected], [history[selected - 1]["validation_macro_f1"]])
    for ax, ylabel in zip(axes, ("Cross-entropy", "Validation macro F1")):
        ax.set(xlabel="Epoch", ylabel=ylabel)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(directory / "learning-curves.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(results), figsize=(11.5, 4), layout="constrained")
    for ax, (name, result) in zip(axes, results.items()):
        cm = np.asarray(result["test"]["confusion"])
        ax.imshow(cm, cmap="GnBu", vmin=0, vmax=cm.sum(axis=1).max())
        ax.set(title=name, xlabel="Predicted", ylabel="Actual", xticks=range(4), yticks=range(4),
               xticklabels=("Clean", "Blur", "Dim", "JPEG"), yticklabels=("Clean", "Blur", "Dim", "JPEG"))
        for i, row in enumerate(cm):
            for j, value in enumerate(row):
                ax.text(j, i, str(value), ha="center", va="center", color="white" if value > 45 else "#152438")
    fig.savefig(directory / "confusion-matrices.png", dpi=150)
    plt.close(fig)


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.manual_seed(SEED)
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    data, manifest, credit = prepare(args.archive)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / "sources.json", manifest)
    (args.output / "SOURCE-LICENSE.txt").write_text(credit, encoding="utf-8")
    write_json(args.output / "config.json", {
        "protocol": "flower-quality-v1", "seed": SEED, "source_counts_per_species": PARTITION,
        "image_size": SIZE, "labels": LABELS, "batch_size": BATCH_SIZE, "torch_threads": THREADS,
        "archive_sha256": ARCHIVE_SHA, "weights_sha256": WEIGHTS_SHA,
        "source_manifest_sha256": digest(args.output / "sources.json"),
        "custom_cnn": {"epochs": 14, "learning_rate": .003},
        "transfer_head": {"epochs": 24, "learning_rate": .01, "frozen_backbone": True},
        "optimizer": "AdamW, weight_decay=0.0001", "loss": "CrossEntropyLoss",
        "selection": "earliest maximum validation macro F1",
        "latency": "batch one from a prepared tensor or feature array including model scoring",
        "python": platform.python_version(), "torch": str(torch.__version__), "processor": platform.processor(),
        "source_code_sha256": {p.name: digest(p) for p in (Path(__file__), Path(__file__).with_name("quality_study_data.py"))},
    })
    train_frames, train_y, _ = data.pop("train")
    val_frames, val_y, _ = data.pop("validation")
    baseline = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    baseline.fit(statistical_features(train_frames), train_y)
    baseline_path = args.output / "statistical.joblib"
    joblib.dump(baseline, baseline_path)
    print("Training custom CNN", flush=True)
    cnn = QualityCNN()
    history_cnn, epoch_cnn = train(cnn, normalize(train_frames), train_y, normalize(val_frames), val_y, 14, .003)
    cnn_path = args.output / "custom-cnn.pt"
    torch.save(cnn.state_dict(), cnn_path)
    print("Extracting frozen MobileNet features and fitting classification head", flush=True)
    mobile = TransferNet(args.weights)
    train_embeddings = features(mobile, normalize(train_frames, True))
    val_embeddings = features(mobile, normalize(val_frames, True))
    history_mobile, epoch_mobile = train(mobile.head, train_embeddings, train_y, val_embeddings, val_y, 24, .01)
    mobile_path = args.output / "mobilenetv3-small.pt"
    torch.save(mobile.state_dict(), mobile_path)

    test_frames, test_y, example_meta = data["test"]
    cnn.load_state_dict(torch.load(cnn_path, weights_only=True))
    mobile.load_state_dict(torch.load(mobile_path, weights_only=True))
    cnn.eval()
    mobile.eval()
    model_specs = [
        (MODELS[0], joblib.load(baseline_path).predict_proba, statistical_features(test_frames),
         baseline_path, 28, 28, None, None),
        (MODELS[1], lambda x: single_score(cnn, x), normalize(test_frames), cnn_path,
         sum(p.numel() for p in cnn.parameters()), sum(p.numel() for p in cnn.parameters()), history_cnn, epoch_cnn),
        (MODELS[2], lambda x: single_score(mobile, x), normalize(test_frames, True), mobile_path,
         sum(p.numel() for p in mobile.parameters()), sum(p.numel() for p in mobile.head.parameters()), history_mobile, epoch_mobile),
    ]
    results, predictions, failures = {}, {}, {}
    for name, call, values, checkpoint, params, trainable, history, epoch in model_specs:
        result, prob = evaluate(args.output, name, call, values, test_y, checkpoint, params, trainable, history, epoch)
        results[name] = result
        predictions[name] = [{**meta, "true": LABELS[label], "predicted": LABELS[int(row.argmax())],
                              "scores": row.tolist()} for meta, label, row in zip(example_meta, test_y, prob)]
        for label_index, label in enumerate(LABELS):
            errors = np.flatnonzero((test_y == label_index) & (prob.argmax(1) != test_y))
            if len(errors):
                index = int(errors[np.argmax(prob[errors].max(1))])
                failures.setdefault(name, []).append(predictions[name][index])

    write_json(args.output / "metrics.json", {"labels": LABELS, "test_sources": len(test_y) // len(LABELS),
                                               "test_cases": len(test_y), "models": results})
    write_json(args.output / "predictions.json", predictions)
    write_json(args.output / "failure-cases.json", failures)
    plot_results(args.output, results)
    print("Saved to", args.output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/quality-flowers/flower_photos.tgz"))
    parser.add_argument("--weights", type=Path, default=Path("outputs/quality-study/sources/mobilenet_v3_small-047dcff4.pth"))
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
