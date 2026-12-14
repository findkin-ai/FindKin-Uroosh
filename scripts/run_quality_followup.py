"""Compare quality predictors on a new, prospectively split flowers cohort."""
import argparse
from copy import deepcopy
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter_ns

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

from scripts.quality_followup_data import PARTITIONS, SEED, SIZE, build_cases, select_sources, statistics
from scripts.quality_followup_models import BATCH, WEIGHTS, custom_model, encode, fit, linear_head, make_parts, transform
from scripts.quality_study_data import ARCHIVE_SHA, LABELS, digest
from scripts.run_quality_study import assess


BASE_SIZE = 96
THREADS = 4
HEAD_EPOCHS = 16
CUSTOM_EPOCHS = 12
HEAD_LR = .008


def write_json(path, obj):
    with path.open("x", encoding="utf-8") as handle:
        json.dump(obj, handle, indent=2)
        handle.write("\n")


def head_fit(train, y, validation, v, width, *, schedule=False, dropout=0, flipped=None):
    head = linear_head(width, dropout)
    results = fit(head, train, y, validation, v, epochs=HEAD_EPOCHS, lr=HEAD_LR,
                  schedule=schedule, flipped=flipped)
    return head, results


def select_mobile(inputs, y, valid, v, directory, records):
    name = "MobileNetV3-Small"
    prefix, tail, dimensions = make_parts(name, directory)
    raw_train, raw_val = transform(inputs, BASE_SIZE, True), transform(valid, BASE_SIZE, True)
    x, vx = encode(prefix, raw_train), encode(prefix, raw_val)
    h, vh = encode(tail, x), encode(tail, vx)
    options = {}

    def record(label, model, result, size=BASE_SIZE, eligible=True):
        records[label] = {**result, "resolution": size, "eligible_pretrained_variant": eligible}
        if eligible:
            options[label] = (model, size)
        print(label, f"{result['validation_macro_f1']:.4f} validation F1", flush=True)

    for label, params in (("Frozen head control", {}), ("Cosine schedule", {"schedule": True}),
                          ("Dropout 0.25", {"dropout": .25})):
        head, training = head_fit(h, y, vh, v, dimensions, **params)
        record(label, nn.Sequential(prefix, tail, head), training)

    flipped = encode(tail, encode(prefix, raw_train.flip(-1)))
    head, training = head_fit(h, y, vh, v, dimensions, flipped=flipped)
    record("Train-only horizontal flip", nn.Sequential(prefix, tail, head), training)

    fine = nn.Sequential(deepcopy(tail).requires_grad_(True), linear_head(dimensions))
    training = fit(fine, x, y, vx, v, epochs=HEAD_EPOCHS, lr=HEAD_LR, tail_lr=.0002)
    record("Fine-tuned last two blocks", nn.Sequential(prefix, fine), training)

    high_x = encode(tail, encode(prefix, transform(inputs, SIZE, True)))
    high_v = encode(tail, encode(prefix, transform(valid, SIZE, True)))
    head, training = head_fit(high_x, y, high_v, v, dimensions)
    record("Higher resolution 128 px", nn.Sequential(prefix, tail, head), training, SIZE)

    random_prefix, random_tail, dimensions = make_parts(name, directory, pretrained=False)
    random_enc = nn.Sequential(random_prefix, random_tail)
    head, training = head_fit(encode(random_enc, raw_train), y, encode(random_enc, raw_val), v, dimensions)
    record("Random frozen backbone control", nn.Sequential(random_enc, head), training, eligible=False)

    winner = max(options, key=lambda key: records[key]["validation_macro_f1"])
    return winner, options[winner]


def probability(model, inputs):
    if not isinstance(model, nn.Module):
        return model.predict_proba(inputs)
    with torch.inference_mode():
        return model(inputs).softmax(1).numpy()


def benchmark(model, inputs):
    for n in range(20):
        probability(model, inputs[n:n+1])
    times = []
    for n in range(80):
        frame = inputs[n:n+1]
        start = perf_counter_ns()
        probability(model, frame)
        times.append((perf_counter_ns() - start) / 1e6)
    return {"median_ms": median(times), "p95_ms": float(np.percentile(times, 95))}


def results_for(model, images, y, size, pretrained):
    inputs = statistics(images) if not isinstance(model, nn.Module) else transform(images, size, pretrained)
    p = np.concatenate([probability(model, inputs[i:i+BATCH]) for i in range(0, len(y), BATCH)])
    return assess(y, p), p, inputs


def figures(out, models, validation):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    for name in ("Custom CNN", "Texture CNN", "Frozen head control", "Fine-tuned last two blocks", "Higher resolution 128 px"):
        history = validation[name]["history"]
        epoch = [row["epoch"] for row in history]
        axes[0].plot(epoch, [row["train_loss"] for row in history], alpha=.5, linestyle=":")
        axes[0].plot(epoch, [row["validation_loss"] for row in history], label=name)
        axes[1].plot(epoch, [row["validation_macro_f1"] for row in history], label=name)
    for ax, ylabel in zip(axes, ("Cross-entropy (dotted: train)", "Validation macro F1")):
        ax.set(xlabel="Epoch", ylabel=ylabel)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(out / "learning-curves.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, len(models), figsize=(15, 5.8), layout="constrained")
    for row, partition in enumerate(("test", "shift")):
        for ax, (name, metric) in zip(axes[row], models.items()):
            cm = np.asarray(metric[partition]["confusion"])
            ax.imshow(cm, cmap="GnBu", vmin=0, vmax=60)
            ax.set(title=f"{name}\n{partition}", xticks=range(4), yticks=range(4),
                   xticklabels=("Clean", "Blur", "Dim", "JPEG"), yticklabels=("Clean", "Blur", "Dim", "JPEG"))
            ax.tick_params(labelsize=7)
            for i in range(4):
                for j in range(4):
                    ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > 40 else "#162c27")
    fig.savefig(out / "confusion-matrices.png", dpi=150)
    plt.close(fig)


def run(args):
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    sources = select_sources(args.archive, args.earlier_manifest)
    args.output.mkdir(parents=True, exist_ok=False)
    manifest_path = args.output / "sources.json"
    write_json(manifest_path, [record for group in sources.values() for record, _ in group])
    write_json(args.output / "config.json", {
        "protocol": "flower-quality-followup-v2", "seed": SEED,
        "archive_sha256": ARCHIVE_SHA, "previous_manifest_sha256": digest(args.earlier_manifest),
        "source_manifest_sha256": digest(manifest_path), "per_species": PARTITIONS, "labels": LABELS,
        "canonical_resolution": SIZE, "normal_model_resolution": BASE_SIZE,
        "torch_threads": THREADS, "batch_size": BATCH, "custom_epochs": CUSTOM_EPOCHS,
        "custom_lr": .003, "head_epochs": HEAD_EPOCHS, "head_lr": HEAD_LR,
        "fine_tune_tail_lr": .0002, "optimizer": "AdamW", "weight_decay": .0001,
        "selection": "Earliest maximum validation macro F1 per recipe. Best pretrained MobileNet recipe on validation; first-listed breaks ties.",
        "model_weight_hashes": {name: row[2] for name, row in WEIGHTS.items()},
        "software": {"python": platform.python_version(), "torch": str(torch.__version__)},
        "code_sha256": {p.name: digest(p) for p in
                        [Path(__file__), Path(__file__).with_name("quality_followup_models.py"),
                         Path(__file__).with_name("quality_followup_data.py")]},
    })
    train, y, _ = build_cases(sources["train"])
    valid, v, _ = build_cases(sources["validation"])
    models, validation = {}, {}
    baseline = make_pipeline(StandardScaler(), LogisticRegression(C=1, max_iter=2000))
    baseline.fit(statistics(train), y)
    models["Statistical baseline"] = baseline, SIZE, False
    validation["Statistical baseline"] = {"validation_macro_f1": assess(v, baseline.predict_proba(statistics(valid)))["macro"]["f1-score"]}
    print("Statistical baseline prepared", flush=True)
    for name in ("Custom CNN", "Texture CNN"):
        model = custom_model(name)
        validation[name] = fit(model, transform(train, BASE_SIZE), y, transform(valid, BASE_SIZE), v,
                               epochs=CUSTOM_EPOCHS, lr=.003)
        models[name] = model, BASE_SIZE, False
        print(name, validation[name]["validation_macro_f1"], flush=True)
    for name in ("ResNet18", "EfficientNet-B0"):
        prefix, tail, dimension = make_parts(name, args.weights)
        encoder = nn.Sequential(prefix, tail)
        head, validation[name] = head_fit(
            encode(encoder, transform(train, BASE_SIZE, True)), y,
            encode(encoder, transform(valid, BASE_SIZE, True)), v, dimension,
        )
        models[name] = nn.Sequential(encoder, head), BASE_SIZE, True
        print(name, validation[name]["validation_macro_f1"], flush=True)
    winner, (mobile, size) = select_mobile(train, y, valid, v, args.weights, validation)
    models["MobileNetV3-Small"] = mobile, size, True
    write_json(args.output / "validation.json", validation)
    checkpoint_info = {}
    for i, (name, (model, size, pretrained)) in enumerate(models.items()):
        trained = isinstance(model, nn.Module)
        path = args.output / (f"model-{i+1}.pt" if trained else "statistics.joblib")
        if trained:
            torch.save(model.state_dict(), path)
            model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
            model.eval()
        else:
            joblib.dump(model, path)
        params = sum(p.numel() for p in model.parameters()) if trained else 28
        checkpoint_info[name] = {"file": path.name, "sha256": digest(path), "bytes": path.stat().st_size,
                                 "parameters": params, "resolution": size, "pretrained": pretrained}
    write_json(args.output / "frozen-selection.json", {
        "mobilenet_recipe": winner, "checkpoints": checkpoint_info,
        "validation_sha256": digest(args.output / "validation.json"),
    })
    print("Selection frozen. Scoring untouched test and paired shift variants.", flush=True)
    data = {"test": build_cases(sources["test"]),
            "shift_matched": build_cases(sources["shift"]),
            "shift": build_cases(sources["shift"], shifted=True)}
    results, evidence, failures = {}, {}, {}
    for name, (model, size, pretrained) in models.items():
        results[name], evidence[name], failures[name] = {}, {}, {}
        for partition, (images, targets, meta) in data.items():
            result, prob, prepared = results_for(model, images, targets, size, pretrained)
            results[name][partition] = result
            pred = prob.argmax(1)
            evidence[name][partition] = [
                {**row, "predicted": LABELS[int(cls)], "scores": scores.tolist()}
                for row, cls, scores in zip(meta, pred, prob)
            ]
            errors = np.flatnonzero(pred != targets)
            failures[name][partition] = [
                evidence[name][partition][j] for j in sorted(errors, key=lambda e: -prob[e].max())[:4]
            ]
            if partition == "test":
                results[name]["latency_model_only"] = benchmark(model, prepared)
        results[name].update(checkpoint_info[name])
        print(name, f"test={results[name]['test']['accuracy']:.4f}",
              f"shift={results[name]['shift']['accuracy']:.4f}", flush=True)
    write_json(args.output / "metrics.json", {"models": results, "mobile_selection": winner, "labels": LABELS,
                                            "evaluation_source_counts": {k: len(sources[k]) for k in ("test", "shift")}})
    write_json(args.output / "predictions.json", evidence)
    write_json(args.output / "failure-cases.json", failures)
    figures(args.output, results, validation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("data/raw/quality-flowers/flower_photos.tgz"))
    parser.add_argument("--weights", type=Path, default=Path("outputs/quality-study/sources"))
    parser.add_argument("--earlier-manifest", type=Path, default=Path("outputs/quality-study/flower-quality-v1/sources.json"))
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
