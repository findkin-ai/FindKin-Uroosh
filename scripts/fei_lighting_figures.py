"""Render aggregate FEI analysis without exporting source photographs."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from scripts.fei_capture_condition import SLOTS, write_new


DISPLAY = {"mean_luminance": "Mean luminance", "luminance_histogram": "Luminance histogram",
           "lighting_cnn": "Lighting CNN"}


def training_curves(output, folds):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    for axis, field, label in zip(axes, ("train_bce", "train_accuracy"),
                                  ("Binary cross-entropy", "Training accuracy")):
        epochs = [x["epoch"] for x in folds[0]["history"]]
        traces = np.asarray([[x[field] for x in fold["history"]] for fold in folds])
        avg, sd = traces.mean(axis=0), traces.std(axis=0, ddof=1)
        for trace in traces:
            axis.plot(epochs, trace, color="#5d93a1", alpha=.36, lw=1)
        lower, upper = avg - sd, avg + sd
        if field == "train_accuracy":
            lower, upper = lower.clip(0, 1), upper.clip(0, 1)
        axis.fill_between(epochs, lower, upper, color="#2e918e", alpha=.15)
        axis.plot(epochs, avg, color="#096f6a", linewidth=2, label="Fold mean ± SD")
        axis.set(xlabel="Epoch", ylabel=label)
        axis.grid(alpha=.20)
        axis.legend(frameon=False)
    fig.suptitle("Lighting CNN · training folds only")
    fig.savefig(output / "training-curves.png", dpi=150)
    plt.close(fig)


def confusion_matrices(output, outputs):
    fig, axes = plt.subplots(1, len(outputs), figsize=(9.8, 3.2), layout="constrained")
    for axis, (model, result) in zip(axes, outputs.items()):
        matrix = np.asarray(result["pooled"]["confusion_matrix"])
        axis.imshow(matrix, cmap="Blues", vmin=0, vmax=50)
        for row in range(len(SLOTS)):
            for col in range(len(SLOTS)):
                value = matrix[row, col]
                axis.text(col, row, value, ha="center", va="center",
                          color="white" if value >= 28 else "#142d47", fontweight="bold")
        axis.set(title=DISPLAY[model], xlabel="Predicted capture slot", ylabel="True capture slot",
                 xticks=[0, 1], yticks=[0, 1], xticklabels=SLOTS, yticklabels=SLOTS)
    fig.suptitle("Pooled out-of-fold confusion matrices · 100 images")
    fig.savefig(output / "confusion-matrices.png", dpi=150)
    plt.close(fig)


def failure_cases(output, probabilities, labels, rows, inputs):
    means, histograms = inputs
    cases = []
    wrong_by_model = {name: (scores > .5).astype(int) != labels for name, scores in probabilities.items()}
    for model, wrong in wrong_by_model.items():
        scores = probabilities[model]
        for label, slot in enumerate(SLOTS):
            candidates = np.flatnonzero(wrong & (labels == label))
            if not len(candidates):
                continue
            index = int(candidates[np.argmax(np.abs(scores[candidates] - .5))])
            fold = rows[index]["fold"] + 1
            cases.append({"model": model, "sample": f"F{fold}-{index + 1:03}", "fold": fold,
                          "true_slot": slot, "predicted_slot": SLOTS[1 - label],
                          "mean_luminance_0_255": float(means[index, 0] * 255),
                          "slot_14_scores": {key: float(values[index]) for key, values in probabilities.items()},
                          "luminance_histogram": histograms[index].tolist()})
    selection = "Largest distance from the 0.5 decision point among errors for each model and true class."
    counts = {name: int(wrong.sum()) for name, wrong in wrong_by_model.items()}
    wrong_stack = np.stack(list(wrong_by_model.values()))
    write_new(output / "failure-cases.json", {
        "selection": selection, "counts": counts, "all_models_wrong": int(wrong_stack.all(axis=0).sum()),
        "cases": cases,
    })
    if not cases:
        return
    fig, axs = plt.subplots((len(cases) + 1) // 2, 2, figsize=(10, 2.6 * ((len(cases) + 1) // 2)), layout="constrained")
    axes = np.asarray(axs).ravel()
    for axis, case in zip(axes, cases):
        axis.bar(np.arange(8, 256, 16), case["luminance_histogram"], width=14, color="#2d7d81")
        axis.axvline(case["mean_luminance_0_255"], color="#a64a27", linestyle="--", linewidth=1)
        title = f'{DISPLAY[case["model"]]} / {case["sample"]} / {case["true_slot"]} → {case["predicted_slot"]}'
        axis.set(xlim=(0, 255), title=title, xlabel="Grayscale intensity", ylabel="Fraction of pixels")
    for axis in axes[len(cases):]:
        axis.set_visible(False)
    fig.suptitle("Representative out-of-fold errors · luminance distributions")
    fig.savefig(output / "failure-cases.png", dpi=150)
    plt.close(fig)


def save(output: Path, outputs, probabilities, labels, rows, inputs):
    training_curves(output, outputs["lighting_cnn"]["folds"])
    confusion_matrices(output, outputs)
    failure_cases(output, probabilities, labels, rows, inputs)
