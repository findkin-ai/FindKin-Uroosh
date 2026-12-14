"""Render scientific diagnostics from saved LFW tuning artifacts only."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--analysis", required=True, type=Path)
    parser.add_argument("--diagnosis", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh plot output")
    report = json.loads(args.analysis.read_text(encoding="utf-8"))
    initial = json.loads(args.diagnosis.read_text(encoding="utf-8"))
    charts = [row for row in report["runs"] if row["seed"] == 42]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    ax = axes[0, 0]
    for row in charts:
        p = args.models / row["variant"] / "seed-42" / "training.json"
        history = json.loads(p.read_text(encoding="utf-8"))["history"]
        ax.plot([item["epoch"] for item in history], [item["val_map"] for item in history],
                label=row["variant"].replace("_", " "))
    hist = initial["historical_history"]
    ax.plot([item["epoch"] for item in hist], [item["val_map"] for item in hist],
            "k--", label="original")
    ax.set(xlabel="Epoch", ylabel="mAP", title="Original validation retrieval during training")
    ax.legend(fontsize=8, frameon=False)
    ax = axes[0, 1]
    for row in charts:
        p = args.models / row["variant"] / "seed-42" / "training.json"
        history = json.loads(p.read_text(encoding="utf-8"))["history"]
        ax.plot([item["epoch"] for item in history], [item["val_retrieval_nll_scale16"] for item in history],
                label=row["variant"].replace("_", " "))
    ax.set(xlabel="Epoch", ylabel="Retrieval NLL at scale 16", title="Probability mass on genuine gallery images")
    ax = axes[1, 0]
    original = initial["validation_embeddings"]["trained"]
    genuine = original["genuine_cosine"]; impostor = original["impostor_cosine"]
    group_names = ["original", *[row["variant"].replace("_", " ") for row in charts]]
    data = [(list(genuine[k] for k in ("p05", "median", "p95")),
             list(impostor[k] for k in ("p05", "median", "p95")))]
    data += [(row["separation"]["genuine_quantiles"], row["separation"]["impostor_quantiles"]) for row in charts]
    for index, (text, offset) in enumerate((("Genuine", -.13), ("Impostor", .13))):
        lo, med, hi = np.asarray([pair[index] for pair in data]).T
        ax.errorbar(med, np.arange(len(data)) + offset, xerr=[med-lo, hi-med],
                    marker="o", linestyle="none", capsize=3, label=text)
    ax.set_yticks(np.arange(len(data)), group_names)
    ax.invert_yaxis()
    ax.set(xlabel="Cosine (median, 5th–95th percentiles)", title="Validation score overlap")
    ax.legend(frameon=False, fontsize=8)
    ax = axes[1, 1]
    gates = [row["operating"]["validation_grouped_cv"][row["operating"]["gate"]] for row in charts]
    positions = np.arange(len(gates))
    ax.barh(positions - .15, [row["correct_known_accept_rate"] for row in gates], height=.27,
            label="Correct accept / enrolled")
    ax.barh(positions + .15, [row["unknown_far"] for row in gates], height=.27,
            label="Accept / unknown")
    ax.set_yticks(positions, group_names[1:])
    ax.invert_yaxis()
    ax.set(xlabel="Cross-fitted fraction", title="Selected gate on identity-grouped folds")
    ax.legend(frameon=False, fontsize=8)
    for ax in axes.ravel():
        ax.grid(alpha=.2)
    fig.savefig(args.output, dpi=170)
    plt.close(fig)


if __name__ == "__main__":
    main()
