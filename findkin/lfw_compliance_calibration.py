"""Export identity-grouped validation reliability without opening evaluation data."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
import torch

from findkin.calibration import calibration_bins, expected_calibration_error
from findkin.config import FindKinConfig
from findkin.lfw_tune import BASE_CONFIG, embed, tensorize, write_json
from findkin.lfw_tune_final import check_digest
from findkin.lfw_tune_select import apply_probability, candidate_rows, fit_probability
from findkin.models import FindKinEmbedding
from findkin.train import create_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("results/lfw/compliance"))
    root = parser.parse_args().output
    root.mkdir(parents=True, exist_ok=True)
    report_path = root / "crossfit-reliability.json"
    figure_path = root / "crossfit-reliability.png"
    if report_path.exists() or figure_path.exists():
        raise FileExistsError("Preserve the existing calibration artifacts")
    torch.set_num_threads(4)
    state = json.loads(Path("results/lfw/tuning-v2/freeze.json").read_bytes())
    selected = state["selected"]
    cfg = FindKinConfig.load(BASE_CONFIG)
    check_digest(cfg.lfw_manifest, state["development_manifest_sha256"])
    model = FindKinEmbedding(**state["architecture"])
    model.load_state_dict(torch.load(BytesIO(check_digest(selected["model"], selected["checkpoint_sha256"])),
                                     map_location="cpu", weights_only=True))
    data = create_dataset(cfg, ("val_gallery", "val", "val_unknown"))
    g, gl = tensorize(data["val_gallery"])
    q, ql = tensorize(data["val"])
    u, ul = tensorize(data["val_unknown"])
    labels = np.r_[ql.numpy(), ul.numpy()]
    features, correct, known = candidate_rows(embed(model, torch.cat((q, u))) @ embed(model, g).T,
                                               labels, gl.numpy())
    methods = (selected["operating"]["probability_method"], "constant")
    probabilities = {name: np.empty(len(known)) for name in methods}
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=812)
    for fit, held in folds.split(features, known.astype(int), labels):
        for name in methods:
            probabilities[name][held] = apply_probability(fit_probability(name, features[fit], correct[fit]),
                                                         features[held])
    rows = {name: {"brier": float(np.square(value - correct).mean()),
                   "ece": expected_calibration_error(value, correct),
                   "bins": calibration_bins(value, correct)} for name, value in probabilities.items()}
    for name, row in rows.items():
        original = selected["operating"]["calibration_grouped_cv"][name]
        if not np.isclose(row["brier"], original["brier"], atol=1e-7):
            raise ValueError("Cross-fitted calibration does not reproduce the frozen result")
    fig, ax = plt.subplots(figsize=(5.5, 4.5), layout="constrained")
    ax.plot([0, 1], [0, 1], "--", color="0.55")
    for name, info in rows.items():
        bins = info["bins"]
        ax.scatter([r["mean_confidence"] for r in bins], [r["accuracy"] for r in bins],
                   s=[24 + r["count"]*.45 for r in bins], label=name.replace("_", " "), alpha=.8)
    ax.set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean probability in bin",
           ylabel="Observed correct top candidate rate", title="Identity-grouped cross-fitted validation")
    ax.legend(frameon=False)
    ax.grid(alpha=.2)
    fig.savefig(figure_path, dpi=180)
    plt.close(fig)
    write_json(report_path, {"scope": "identity-grouped out-of-fold original validation; 180 queries",
                             "bins": 10, "methods": rows})


if __name__ == "__main__":
    main()
