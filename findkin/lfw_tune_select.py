"""Compare validation-only operating points and freeze the selected LFW candidate."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean, median

import numpy as np
import torch
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from scipy.stats import beta

from findkin.calibration import expected_calibration_error
from findkin.config import FindKinConfig
from findkin.efficiency import measure_latency
from findkin.lfw_tune import BASE_CONFIG, EXPANSION, PROFILES, embed, tensorize, write_json
from findkin.models import FindKinEmbedding
from findkin.real_pilot import select_candidate_cutoff
from findkin.retrieval import retrieval_rank_metrics
from findkin.robustness import corruption
from findkin.train import create_dataset


TARGET_FAR = 0.05
SCORE_WEIGHTS = {"map": .45, "rank1": .20, "brightness_map": .15,
                 "grayscale_map": .10, "correct_accept": .10, "far_excess": -.20}


def candidate_rows(scores, query_labels, gallery_labels):
    row = np.arange(len(scores))
    best = scores.argmax(axis=1)
    winner = gallery_labels[best]
    distinct = (gallery_labels[None, :] != winner[:, None])
    second = np.where(distinct, scores, -np.inf).max(1)
    top = scores[row, best]
    background_count = distinct.sum(axis=1)
    background = np.where(distinct, scores, 0).astype(np.float64)
    cohort_mean = background.sum(axis=1) / background_count
    cohort_var = np.square(background).sum(axis=1) / background_count - np.square(cohort_mean)
    cohort_z = (top - cohort_mean) / np.sqrt(np.maximum(cohort_var, 1e-12))
    features = np.column_stack((top, top - second, cohort_z)).astype(np.float64)
    return features, winner == query_labels, np.isin(query_labels, gallery_labels)


def fit_probability(name, features, labels):
    if name == "constant" or np.unique(labels).size < 2:
        return {"kind": "constant", "value": float(labels.mean())}
    if name == "isotonic_cosine":
        fitted = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip").fit(features[:, 0], labels)
        return {"kind": "isotonic", "x": fitted.X_thresholds_.tolist(), "y": fitted.y_thresholds_.tolist()}
    columns = [0] if name == "logistic_cosine" else [0, 1]
    fitted = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    fitted.fit(features[:, columns], labels)
    scaler, logistic = fitted.steps[0][1], fitted.steps[1][1]
    return {"kind": "logistic", "columns": columns, "center": scaler.mean_.tolist(),
            "scale": scaler.scale_.tolist(), "coef": logistic.coef_[0].tolist(),
            "intercept": float(logistic.intercept_[0])}


def apply_probability(fit, features):
    if fit["kind"] == "constant":
        return np.full(len(features), fit["value"])
    if fit["kind"] == "isotonic":
        return np.interp(features[:, 0], fit["x"], fit["y"])
    logits = ((features[:, fit["columns"]] - fit["center"]) / fit["scale"]) @ fit["coef"] + fit["intercept"]
    return 1 / (1 + np.exp(-np.clip(logits, -50, 50)))


def gate_scores(name, features, fusion):
    if name == "cosine":
        return features[:, 0]
    if name == "distinct_identity_margin":
        return features[:, 1]
    if name == "gallery_cohort_z":
        return features[:, 2]
    if name == "logistic_fusion":
        return apply_probability(fusion, features)
    raise ValueError("Unknown candidate gate")


def acceptance(accepted, known, correct):
    false_unknown = int(sum(accepted & ~known))
    unknown = int(sum(~known))
    correct_known = int(sum(accepted & correct & known))
    known_count = int(sum(known))
    return {
        "unknown_accepts": false_unknown,
        "unknown_count": unknown,
        "unknown_far": false_unknown / unknown,
        "unknown_far_upper95_one_sided": float(beta.ppf(.95, false_unknown + 1, unknown - false_unknown))
        if false_unknown < unknown else 1.0,
        "correct_known_accepts": correct_known,
        "known_count": known_count,
        "correct_known_accept_rate": correct_known / known_count,
        "known_wrong_accepts": int(sum(accepted & known & ~correct)),
        "known_rejections": int(sum(~accepted & known)),
        "accepted_precision": correct_known / int(sum(accepted)) if accepted.any() else None,
    }


def gate_and_calibration(features, correct, known, groups):
    # Use the same identity folds for all models, regardless of which they rank correctly.
    strata = known.astype(int)
    folds = StratifiedGroupKFold(5, shuffle=True, random_state=812)
    methods = ("cosine", "distinct_identity_margin", "gallery_cohort_z", "logistic_fusion")
    calibrators = ("constant", "logistic_cosine", "logistic_top_and_margin", "isotonic_cosine")
    out_scores = {name: np.empty(len(correct)) for name in methods}
    out_accept = {name: np.empty(len(correct), dtype=bool) for name in methods}
    out_prob = {name: np.empty(len(correct)) for name in calibrators}
    for fit, held in folds.split(features, strata, groups):
        fitted = {name: fit_probability(name, features[fit], correct[fit]) for name in calibrators}
        fusion = fitted["logistic_top_and_margin"]
        for name in calibrators:
            out_prob[name][held] = apply_probability(fitted[name], features[held])
        for name in methods:
            training_scores = gate_scores(name, features[fit], fusion)
            cutoff = select_candidate_cutoff(training_scores, known[fit], correct[fit], TARGET_FAR)["threshold"]
            held_scores = gate_scores(name, features[held], fusion)
            out_scores[name][held] = held_scores
            out_accept[name][held] = held_scores >= cutoff
    outcomes = {
        name: {**acceptance(out_accept[name], known, correct),
               "correctness_auc": float(roc_auc_score(correct, out_scores[name])),
               "correctness_ap": float(average_precision_score(correct, out_scores[name]))}
        for name in methods
    }
    feasible = [name for name in methods if outcomes[name]["unknown_far"] <= TARGET_FAR]
    selected = (max(feasible, key=lambda name: (outcomes[name]["correct_known_accept_rate"],
                                                -outcomes[name]["unknown_far"]))
                if feasible else min(methods, key=lambda name: (outcomes[name]["unknown_far"],
                                                               -outcomes[name]["correct_known_accept_rate"])))
    calibration = {
        name: {"brier": float(brier_score_loss(correct, out_prob[name])),
               "log_loss": float(log_loss(correct, out_prob[name], labels=[0, 1])),
               "ece": expected_calibration_error(out_prob[name], correct),
               "correctness_auc": float(roc_auc_score(correct, out_prob[name])),
               "correctness_ap": float(average_precision_score(correct, out_prob[name]))}
        for name in calibrators
    }
    best_calibration = min(calibrators, key=lambda name: calibration[name]["brier"])
    fusion = fit_probability("logistic_top_and_margin", features, correct)
    chosen = gate_scores(selected, features, fusion)
    cutoff = select_candidate_cutoff(chosen, known, correct, TARGET_FAR)["threshold"]
    return {"validation_grouped_cv": outcomes, "calibration_grouped_cv": calibration,
            "gate": selected, "cutoff": cutoff, "fusion": fusion,
            "probability_method": best_calibration,
            "constant_validation_prevalence": float(correct.mean()),
            "probability_fit": fit_probability(best_calibration, features, correct),
            "refitted_validation": acceptance(chosen >= cutoff, known, correct)}


def gray(images):
    return images.mean(1, keepdim=True).expand_as(images)


def evaluate_run(run, gallery_x, gl, query_x, ql, known_count):
    training = json.loads((run / "training.json").read_text(encoding="utf-8"))
    profile = training["profile"]
    if profile != PROFILES[training["variant"]] or training["scope"] != "training and original validation only":
        raise ValueError(f"Unrecognized development checkpoint: {run}")
    model = FindKinEmbedding(training["dimension"], spatial_bins=profile["bins"])
    path = run / "model.pt"
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    g, q = embed(model, gallery_x), embed(model, query_x)
    matrix = q @ g.T
    matrix_known = matrix[:known_count]
    eq = ql[:known_count, None] == gl[None, :]
    levels = [.05, .5, .95]
    separation = {
        "genuine_quantiles": np.quantile(matrix_known[eq], levels).tolist(),
        "impostor_quantiles": np.quantile(matrix_known[~eq], levels).tolist(),
        "pair_auc": float(roc_auc_score(eq.ravel(), matrix_known.ravel())),
        "pair_ap": float(average_precision_score(eq.ravel(), matrix_known.ravel())),
        "mean_embedding_resultant_length": float(np.linalg.norm(q[:known_count].mean(0))),
    }
    clean = retrieval_rank_metrics(q[:known_count], ql[:known_count], g, gl)
    features, correct, known = candidate_rows(matrix, ql, gl)
    operating = gate_and_calibration(features, correct, known, ql)
    robust = {}
    gray_gallery = embed(model, gray(gallery_x))
    worst_conditions = {
        "brightness": (g, query_x * .55),
        "grayscale": (gray_gallery, gray(query_x)),
        "blur": (g, corruption(query_x, "blur", 5)),
    }
    for name, (gallery_values, input_images) in worst_conditions.items():
        queries = embed(model, input_images)
        changed, right, present = candidate_rows(queries @ gallery_values.T, ql, gl)
        gate = gate_scores(operating["gate"], changed, operating["fusion"])
        robust[name] = {
            **retrieval_rank_metrics(queries[:known_count], ql[:known_count], gallery_values, gl),
            **acceptance(gate >= operating["cutoff"], present, right),
        }
    speed = median(measure_latency(model, image_size=64, repeats=40)["mean_ms"] for _ in range(3))
    cv = operating["validation_grouped_cv"][operating["gate"]]
    values = {"map": clean["mean_average_precision"], "rank1": clean["rank1_accuracy"],
              "brightness_map": robust["brightness"]["mean_average_precision"],
              "grayscale_map": robust["grayscale"]["mean_average_precision"],
              "correct_accept": cv["correct_known_accept_rate"],
              "far_excess": max(0, cv["unknown_far"] - TARGET_FAR)}
    return {
        "variant": training["variant"], "seed": training["seed"], "best_epoch": training["best_epoch"],
        "model": str(path), "checkpoint_sha256": sha256(path.read_bytes()).hexdigest(),
        "training_source_sha256": training["training_source_sha256"],
        "profile": profile, "clean": clean, "separation": separation, "robustness": robust,
        "operating": operating, "score": sum(SCORE_WEIGHTS[k] * values[k] for k in SCORE_WEIGHTS),
        "forward_ms": speed, "parameters": sum(p.numel() for p in model.parameters()),
        "checkpoint_bytes": path.stat().st_size,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--freeze", type=Path)
    parser.add_argument("--fresh", type=Path, default=Path("data/manifests/lfw-tuning-fresh.locked.json"))
    args = parser.parse_args()
    if args.output.exists() or (args.freeze and args.freeze.exists()):
        parser.error("Choose new output paths")
    torch.set_num_threads(4)
    baseline = FindKinConfig.load(BASE_CONFIG)
    val = create_dataset(baseline, ("val_gallery", "val", "val_unknown"))
    g, gl = tensorize(val["val_gallery"])
    known_x, known_labels = tensorize(val["val"])
    unk_x, unk_labels = tensorize(val["val_unknown"])
    q = torch.cat((known_x, unk_x))
    labels = torch.cat((known_labels, unk_labels)).numpy()
    results = [evaluate_run(path.parent, g, gl.numpy(), q, labels, len(known_x))
               for path in sorted(args.models.glob("*/*/training.json"))]
    by_variant = {}
    for row in results:
        by_variant.setdefault(row["variant"], []).append(row)
        print(f"{row['variant']} seed {row['seed']} score {row['score']:.4f} "
              f"mAP {row['clean']['mean_average_precision']:.4f} Rank-1 {row['clean']['rank1_accuracy']:.4f}",
              flush=True)
    if not by_variant:
        raise ValueError("No complete models found")
    min_seeds = 2 if args.freeze else 1
    considered = {name: runs for name, runs in by_variant.items() if len(runs) >= min_seeds}
    if not considered:
        raise ValueError("At least two seeds per finalist are required to freeze")
    ranking = sorted(considered, key=lambda name: (
        -mean(row["score"] for row in considered[name]), mean(row["forward_ms"] for row in considered[name])
    ))
    report = {"scope": "original validation, grouped five-fold tuning diagnostics",
              "weights": SCORE_WEIGHTS, "ranking": ranking, "runs": results}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    if args.freeze:
        winner = next(row for row in considered[ranking[0]] if row["seed"] == 42)
        source = sha256(Path(baseline.lfw_manifest).read_bytes()).hexdigest()
        expected_train = sha256(EXPANSION.read_bytes()).hexdigest() if winner["profile"]["expanded"] else source
        if winner["training_source_sha256"] != expected_train:
            raise ValueError("Training manifest mismatch")
        # Hash the companion bytes for integrity only. No images or scores are opened.
        fresh_digest = sha256(args.fresh.read_bytes()).hexdigest()
        if json.loads(EXPANSION.read_bytes())["fresh_manifest_sha256"] != fresh_digest:
            raise ValueError("Fresh evaluation reservation changed")
        frozen = {
            "status": "awaiting separate final-evaluation approval", "selected": winner,
            "ranking": ranking, "validation_evidence_sha256": sha256(args.output.read_bytes()).hexdigest(),
            "architecture": {"embedding_dim": 128, "spatial_bins": winner["profile"]["bins"]},
            "preprocessing": {"image_size": 64, "channels": "RGB", "resize": "bicubic", "pixel_divisor": 255},
            "development_manifest_sha256": source, "fresh_manifest": str(args.fresh),
            "implementation_sha256": {p: sha256(Path(p).read_bytes()).hexdigest() for p in
                                       ("findkin/models.py", "findkin/data.py", "findkin/lfw_tune_select.py")},
            "fresh_manifest_sha256": fresh_digest,
        }
        write_json(args.freeze, frozen)
    print("Ranking:", ranking, flush=True)


if __name__ == "__main__":
    main()
