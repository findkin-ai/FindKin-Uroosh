"""Train the fixed LFW study and score clean test only after validation freezing."""
import argparse
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from statistics import mean, stdev

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader

from findkin.calibration import apply_calibrator, calibration_bins, expected_calibration_error, fit_calibrator
from findkin.config import FindKinConfig
from findkin.data import seed_everything
from findkin.efficiency import dynamic_quantization, measure_latency
from findkin.evaluate import summarize_retrieval
from findkin.models import FindKinEmbedding
from findkin.real_pilot import corner_rgb, select_candidate_cutoff, write_json
from findkin.retrieval import build_gallery
from findkin.robustness import corruption
from findkin.train import create_dataset, train


SEEDS = (42, 123, 2026)
VARIANTS = {
    "baseline": {},
    "input48": {"image_size": 48},
    "embedding64": {"embedding_dim": 64},
    "horizontal_flip": {"horizontal_flip": True},
    "label_smoothing": {"label_smoothing": 0.1},
}


def fit_models(base, model_root):
    results = {}
    for name, changes in VARIANTS.items():
        rows = []
        for seed in SEEDS:
            dest = model_root / name / f"seed-{seed}"
            cfg = replace(base, seed=seed, output_dir=str(dest), **changes)
            if dest.exists():
                saved = FindKinConfig.load(dest / "config.json")
                manifest_digest = sha256(Path(cfg.lfw_manifest).read_bytes()).hexdigest()
                expected = replace(cfg, lfw_manifest_sha256=manifest_digest, output_dir=saved.output_dir,
                                   training_identity_ids=saved.training_identity_ids)
                if (saved != expected or not saved.training_identity_ids
                        or Path(saved.output_dir).resolve() != dest.resolve()):
                    raise ValueError(f"Existing artifact does not match this study: {dest}")
            else:
                print(f"Training {name} seed {seed}", flush=True)
                train(cfg)
            history = json.loads((dest / "history.json").read_text(encoding="utf-8"))
            timing = dest / "timing.json"
            seconds = json.loads(timing.read_text(encoding="utf-8"))["seconds"] if timing.is_file() else None
            print(f"{name} seed {seed} validation Rank-1 {history[-1]['val_rank1']:.4f}", flush=True)
            rows.append({"seed": seed, "history": history, "seconds": seconds})
        results[name] = {
            "runs": rows,
            "rank1_mean": mean(row["history"][-1]["val_rank1"] for row in rows),
            "rank1_sd": stdev(row["history"][-1]["val_rank1"] for row in rows),
            "map_mean": mean(row["history"][-1]["val_map"] for row in rows),
            "map_sd": stdev(row["history"][-1]["val_map"] for row in rows),
        }
    return results


def load_seed(model_root, variant):
    root = model_root / variant / "seed-42"
    cfg = FindKinConfig.load(root / "config.json")
    checkpoint = root / "findkin_embedding.pt"
    return checkpoint, cfg, FindKinEmbedding.load(checkpoint, cfg.embedding_dim).eval()


@torch.inference_mode()
def transformed_embeddings(model, probes, apply):
    vectors, labels = [], []
    for images, target, _ in DataLoader(probes, batch_size=64):
        vectors.append(model(apply(images)).numpy())
        labels.extend(target.tolist())
    return np.concatenate(vectors), np.asarray(labels)


def details(scores, probe_labels, gallery_labels):
    best = scores.argmax(axis=1)
    copies = scores[np.arange(len(best)), best].astype(np.float64)
    expected = np.isin(probe_labels, gallery_labels)
    correct = gallery_labels[best] == probe_labels
    return best, copies, expected, correct


def calibration_measurement(top, correct, calibrator):
    raw = np.clip((top + 1) / 2, 0, 1)
    result = {}
    for key, probability in (("mapped_cosine_diagnostic", raw), ("fitted", None)):
        if key == "fitted":
            if calibrator is None:
                continue
            probability = apply_calibrator(top, *calibrator)
        result[key] = {
            "ece": expected_calibration_error(probability, correct),
            "brier": float(np.mean((probability - correct) ** 2)),
            "bins": calibration_bins(probability, correct),
        }
    return result


def score(embeddings, datasets, gallery_name, known_name, unknown_name, cutoff):
    g, gl = embeddings(datasets[gallery_name])
    probes = ConcatDataset((datasets[known_name], datasets[unknown_name]))
    q, ql = embeddings(probes)
    metrics, scores = summarize_retrieval(q, ql, g, gl, cutoff)
    return metrics, scores, (g, gl, ql, probes)


def measure(model, image_size):
    stats = measure_latency(model, image_size=image_size, repeats=80)
    buffer = BytesIO()
    torch.save(model.state_dict(), buffer)
    return {**stats, "state_dict_bytes": buffer.tell(), "image_size": image_size}


def robust_tests(model, probes, vectors, labels, cutoff):
    conditions = {
        "brightness_55pct": lambda x: x * 0.55,
        "box_blur_5px": lambda x: corruption(x, "blur", 5),
        "jpeg_quality_35": lambda x: corruption(x, "jpeg", 1.5),
        "occlusion_30pct_side": lambda x: corruption(x, "occlusion", 2),
    }
    output = {}
    for name, apply in conditions.items():
        q, ql = transformed_embeddings(model, probes, apply)
        summary, _ = summarize_retrieval(q, ql, vectors, labels, cutoff)
        output[name] = summary
    return output


def cmc(scores, ql, gl):
    known = np.isin(ql, gl)
    relevant = gl[np.argsort(-scores[known], axis=1, kind="stable")] == ql[known, None]
    return np.maximum.accumulate(relevant, axis=1).mean(axis=0).tolist()


def choose_failures(scores, ql, gl, cutoff):
    best, top, known, correct = details(scores, ql, gl)
    failures = []
    for i in np.flatnonzero((known != (top >= cutoff)) | (known & ~correct))[:5]:
        ordered = np.argsort(-scores[i], kind="stable")
        relevant = np.flatnonzero(gl[ordered] == ql[i])
        failures.append({
            "query_index": int(i), "top_gallery_index": int(best[i]), "enrolled": bool(known[i]),
            "rank_of_first_correct": int(relevant[0] + 1) if relevant.size else None,
            "top_cosine": float(top[i]), "margin_top_two": float(top[i] - scores[i, ordered[1]]),
            "accepted": bool(top[i] >= cutoff), "top_correct": bool(correct[i]),
        })
    return failures


def run(base, model_root, output):
    if output.exists():
        raise FileExistsError(f"Choose a new study output: {output}")
    if base.dataset_kind != "lfw" or base.device != "cpu":
        raise ValueError("The frozen LFW study uses CPU")
    ablations = fit_models(base, model_root)
    selected = max(VARIANTS, key=lambda name: (ablations[name]["rank1_mean"], ablations[name]["map_mean"]))
    checkpoint, cfg, model = load_seed(model_root, selected)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output / "ablation-validation.json", ablations)
    seed_everything(cfg.seed)
    untrained = FindKinEmbedding(cfg.embedding_dim).eval()
    comparisons = {
        "trained_cnn": (cfg, lambda dataset: build_gallery(model, dataset)),
        "untrained_cnn": (cfg, lambda dataset: build_gallery(untrained, dataset)),
        "corner_rgb": (cfg, corner_rgb),
    }
    _, base_cfg, full = load_seed(model_root, "baseline")
    _, compact_cfg, compact = load_seed(model_root, "embedding64")
    _, low_cfg, low = load_seed(model_root, "input48")
    efficiency_models = {"reference_fp32": (base_cfg, full), "smaller_embedding": (compact_cfg, compact),
                         "smaller_input": (low_cfg, low)}
    quantization_error = None
    try:
        quantized = dynamic_quantization(full)
        quantized(torch.zeros(1, 3, base_cfg.image_size, base_cfg.image_size))
        efficiency_models["linear_int8"] = (base_cfg, quantized)
    except (AttributeError, RuntimeError, NotImplementedError, ImportError) as exc:
        quantization_error = type(exc).__name__ + ": " + str(exc)
    for name, (config, net) in efficiency_models.items():
        comparisons[name] = config, lambda dataset, network=net: build_gallery(network, dataset)
    operating_points = {}
    calibrator = None
    for name, (config, embed) in comparisons.items():
        validation = create_dataset(config, ("val_gallery", "val", "val_unknown"))
        _, matrix, (_, gl, ql, _) = score(embed, validation, "val_gallery", "val", "val_unknown", .5)
        _, top, known, correct = details(matrix, ql, gl)
        point = select_candidate_cutoff(top, known, correct, .05)
        operating_points[name] = point
        if name == "trained_cnn" and 0 < correct.sum() < len(correct):
            calibrator = fit_calibrator(top, correct)
    frozen = {
        "partition": "validation", "target_unknown_far": .05,
        "selected_variant": selected, "seed": cfg.seed,
        "manifest_sha256": cfg.lfw_manifest_sha256,
        "checkpoint_sha256": sha256(checkpoint.read_bytes()).hexdigest(),
        "checkpoint": str(checkpoint), "models": operating_points,
        "calibrator": list(calibrator) if calibrator else None,
    }
    write_json(output / "operating-point.json", frozen)
    print(f"Operating point frozen for {selected}; evaluating clean test.", flush=True)

    clean, curves = {}, {}
    for name, (config, embed) in comparisons.items():
        test = create_dataset(config, ("gallery", "in_dist_test", "ood_unknown"))
        cutoff = operating_points[name]["threshold"]
        metrics, matrix, (g, gl, ql, probes) = score(embed, test, "gallery", "in_dist_test", "ood_unknown", cutoff)
        clean[name] = metrics
        if name in ("trained_cnn", "untrained_cnn", "corner_rgb"):
            curves[name] = cmc(matrix, ql, gl)
        if name == "trained_cnn":
            _, top, _, correct = details(matrix, ql, gl)
            calibration = calibration_measurement(top, correct, calibrator)
            robustness = robust_tests(model, probes, g, gl, cutoff)
            same_gray = lambda images: images.mean(dim=1, keepdim=True).expand_as(images)
            gray_g, _ = transformed_embeddings(model, test["gallery"], same_gray)
            gray_q, _ = transformed_embeddings(model, probes, same_gray)
            gray_summary, _ = summarize_retrieval(gray_q, ql, gray_g, gl, cutoff)
            robustness["grayscale_both_sides"] = gray_summary
            failures = choose_failures(matrix, ql, gl, cutoff)
            from findkin.lfw_visuals import save_attributions
            save_attributions(model, probes, g, failures, output / "failure-attribution.png")
    efficiency = {
        name: {**measure(net, config.image_size), "test_rank1": clean[name]["rank1_accuracy"]}
        for name, (config, net) in efficiency_models.items()
    }
    for name, record in efficiency.items():
        record["dominated_on_size_rank"] = any(
            other["state_dict_bytes"] <= record["state_dict_bytes"] and other["test_rank1"] >= record["test_rank1"]
            and (other["state_dict_bytes"] < record["state_dict_bytes"] or other["test_rank1"] > record["test_rank1"])
            for key, other in efficiency.items() if key != name
        )
    report = {
        "dataset": "LFW funneled custom held-out retrieval",
        "torch": str(torch.__version__), "cpu_threads": torch.get_num_threads(),
        "operating_point": frozen, "ablations": ablations, "clean_test": clean, "cmc": curves,
        "robustness": robustness, "calibration": calibration, "efficiency": efficiency,
        "quantization_error": quantization_error, "failures": failures, "locked_shift": "closed",
    }
    write_json(output / "metrics.json", report)
    from findkin.lfw_visuals import plot_results
    plot_results(report, output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--model-root", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(FindKinConfig.load(args.config), args.model_root, args.output)


if __name__ == "__main__":
    main()
