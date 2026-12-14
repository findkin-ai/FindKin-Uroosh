"""Summarize saved experiment evidence without accessing evaluation images."""
import json


def load_evidence(root):
    def read(path):
        return json.loads((root / path).read_bytes())

    def metrics(item, *fields):
        return {key: item[key] for key in fields}

    base = "results/lfw/"
    compliance = base + "compliance/"
    final = read(base + "tuning-v2/fresh-final.json")
    tuning = read(base + "tuning-v2/validation.json")
    comparison = read(base + "tuning-v2/comparison-original-validation.json")
    local_training = "outputs/lfw-tuning-v2/spatial_triplet/seed-42/training.json"
    training = read(local_training if (root / local_training).is_file() else
                    base + "tuning-v2/training-history-public.json")
    ablations = read(compliance + "verified-ablations.json")["checkpoint_configs_and_metrics"]
    reliability = read(compliance + "crossfit-reliability.json")["methods"]
    development = read(compliance + "development-metrics.json")
    shift = read(compliance + "locked-shift.json")["models"]
    study = read(base + "study/metrics.json")["clean_test"]
    return {
        "final": {key: final[key] for key in ("retrieval", "acceptance", "calibration", "candidate_discrimination")},
        "history": [metrics(row, "epoch", "train_loss", "val_rank1", "val_map", "val_retrieval_nll_scale16")
                    for row in training["history"]],
        "ablation": [{"model": key, **metrics(row, "rank1_mean", "rank1_sd", "map_mean")}
                     for key, row in ablations.items()],
        "validation": [{"model": row["variant"], "seed": row["seed"], "epoch": row["best_epoch"],
                        **metrics(row["clean"], "rank1_accuracy", "mean_average_precision")}
                       for row in tuning["runs"]],
        "exploratory": [{"model": key, **metrics(study[key], "rank1_accuracy", "recall_at_5")}
                        for key in ("trained_cnn", "untrained_cnn", "corner_rgb")],
        "comparison": metrics(comparison, "old_rank1", "new_rank1", "paired_identity_mean_improvement"),
        "reliability": reliability,
        "efficiency": [{"model": key, **metrics(row, "logical_parameters", "model_bytes", "latency_ms",
                                                "rank1_accuracy", "unknown_far",
                                                "dominated_by_model_bytes_latency_ms")}
                       for key, row in development["efficiency"].items()],
        "stress": [{"condition": key, **metrics(row, "rank1_accuracy", "unknown_far")}
                   for key, row in development["stress"].items()],
        "shift": [{"model": key,
                   "clean": row["unshifted_locked_probes"]["rank1_accuracy"],
                   "shifted": row["shifted_locked_probes"]["rank1_accuracy"],
                   "rejected": row["shifted_locked_probes"]["rejected"]}
                  for key, row in shift.items()],
    }
