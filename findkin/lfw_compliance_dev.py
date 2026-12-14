"""Audit efficiency, robustness, calibration and failures on development data only."""
import argparse
from copy import deepcopy
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import platform
from statistics import median
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from sklearn.datasets import load_sample_images
from torch import nn
import torch

from findkin.calibration import calibration_bins, expected_calibration_error
from findkin.config import FindKinConfig
from findkin.data import SyntheticIdentityDataset
from findkin.efficiency import dynamic_quantization
from findkin.evaluate import summarize_retrieval
from findkin.lfw_tune import BASE_CONFIG, embed, tensorize, write_json
from findkin.lfw_tune_final import check_digest
from findkin.lfw_tune_select import acceptance, apply_probability, candidate_rows
from findkin.lfw_visuals import cosine_cam
from findkin.models import FindKinEmbedding
from findkin.robustness import corruption
from findkin.train import create_dataset


OUTPUT = Path("results/lfw/compliance")
FREEZE = Path("results/lfw/tuning-v2/freeze.json")
FINAL = Path("results/lfw/tuning-v2/fresh-final.json")


@torch.no_grad()
def slim_channels(original, keep_fraction=.75):
    """Physically remove low-L1 filters and propagate channel indices."""
    if not 0 < keep_fraction <= 1:
        raise ValueError("keep_fraction must be in (0,1]")
    model = deepcopy(original)
    kept = torch.arange(3)
    for layer in (0, 4, 8):
        source = original.backbone[layer]
        count = max(1, round(keep_fraction * source.out_channels))
        norm = source.weight.abs().sum((1, 2, 3))
        chosen = torch.argsort(norm, descending=True, stable=True)[:count].sort().values
        conv = nn.Conv2d(len(kept), count, source.kernel_size, stride=source.stride,
                         padding=source.padding, bias=source.bias is not None)
        conv.weight.copy_(source.weight[chosen][:, kept])
        if conv.bias is not None:
            conv.bias.copy_(source.bias[chosen])
        model.backbone[layer] = conv
        old_bn = original.backbone[layer + 1]
        new_bn = nn.BatchNorm2d(count, eps=old_bn.eps, momentum=old_bn.momentum)
        for name in ("weight", "bias", "running_mean", "running_var"):
            getattr(new_bn, name).copy_(getattr(old_bn, name)[chosen])
        new_bn.num_batches_tracked.copy_(old_bn.num_batches_tracked)
        model.backbone[layer + 1] = new_bn
        kept = chosen
    dense = original.backbone[13]
    pooled_cells = dense.in_features // original.backbone[8].out_channels
    columns = (kept[:, None] * pooled_cells + torch.arange(pooled_cells)).reshape(-1)
    projection = nn.Linear(len(columns), dense.out_features, bias=dense.bias is not None)
    projection.weight.copy_(dense.weight[:, columns])
    if projection.bias is not None:
        projection.bias.copy_(dense.bias)
    model.backbone[13] = projection
    return model.eval()


@torch.inference_mode()
def timings(models, sample, warmup=20, repeats=100, trials=5):
    names = list(models)
    records = {name: [] for name in names}
    for model in models.values():
        model.eval()
        for _ in range(warmup):
            model(sample)
    for trial in range(trials):
        order = names[trial % len(names):] + names[:trial % len(names)]
        for name in order:
            start = perf_counter()
            output = models[name]
            for _ in range(repeats):
                output(sample)
            records[name].append((perf_counter() - start) * 1000 / repeats)
    return records


def measure(probes, ql, gallery, gl, cutoff):
    summary, scores = summarize_retrieval(probes, ql, gallery, gl, cutoff)
    features, right, known = candidate_rows(scores, ql, gl)
    return {**summary, **acceptance(features[:, 0] >= cutoff, known, right)}, scores


def pareto(data, costs):
    for name, line in data.items():
        line["dominated_by_" + "_".join(costs)] = [
            other for other, row in data.items() if other != name
            and row["rank1_accuracy"] >= line["rank1_accuracy"]
            and all(row[k] <= line[k] for k in costs)
            and (row["rank1_accuracy"] > line["rank1_accuracy"] or any(row[k] < line[k] for k in costs))
        ]


def efficiency(model, gallery_x, gl, query_x, ql, cutoff):
    slim = slim_channels(model)
    models = {"FP32 reference": model, "Slim FP32": slim,
              "Linear INT8": dynamic_quantization(model), "Slim + linear INT8": dynamic_quantization(slim)}
    base_counts = {"FP32 reference": sum(p.numel() for p in model.parameters()),
                   "Slim FP32": sum(p.numel() for p in slim.parameters())}
    durations = timings(models, query_x[:1].contiguous())
    results = {}
    for name, variant in models.items():
        state = BytesIO()
        torch.save(variant.state_dict(), state)
        g = embed(variant, gallery_x)
        q = embed(variant, query_x)
        metrics, _ = measure(q, ql, g, gl, cutoff)
        count = base_counts["Slim FP32" if name.startswith("Slim") else "FP32 reference"]
        results[name] = {"logical_parameters": count, "model_bytes": state.tell(),
                         "latency_trials_ms": durations[name], "latency_ms": median(durations[name]),
                         "rank1_accuracy": metrics["rank1_accuracy"], "recall_at_5": metrics["recall_at_5"],
                         "mean_average_precision": metrics["mean_average_precision"],
                         "unknown_far": metrics["unknown_far"], "correct_known_accepts": metrics["correct_known_accepts"],
                         "known_wrong_accepts": metrics["known_wrong_accepts"], "known_rejections": metrics["known_rejections"]}
    base = results["FP32 reference"]
    for row in results.values():
        row["rank1_delta"] = row["rank1_accuracy"] - base["rank1_accuracy"]
        row["latency_delta_ms"] = row["latency_ms"] - base["latency_ms"]
    pareto(results, ("model_bytes", "latency_ms"))
    pareto(results, ("model_bytes", "latency_ms", "unknown_far"))
    return results


def mask_at(x, y, left, size=24):
    result = x.clone()
    result[:, :, y:y + size, left:left + size] = 0
    return result


def procedural_inputs(seed=341):
    rng = np.random.default_rng(seed)
    sets = []
    for size in (4, 8, 16):
        grid = torch.from_numpy(rng.random((32, 3, size, size), dtype=np.float32))
        sets.append(torch.nn.functional.interpolate(grid, size=(64, 64), mode="bilinear", align_corners=False))
    return torch.cat(sets)


def ood_examples(model, g, cutoff):
    avatar = SyntheticIdentityDataset(8, 6, 64, seed=341)
    assets = load_sample_images()
    real = torch.stack([torch.from_numpy(np.asarray(Image.fromarray(image).resize(
        (64, 64), Image.Resampling.BICUBIC), dtype=np.float32).transpose(2, 0, 1) / 255)
                        for image in assets.images])
    groups = {"synthetic_face_like": tensorize(avatar)[0],
              "procedural_non_face": procedural_inputs(), "packaged_natural_non_face": real}
    summary = {}
    for name, images in groups.items():
        top = (embed(model, images) @ g.T).max(axis=1)
        summary[name] = {"probes": len(images), "accepted": int(np.sum(top >= cutoff)),
                         "accept_rate": float(np.mean(top >= cutoff)),
                         "top_cosine_quantiles_05_50_95": np.quantile(top, [.05, .5, .95]).tolist()}
    return summary


def scenario(name, scores, labels, gallery, cutoff):
    best = scores.argmax(1)
    row = np.arange(len(best))
    actual = gallery[best]
    expected = np.isin(labels, gallery)
    return {"name": name, "best": best, "correct": actual == labels,
            "enrolled": expected, "accepted": scores[row, best] >= cutoff, "top": scores[row, best]}


def failure_cases(model, images_by_condition, scores_by_condition, ql, g, gl, cutoff, fit, output):
    rows = []
    measured = {name: scenario(name, scores, ql, gl, cutoff)
                for name, scores in scores_by_condition.items()}
    clean = measured["clean"]
    specs = [
        ("Accepted unknown", "clean", ~clean["enrolled"] & clean["accepted"],
         "The maximum impostor cosine exceeds the cutoff.", "Collect diverse unknown validation probes and test stronger rejection scores."),
        ("Rejected genuine leader", "clean", clean["correct"] & ~clean["accepted"],
         "A genuine first-ranked image lies below the cutoff.", "Improve same-identity score separation before adjusting the cutoff."),
        ("Accepted wrong enrolled candidate", "clean", clean["enrolled"] & ~clean["correct"] & clean["accepted"],
         "An impostor outranks the genuine gallery and exceeds the cutoff.", "Train with harder sampled identities and test on a new development cohort."),
    ]
    for name, headline, fix in (
        ("low_light", "Low-light rank failure", "Validate brightness augmentation on a separate cohort."),
        ("blur", "Blur-induced rank failure", "Add blur augmentation and validate multiscale features."),
        ("center_mask", "Central-region masking failure", "Validate occlusion-aware training and quality warnings."),
    ):
        specs.append((headline, name, clean["correct"] & ~measured[name]["correct"],
                      "The same query ranked correctly before this single perturbation.", fix))
    specs.append(("Wrong first rank", "clean", clean["enrolled"] & ~clean["correct"],
                  "The first genuine image has rank greater than one.", "Improve the embedding with additional pose and appearance variation."))
    selected = set()
    for title, condition, candidates, evidence, fix in specs:
        current = measured[condition]
        index = next((int(i) for i in np.argsort(-current["top"], kind="stable")
                      if candidates[i] and i not in selected), None)
        if index is None:
            continue
        selected.add(index)
        order = np.argsort(-scores_by_condition[condition][index], kind="stable")
        ranks = np.flatnonzero(gl[order] == ql[index])
        top = float(current["top"][index])
        rows.append({"case": len(rows) + 1, "type": title, "condition": condition, "query_index": index,
                     "expected": "rank an enrolled identity first" if current["enrolled"][index] else "reject unknown",
                     "accepted": bool(current["accepted"][index]), "top_correct": bool(current["correct"][index]),
                     "first_genuine_rank": int(ranks[0] + 1) if ranks.size else None,
                     "top_cosine": top, "clean_top_cosine": float(clean["top"][index]),
                     "clean_top_correct": bool(clean["correct"][index]), "cutoff": cutoff,
                     "fitted_development_probability": float(apply_probability(fit, np.array([[top, 0.0]]))[0]),
                     "observed_mechanism": evidence, "proposed_validation_experiment": fix,
                     "top_gallery_index": int(current["best"][index])})
    if len(rows) < 5:
        raise ValueError("At least five distinct measured cases are required")
    fig, axes = plt.subplots(2, len(rows), figsize=(2.0 * len(rows), 4.4), squeeze=False, layout="constrained")
    for j, item in enumerate(rows):
        idx, condition = item["query_index"], item["condition"]
        top = item["top_gallery_index"]
        for i, name in enumerate(("clean", condition)):
            query = images_by_condition[name][idx]
            cam = cosine_cam(model, query, g[top])
            if i == 0:
                axes[0, j].set_title(f"Case {item['case']}: clean")
            else:
                axes[1, j].set_title(condition.replace("_", " "))
            axes[i, j].imshow(cam, cmap="magma", vmin=0, vmax=1)
            axes[i, j].axis("off")
    fig.suptitle("Cosine attribution to the same top candidate for each case")
    fig.savefig(output / "development-failure-cams.png", dpi=180)
    plt.close(fig)
    return rows


def plots(trade, stress, ood, reliability, output):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.3), layout="constrained")
    markers = ("o", "s", "^", "D")
    for marker, (name, row) in zip(markers, trade.items()):
        axes[0].scatter(row["model_bytes"] / 1024, row["rank1_accuracy"], marker=marker, s=70, label=name)
        axes[1].scatter(row["latency_ms"], row["rank1_accuracy"], marker=marker, s=70, label=name)
    for ax, label in zip(axes, ("Serialized state (KiB)", "CPU latency (ms/image)")):
        ax.set(xlabel=label, ylabel="Validation Rank-1", title="Frozen model efficiency comparison")
        ax.grid(alpha=.25)
        ax.legend(frameon=False, fontsize=8)
    fig.savefig(output / "development-pareto.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.6), layout="constrained")
    y = np.arange(len(stress))
    axes[0].barh(y - .17, [item["rank1_accuracy"] for item in stress.values()], height=.32, label="Rank-1")
    axes[0].barh(y + .17, [item["unknown_far"] for item in stress.values()], height=.32, label="Unknown FAR")
    axes[0].set(yticks=y, yticklabels=list(stress), xlabel="Rate", title="LFW validation perturbations")
    axes[0].invert_yaxis()
    axes[0].legend(frameon=False)
    axes[1].barh(range(len(ood)), [item["accept_rate"] for item in ood.values()])
    axes[1].set(yticks=range(len(ood)), yticklabels=[k.replace("_", " ") for k in ood],
                xlim=(0, 1), xlabel="Fraction accepted", title="Off-domain probes")
    axes[1].invert_yaxis()
    axes[2].plot([0, 1], [0, 1], "--", color="0.6")
    for name, rows in reliability.items():
        axes[2].scatter([row["mean_confidence"] for row in rows],
                        [row["accuracy"] for row in rows],
                        s=[12 + row["count"] / 2 for row in rows], label=name)
    axes[2].set(xlim=(0, 1), ylim=(0, 1), xlabel="Mean probability", ylabel="Correct candidate fraction",
                title="Development reliability (fit roles)")
    axes[2].legend(frameon=False, fontsize=8)
    for ax in axes:
        ax.grid(alpha=.2)
    fig.savefig(output / "development-robustness-calibration.png", dpi=180)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    output = parser.parse_args().output
    output.mkdir(parents=True, exist_ok=True)
    result = output / "development-metrics.json"
    for name in (result.name, "development-pareto.png", "development-robustness-calibration.png",
                 "development-failure-cams.png"):
        if (output / name).exists():
            raise FileExistsError(output / name)
    torch.set_num_threads(4)
    freeze = json.loads(FREEZE.read_bytes())
    final = json.loads(FINAL.read_bytes())
    if sha256(FREEZE.read_bytes()).hexdigest() != final["freeze_sha256"]:
        raise ValueError("Frozen selection does not match the measured fresh result")
    selected = freeze["selected"]
    model = FindKinEmbedding(128, spatial_bins=freeze["architecture"]["spatial_bins"])
    model.load_state_dict(torch.load(BytesIO(check_digest(selected["model"], final["checkpoint_sha256"])),
                                     map_location="cpu", weights_only=True))
    cfg = FindKinConfig.load(BASE_CONFIG)
    check_digest(cfg.lfw_manifest, freeze["development_manifest_sha256"])
    validation = create_dataset(cfg, ("val_gallery", "val", "val_unknown"))
    gallery_x, gl = tensorize(validation["val_gallery"])
    known, ql_known = tensorize(validation["val"])
    unknown, ql_unknown = tensorize(validation["val_unknown"])
    ql = torch.cat((ql_known, ql_unknown)).numpy()
    query_x = torch.cat((known, unknown))
    gl = gl.numpy()
    operating = selected["operating"]
    if operating["gate"] != "cosine":
        raise ValueError("Expected the evaluated cosine operating point")
    cutoff = operating["cutoff"]
    g = embed(model, gallery_x)
    transformed = {"clean": query_x, "low_light": query_x * .55,
                   "blur": corruption(query_x, "blur", 5), "jpeg35": corruption(query_x, "jpeg", 1.5),
                   "center_mask": mask_at(query_x, 20, 20), "edge_mask": mask_at(query_x, 20, 0)}
    stress, matrices = {}, {}
    for name, x in transformed.items():
        stress[name], matrices[name] = measure(embed(model, x), ql, g, gl, cutoff)
        stress[name]["rank1_delta"] = stress[name]["rank1_accuracy"] - stress["clean"]["rank1_accuracy"]
        stress[name]["unknown_far_delta"] = stress[name]["unknown_far"] - stress["clean"]["unknown_far"]
    cases = failure_cases(model, transformed, matrices, ql, g, gl, cutoff, operating["probability_fit"], output)
    trade = efficiency(model, gallery_x, gl, query_x, ql, cutoff)
    ood = ood_examples(model, g, cutoff)
    features, correct, _ = candidate_rows(matrices["clean"], ql, gl)
    calibration = {
        "fitted cosine": apply_probability(operating["probability_fit"], features),
        "constant": np.full(len(correct), operating["constant_validation_prevalence"]),
    }
    reliability = {name: calibration_bins(values, correct) for name, values in calibration.items()}
    calib_metrics = {name: {"ece": expected_calibration_error(values, correct),
                            "brier": float(np.square(values - correct).mean()), "bins": reliability[name]}
                     for name, values in calibration.items()}
    plots(trade, stress, ood, reliability, output)
    write_json(result, {"scope": "LFW original validation roles and separate off-domain controls",
                        "checkpoint_sha256": final["checkpoint_sha256"], "threshold": cutoff,
                        "measurement": {"cpu": platform.processor(), "torch": str(torch.__version__),
                                        "python": platform.python_version(), "threads": 4, "batch": 1,
                                        "warmup": 20, "trials": 5, "images_per_trial": 100, "input": "64px RGB"},
                        "efficiency": trade, "stress": stress, "ood": ood, "failure_cases": cases,
                        "calibration_in_fit_roles_descriptive": calib_metrics})
    print(json.dumps({"efficiency": trade,
                      "stress": {name: [row["rank1_accuracy"], row["unknown_far"]] for name, row in stress.items()},
                      "ood": ood, "cases": len(cases)}, indent=2))


if __name__ == "__main__":
    main()
