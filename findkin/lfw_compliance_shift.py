"""Predeclare and run the original LFW locked shift once for frozen comparisons."""
import argparse
from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import f1_score, recall_score

from findkin.config import FindKinConfig
from findkin.data import CelebADataset, seed_everything
from findkin.evaluate import summarize_retrieval
from findkin.lfw_tune import embed, tensorize, write_json
from findkin.lfw_tune_final import check_digest
from findkin.models import FindKinEmbedding
from findkin.robustness import corruption


DIRECTORY = Path("results/lfw/compliance")
PLAN = DIRECTORY / "locked-shift-protocol.json"
RECEIPT = DIRECTORY / "locked-shift-opened.json"
RESULT = DIRECTORY / "locked-shift.json"
BASELINE = Path("outputs/lfw-study/baseline/seed-42/findkin_embedding.pt")
BASE_OPERATION = Path("results/lfw/study/operating-point.json")
TUNE_FREEZE = Path("results/lfw/tuning-v2/freeze.json")
TUNE_RESULT = Path("results/lfw/tuning-v2/fresh-final.json")
TUNE_TRAIN = Path("data/manifests/lfw-tuning-train.json")
ORIGINAL_RESULT = Path("results/lfw/study/final-shift.json")
CODE = ("findkin/lfw_compliance_shift.py", "findkin/models.py", "findkin/data.py",
        "findkin/lfw_tune.py", "findkin/robustness.py", "findkin/evaluate.py", "findkin/retrieval.py")


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def fingerprints(records):
    return {record["image_sha256"] for record in records}


def identities(records):
    return {Path(record["path"]).parent.name for record in records}


def preflight():
    cfg = FindKinConfig.load(BASELINE.parent / "config.json")
    original = Path(cfg.lfw_manifest)
    payload = json.loads(check_digest(original, cfg.lfw_manifest_sha256))
    locked_name = payload["shift_manifest"]
    if Path(locked_name).name != locked_name:
        raise ValueError("Invalid companion manifest name")
    locked = original.with_name(locked_name)
    shift = json.loads(check_digest(locked, payload["shift_manifest_sha256"]))
    baseline_gate = json.loads(BASE_OPERATION.read_bytes())
    tuned = json.loads(TUNE_FREEZE.read_bytes())
    fresh_result = json.loads(TUNE_RESULT.read_bytes())
    winner = tuned["selected"]
    selected_model = Path(winner["model"])
    for path, expected in tuned["implementation_sha256"].items():
        check_digest(path, expected)
    if (baseline_gate["partition"] != "validation"
            or baseline_gate["manifest_sha256"] != cfg.lfw_manifest_sha256
            or baseline_gate["checkpoint_sha256"] != digest(BASELINE)
            or tuned["development_manifest_sha256"] != cfg.lfw_manifest_sha256
            or fresh_result["freeze_sha256"] != digest(TUNE_FREEZE)
            or fresh_result["checkpoint_sha256"] != winner["checkpoint_sha256"]
            or winner["checkpoint_sha256"] != digest(selected_model)
            or winner["operating"]["gate"] != "cosine"):
        raise ValueError("Model, validation cutoff, or dataset provenance mismatch")

    train = json.loads(check_digest(TUNE_TRAIN, winner["training_source_sha256"]))
    fresh_path = Path(tuned["fresh_manifest"])
    fresh = json.loads(check_digest(fresh_path, tuned["fresh_manifest_sha256"]))
    if (fresh_result["fresh_manifest_sha256"] != tuned["fresh_manifest_sha256"]
            or train["original_manifest_sha256"] != cfg.lfw_manifest_sha256
            or train["fresh_manifest_sha256"] != tuned["fresh_manifest_sha256"]):
        raise ValueError("Follow-up training or fresh test manifest binding failed")

    gallery = [row for row in payload["records"] if row["split"] == "gallery"]
    original_train = [row for row in payload["records"] if row["split"] == "train"]
    development = [row for row in payload["records"]
                   if row["split"] in {"train", "val", "val_gallery", "val_unknown"}]
    locked_rows = shift["records"]
    if (len(gallery) != 80 or len(locked_rows) != 80
            or any(row["split"] != "shifted_test_locked" for row in locked_rows)
            or Counter(row["identity"] for row in gallery) != Counter(row["identity"] for row in locked_rows)
            or set(cfg.training_identity_ids) != {row["identity"] for row in original_train}
            or len(identities(locked_rows)) != 40
            or identities(locked_rows) != identities(gallery)
            or len(fingerprints(locked_rows)) != len(locked_rows)
            or fingerprints(locked_rows) & fingerprints(payload["records"] + train["records"] + fresh["records"])
            or identities(locked_rows) & identities(development + train["records"] + fresh["records"])):
        raise ValueError("Locked identities, samples or split roles are incompatible")
    if cfg.image_size != 64 or tuned["preprocessing"] != {
        "image_size": 64, "channels": "RGB", "resize": "bicubic", "pixel_divisor": 255
    } or shift["transform"] != {"brightness_factor": 0.55, "blur_kernel": 5}:
        raise ValueError("Unexpected preprocessing or shifted test domain")

    root = Path(cfg.lfw_root).resolve()
    for row in gallery + locked_rows:
        image = (root / row["path"]).resolve()
        if not image.is_relative_to(root):
            raise ValueError("Image leaves the authorized source")
        check_digest(image, row["image_sha256"])
    models = {
        "baseline_ce": {"checkpoint": BASELINE.as_posix(), "sha256": digest(BASELINE), "bins": 1,
                        "threshold": baseline_gate["models"]["trained_cnn"]["threshold"]},
        "tuned_triplet": {"checkpoint": selected_model.as_posix(), "sha256": digest(selected_model),
                          "bins": tuned["architecture"]["spatial_bins"],
                          "threshold": winner["operating"]["cutoff"]},
        "untrained": {"seed": baseline_gate["seed"], "bins": 1,
                      "threshold": baseline_gate["models"]["untrained_cnn"]["threshold"]},
        "corner_rgb": {"threshold": baseline_gate["models"]["corner_rgb"]["threshold"]},
    }
    plan = {"dataset": "original LFW locked shift", "dataset_root": cfg.lfw_root,
            "development_sha256": cfg.lfw_manifest_sha256, "locked_sha256": digest(locked),
            "baseline_operating_sha256": digest(BASE_OPERATION), "tuned_freeze_sha256": digest(TUNE_FREEZE),
            "fresh_result_sha256": digest(TUNE_RESULT), "expanded_training_sha256": digest(TUNE_TRAIN),
            "gallery_images": len(gallery), "probe_images": len(locked_rows), "identities": 40,
            "threads": 4, "image_size": 64, "range": [0, 1], "model_settings": models,
            "transform": shift["transform"], "unshifted_comparator": "same locked probe images",
            "unknown_queries": 0, "original_clean_probes_scored": 0, "fresh_final_probes_scored": 0,
            "code_sha256": {path: digest(path) for path in CODE}}
    return plan, original, payload, locked, shift


def corner_tensor(images):
    width = images.shape[-1] // 8
    corners = (images[:, :, :width, :width], images[:, :, :width, -width:],
               images[:, :, -width:, :width], images[:, :, -width:, -width:])
    return torch.nn.functional.normalize(torch.cat([part.mean((2, 3)) for part in corners], 1), dim=1).numpy()


def measures(probes, truth, gallery, labels, threshold):
    metrics, matrix = summarize_retrieval(probes, truth, gallery, labels, threshold)
    best = matrix.argmax(axis=1)
    guessed = labels[best]
    accepted = matrix[np.arange(len(truth)), best] >= threshold
    predicted = np.where(accepted, guessed, -1)
    classes = np.unique(truth)
    return {**metrics,
            "correct_accepts": int(np.sum(accepted & (guessed == truth))),
            "wrong_accepts": int(np.sum(accepted & (guessed != truth))),
            "rejected": int(np.sum(~accepted)),
            "macro_recall_with_rejections": float(recall_score(truth, predicted, labels=classes,
                                                                average="macro", zero_division=0)),
            "macro_f1_with_rejections": float(f1_score(truth, predicted, labels=classes,
                                                       average="macro", zero_division=0))}


def execute(plan, original, payload, locked, shift):
    write_json(RECEIPT, {"protocol_sha256": digest(PLAN), "opened_utc": datetime.now(timezone.utc).isoformat()})
    torch.set_num_threads(plan["threads"])
    gallery, gl = tensorize(CelebADataset(original, plan["dataset_root"], plan["image_size"], "gallery", manifest=payload))
    query, ql = tensorize(CelebADataset(locked, plan["dataset_root"], plan["image_size"],
                                       "shifted_test_locked", manifest=shift))
    shifted = corruption(query * plan["transform"]["brightness_factor"], "blur", plan["transform"]["blur_kernel"])
    results = {}
    for name, setting in plan["model_settings"].items():
        if name == "corner_rgb":
            fn = corner_tensor
        else:
            if name == "untrained":
                seed_everything(setting["seed"])
            model = FindKinEmbedding(128, spatial_bins=setting["bins"])
            if "checkpoint" in setting:
                model.load_state_dict(torch.load(setting["checkpoint"], weights_only=True, map_location="cpu"))
            def fn(images):
                return embed(model, images)
        reference = fn(gallery)
        clean = measures(fn(query), ql.numpy(), reference, gl.numpy(), setting["threshold"])
        dark = measures(fn(shifted), ql.numpy(), reference, gl.numpy(), setting["threshold"])
        results[name] = {"unshifted_locked_probes": clean, "shifted_locked_probes": dark,
                         "shift_minus_unshifted_rank1": dark["rank1_accuracy"] - clean["rank1_accuracy"],
                         "shift_minus_unshifted_macro_f1": dark["macro_f1_with_rejections"] - clean["macro_f1_with_rejections"]}
    write_json(RESULT, {"protocol_sha256": digest(PLAN), "models": results,
                        "scope": "paired locked probe images; known identities only",
                        "original_clean_probes_scored": 0, "fresh_final_probes_scored": 0})
    print(json.dumps({name: {"paired_clean_rank1": value["unshifted_locked_probes"]["rank1_accuracy"],
                             "shift_rank1": value["shifted_locked_probes"]["rank1_accuracy"],
                             "shift_macro_f1": value["shifted_locked_probes"]["macro_f1_with_rejections"]}
                      for name, value in results.items()}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute-predeclared", action="store_true")
    args = parser.parse_args()
    if RECEIPT.exists() or RESULT.exists() or ORIGINAL_RESULT.exists():
        parser.error("The original shifted evaluation has an existing receipt or result")
    prepared = preflight()
    if not args.execute_predeclared:
        DIRECTORY.mkdir(parents=True, exist_ok=True)
        write_json(PLAN, prepared[0])
        print(f"Verified identities, source bytes, checkpoints and cutoff provenance. Plan SHA-256: {digest(PLAN)}")
        return
    if not PLAN.is_file() or json.loads(PLAN.read_bytes()) != prepared[0]:
        parser.error("Predeclared protocol is missing or changed")
    execute(*prepared)


if __name__ == "__main__":
    main()
