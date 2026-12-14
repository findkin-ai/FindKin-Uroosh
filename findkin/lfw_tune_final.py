"""One approved evaluation of the frozen candidate on freshly reserved LFW identities."""
import argparse
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score, average_precision_score

from findkin.calibration import expected_calibration_error
from findkin.config import FindKinConfig
from findkin.data import CelebADataset
from findkin.lfw_tune import BASE_CONFIG, EXPANSION, embed, tensorize, write_json
from findkin.lfw_tune_select import acceptance, apply_probability, candidate_rows, gate_scores
from findkin.models import FindKinEmbedding
from findkin.retrieval import retrieval_rank_metrics


def check_digest(path, expected):
    content = Path(path).read_bytes()
    if sha256(content).hexdigest() != expected:
        raise ValueError(f"Pinned artifact changed: {path}")
    return content


def evaluate(freeze, receipt, output):
    frozen = json.loads(freeze.read_bytes())
    selected = frozen["selected"]
    for path, digest in frozen["implementation_sha256"].items():
        check_digest(path, digest)
    checkpoint = Path(selected["model"])
    check_digest(checkpoint, selected["checkpoint_sha256"])
    baseline = FindKinConfig.load(BASE_CONFIG)
    development = json.loads(check_digest(baseline.lfw_manifest, frozen["development_manifest_sha256"]))
    if selected["profile"]["expanded"]:
        expansion = json.loads(check_digest(EXPANSION, selected["training_source_sha256"]))
        if expansion["fresh_manifest_sha256"] != frozen["fresh_manifest_sha256"]:
            raise ValueError("Selected training split and final reservation disagree")
    else:
        if selected["training_source_sha256"] != frozen["development_manifest_sha256"]:
            raise ValueError("Selected original training source disagrees")
        expansion = {"records": []}
    fresh_path = Path(frozen["fresh_manifest"])
    if not fresh_path.name.endswith(".locked.json"):
        raise ValueError("Expected a freshly reserved locked manifest")
    if output.exists() or receipt.exists():
        raise FileExistsError("This freeze already has a final-evaluation result or receipt")
    write_json(receipt, {"started_utc": datetime.now(timezone.utc).isoformat(),
                         "freeze_sha256": sha256(freeze.read_bytes()).hexdigest()})
    fresh = json.loads(check_digest(fresh_path, frozen["fresh_manifest_sha256"]))
    if (not fresh["locked"] or fresh["protocol"] != "fresh-heldout-identity"
            or fresh["original_manifest_sha256"] != frozen["development_manifest_sha256"]):
        raise ValueError("Final manifest provenance mismatch")
    used = {Path(row["path"]).parent for row in development["records"] + expansion["records"]}
    hashes = {row["image_sha256"] for row in development["records"] + expansion["records"]}
    seen = set()
    split_ids = {name: set() for name in ("final_gallery", "final_known", "final_unknown")}
    for row in fresh["records"]:
        digest = row["image_sha256"]
        if digest in hashes or digest in seen or Path(row["path"]).parent in used:
            raise ValueError("Fresh evaluation overlaps an earlier development identity or image")
        seen.add(digest)
        split_ids[row["split"]].add(row["identity"])
    if (not all(split_ids.values()) or split_ids["final_gallery"] != split_ids["final_known"]
            or not split_ids["final_gallery"].isdisjoint(split_ids["final_unknown"])):
        raise ValueError("Fresh evaluation identity roles disagree")

    params = frozen["architecture"]
    model = FindKinEmbedding(params["embedding_dim"], spatial_bins=params["spatial_bins"])
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    inputs = {}
    for name in split_ids:
        part = CelebADataset(fresh_path, baseline.lfw_root, frozen["preprocessing"]["image_size"],
                            name, manifest=fresh)
        x, labels = tensorize(part)
        inputs[name] = embed(model, x), labels.numpy()
    g, gl = inputs["final_gallery"]
    q, ql = inputs["final_known"]
    u, ul = inputs["final_unknown"]
    matrix = np.vstack((q, u)) @ g.T
    features, correct, known = candidate_rows(matrix, np.r_[ql, ul], gl)
    operating = selected["operating"]
    gate = gate_scores(operating["gate"], features, operating["fusion"])
    probability = apply_probability(operating["probability_fit"], features)
    constant = np.full(len(correct), operating["constant_validation_prevalence"])
    result = {
        "freeze_sha256": sha256(freeze.read_bytes()).hexdigest(),
        "fresh_manifest_sha256": frozen["fresh_manifest_sha256"],
        "checkpoint_sha256": selected["checkpoint_sha256"],
        "checkpoint": str(checkpoint), "enrolled_gallery_images": len(g),
        "retrieval": retrieval_rank_metrics(q, ql, g, gl),
        "acceptance": acceptance(gate >= operating["cutoff"], known, correct),
        "candidate_discrimination": {"auroc": float(roc_auc_score(correct, gate)),
                                     "ap": float(average_precision_score(correct, gate))} if
                                    np.unique(correct).size == 2 else None,
        "calibration": {"method": operating["probability_method"],
                        "brier": float(brier_score_loss(correct, probability)),
                        "log_loss": float(log_loss(correct, probability, labels=[0, 1])),
                        "ece": expected_calibration_error(probability, correct),
                        "constant_validation_prevalence_brier": float(brier_score_loss(correct, constant))},
        "historical_shift": "closed",
    }
    write_json(output, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", required=True, type=Path)
    parser.add_argument("--approve-fresh-final", action="store_true",
                        help="Use only after separate approval to open the fresh partition")
    args = parser.parse_args()
    if not args.approve_fresh_final:
        parser.error("Separate approval is required before opening the fresh final partition")
    torch.set_num_threads(4)
    print(json.dumps(evaluate(args.freeze, args.freeze.with_name("fresh-final-opened.json"),
                              args.freeze.with_name("fresh-final.json")), indent=2))


if __name__ == "__main__":
    main()
