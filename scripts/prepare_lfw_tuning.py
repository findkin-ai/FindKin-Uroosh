"""Reserve new evaluation identities before preparing the expanded training split."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import random

from scripts.prepare_lfw import ARCHIVE_SHA256, audit, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/raw/lfw/lfw_funneled"))
    parser.add_argument("--source", type=Path, default=Path("data/manifests/lfw-pilot.json"))
    parser.add_argument("--train", type=Path, default=Path("data/manifests/lfw-tuning-train.json"))
    parser.add_argument("--final", type=Path, default=Path("data/manifests/lfw-tuning-fresh.locked.json"))
    parser.add_argument("--summary", type=Path, default=Path("results/lfw/tuning-v2/split-provenance.json"))
    args = parser.parse_args()
    if any(p.exists() for p in (args.train, args.final, args.summary)):
        parser.error("Choose new output paths to preserve the existing reservations")
    content = args.source.read_bytes()
    source = json.loads(content)
    original = source["records"]
    original_ids = {Path(row["path"]).parent.name for row in original}
    protected = {Path(row["path"]).parent.name for row in original if row["split"] != "train"}
    old_train = defaultdict(list)
    for row in original:
        if row["split"] == "train":
            old_train[Path(row["path"]).parent.name].append(row)
    if old_train.keys() & protected:
        raise ValueError("Original training identities overlap protected roles")
    # Previous test and shift subjects are never opened during this preparation.
    # The old shifted subjects are the original clean test gallery subjects.
    available, audit_result = audit(args.root, excluded_identities=protected)
    if audit_result["near_duplicate_candidate_pairs"].get("different_identity"):
        raise ValueError("Review cross-identity near duplicates before reserving another split")
    rng = random.Random(3412602)
    unused = sorted(set(available) - original_ids)
    rng.shuffle(unused)

    final_known = [identity for identity in unused if len(available[identity]) >= 6][:50]
    final_unknown = [identity for identity in unused if len(available[identity]) == 1][:150]
    fresh = set(final_known) | set(final_unknown)
    expanded = [identity for identity in unused if identity not in fresh and len(available[identity]) >= 5][:140]
    if (len(final_known), len(final_unknown), len(expanded)) != (50, 150, 140):
        raise ValueError("The split does not meet the fixed identity quotas")
    labels = {identity: max(row["identity"] for row in original) + 1 + index
              for index, identity in enumerate(sorted(fresh | set(expanded)))}

    def row(path_hash, label, split):
        path, digest = path_hash
        return {"path": path, "image_sha256": digest, "identity": label, "split": split,
                "domain": "unknown" if split == "final_unknown" else "known"}

    final_records = []
    for identity in final_known:
        choices = rng.sample(available[identity], 4)
        final_records.extend(row(item, labels[identity], "final_gallery") for item in choices[:2])
        final_records.extend(row(item, labels[identity], "final_known") for item in choices[2:])
    final_records.extend(row(available[identity][0], labels[identity], "final_unknown")
                         for identity in final_unknown)

    training = []
    for identity, original_rows in sorted(old_train.items()):
        retained = {row["path"] for row in original_rows}
        extras = [item for item in available[identity] if item[0] not in retained]
        training.extend(original_rows)
        training.extend(row(item, original_rows[0]["identity"], "train")
                        for item in rng.sample(extras, min(16 - len(retained), len(extras))))
    for identity in expanded:
        choices = rng.sample(available[identity], min(10, len(available[identity])))
        training.extend(row(item, labels[identity], "train") for item in choices)
    training_dirs = {Path(item["path"]).parent.name for item in training}
    if training_dirs & (protected | fresh):
        raise ValueError("Training identity leakage detected")
    if len({item["image_sha256"] for item in training + final_records}) != len(training) + len(final_records):
        raise ValueError("Duplicate image across development and fresh evaluation")
    recorded_source = sha256(content).hexdigest()
    write_json(args.final, {"dataset": "LFW", "protocol": "fresh-heldout-identity", "locked": True,
                            "archive_sha256": ARCHIVE_SHA256,
                            "original_manifest_sha256": recorded_source, "seed": 3412602,
                            "records": final_records})
    summary = {"original_manifest_sha256": recorded_source,
               "fresh_manifest_sha256": sha256(args.final.read_bytes()).hexdigest(),
               "seed": 3412602, "excluded_original_validation_and_test_identity_count": len(protected),
               "train_images": len(training), "train_identities": len(training_dirs),
               "old_train_images": sum(map(len, old_train.values())),
               "fresh_identity_counts": {"enrolled": len(final_known), "unknown": len(final_unknown)},
               "fresh_sample_counts": dict(Counter(row["split"] for row in final_records)),
               "audit": audit_result}
    write_json(args.train, {"original_manifest_sha256": recorded_source,
                            "fresh_manifest_sha256": summary["fresh_manifest_sha256"], "records": training})
    write_json(args.summary, summary)
    print(json.dumps({k: v for k, v in summary.items() if k != "audit"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
