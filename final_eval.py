"""Explicit evaluation of an authorized, locked face retrieval partition."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from findkin.robustness import corruption
from sklearn.metrics import f1_score, recall_score

from findkin.config import FindKinConfig
from findkin.data import CelebADataset, read_celeba_manifest
from findkin.evaluate import summarize_retrieval
from findkin.models import FindKinEmbedding
from findkin.retrieval import build_gallery


class ShiftedQueries(Dataset):
    def __init__(self, probes, transform):
        self.probes = probes
        self.brightness = float(transform["brightness_factor"])
        self.kernel = int(transform["blur_kernel"])
        if not 0 < self.brightness <= 1 or self.kernel < 1 or self.kernel % 2 != 1:
            raise ValueError("Invalid frozen shift transform")

    def __len__(self):
        return len(self.probes)

    def __getitem__(self, index):
        image, label, metadata = self.probes[index]
        shifted = corruption((image * self.brightness).unsqueeze(0), "blur", self.kernel)[0]
        return shifted, label, metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--operating-point", required=True, type=Path,
                        help="Frozen validation operating-point.json from the real pilot")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--unlock-final-shift", action="store_true",
                        help="Use only after separate authorization to open the LFW shift")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("the output already exists. Preserve the original locked result.")
    config = FindKinConfig.load(args.model.parent / "config.json")
    kind = config.dataset_kind
    if kind not in ("celeba", "lfw") or not config.training_identity_ids or not config.face_source[2]:
        parser.error("the checkpoint needs a frozen face manifest and recorded training identities")
    if kind == "lfw" and Path("results/lfw/compliance/locked-shift-opened.json").exists():
        parser.error("The original LFW shift has already been opened by the locked comparison")
    if kind == "lfw" and not args.unlock_final_shift:
        parser.error("the LFW final shift requires separate approval and --unlock-final-shift")
    torch.set_num_threads(4)
    manifest_path, face_root, pinned = config.face_source
    dataset_name = "LFW" if kind == "lfw" else "CelebA"
    manifest = Path(manifest_path)
    metadata, digest = read_celeba_manifest(manifest, pinned, dataset=dataset_name)
    checkpoint_digest = sha256(args.model.read_bytes()).hexdigest()
    operating_content = args.operating_point.read_bytes()
    operating = json.loads(operating_content)
    if (operating.get("partition") != "validation" or operating.get("manifest_sha256") != digest
            or operating.get("checkpoint_sha256") != checkpoint_digest):
        parser.error("the validation operating point does not belong to this checkpoint and manifest")
    threshold = float(operating["models"]["trained_cnn"]["threshold"])
    if not np.isfinite(threshold):
        parser.error("the frozen threshold must be finite")
    locked_name = metadata["shift_manifest"]
    if Path(locked_name).name != locked_name:
        parser.error("invalid locked companion name")
    locked = manifest.with_name(locked_name)
    locked_content = locked.read_bytes()
    shift_digest = sha256(locked_content).hexdigest()
    if shift_digest != metadata["shift_manifest_sha256"]:
        parser.error("the locked shifted manifest has changed")
    locked_payload = json.loads(locked_content)
    if any(item.get("split") != "shifted_test_locked" or len(item.get("image_sha256", "")) != 64
           for item in locked_payload["records"]):
        parser.error("the locked companion contains unexpected records")
    unlocked_names = {Path(item["path"]).name.casefold() for item in metadata["records"]}
    locked_names = [Path(item["path"]).name.casefold() for item in locked_payload["records"]]
    if len(locked_names) != len(set(locked_names)) or unlocked_names.intersection(locked_names):
        parser.error("locked shift contains repeated or previously used source images")
    recorded_train = set(config.training_identity_ids)
    manifest_train = {int(item["identity"]) for item in metadata["records"] if item["split"] == "train"}
    if recorded_train != manifest_train:
        parser.error("checkpoint training identities differ from the frozen manifest")
    if recorded_train.intersection(int(item["identity"]) for item in locked_payload["records"]):
        parser.error("locked shift contains a training identity")
    gallery = CelebADataset(manifest, face_root, config.image_size, "gallery", manifest=metadata)
    probes = CelebADataset(locked, face_root, config.image_size, "shifted_test_locked",
                           manifest=locked_payload)

    model = FindKinEmbedding.load(args.model, config.embedding_dim)
    g, gl = build_gallery(model, gallery)
    paired_rank1 = None
    if kind == "lfw":
        clean_vectors, clean_labels = build_gallery(model, probes)
        paired_metrics, _ = summarize_retrieval(clean_vectors, clean_labels, g, gl, threshold)
        paired_rank1 = paired_metrics["rank1_accuracy"]
        probes = ShiftedQueries(probes, locked_payload["transform"])
    q, ql = build_gallery(model, probes)
    if set(ql.tolist()) != set(gl.tolist()):
        parser.error("locked shifted queries must cover the same held-out identities as the gallery")
    metrics, scores = summarize_retrieval(q, ql, g, gl, threshold)
    best = scores.argmax(axis=1)
    accepted = scores[np.arange(len(scores)), best].astype(np.float64) >= threshold
    if np.any(ql < 0) or np.any(gl < 0):
        parser.error("expected nonnegative identity labels")
    predictions = np.where(accepted, gl[best], -1)
    known = np.unique(ql)
    report = {
        "dataset": f"{dataset_name} held-out known-identity shifted partition",
        "same_probe_clean_rank1": paired_rank1,
        "rank1_degradation": paired_rank1 - metrics["rank1_accuracy"] if paired_rank1 is not None else None,
        "manifest": str(manifest),
        "manifest_sha256": digest,
        "shift_manifest_sha256": shift_digest,
        "checkpoint": str(args.model),
        "checkpoint_sha256": checkpoint_digest,
        "operating_point_sha256": sha256(operating_content).hexdigest(),
        "macro_recall_including_rejections": float(
            recall_score(ql, predictions, labels=known, average="macro", zero_division=0)
        ),
        "macro_f1_including_rejections": float(
            f1_score(ql, predictions, labels=known, average="macro", zero_division=0)
        ),
        **metrics,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(report, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(serialized + "\n")
    print(serialized)


if __name__ == "__main__":
    main()
