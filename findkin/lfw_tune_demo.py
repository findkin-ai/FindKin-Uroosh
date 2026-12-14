"""Package the evaluated checkpoint with its development gallery for the local demo."""
import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile

import numpy as np
import torch

from findkin.config import FindKinConfig
from findkin.lfw_tune import BASE_CONFIG, EXPANSION, embed, tensorize, write_json
from findkin.models import FindKinEmbedding
from findkin.train import create_dataset


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", required=True, type=Path)
    parser.add_argument("--final", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    raw = args.freeze.read_bytes()
    frozen = json.loads(raw)
    final = json.loads(args.final.read_bytes())
    if sha256(raw).hexdigest() != final["freeze_sha256"]:
        raise ValueError("Final result does not belong to this freeze")
    selected = frozen["selected"]
    digest = selected["checkpoint_sha256"]
    checkpoint = Path(selected["model"])
    if digest != final["checkpoint_sha256"] or sha256(checkpoint.read_bytes()).hexdigest() != digest:
        raise ValueError("The evaluated weights have changed")
    operating = selected["operating"]
    if operating["gate"] != "cosine":
        raise ValueError("The current demo bundle requires a cosine gate")
    baseline = FindKinConfig.load(BASE_CONFIG)
    source = json.loads(EXPANSION.read_bytes()) if selected["profile"]["expanded"] else json.loads(
        Path(baseline.lfw_manifest).read_bytes()
    )
    identities = sorted({row["identity"] for row in source["records"] if row["split"] == "train"})
    cfg = replace(baseline, lfw_manifest_sha256=frozen["development_manifest_sha256"],
                  epochs=selected["best_epoch"], seed=selected["seed"], output_dir=str(args.output),
                  training_identity_ids=identities, spatial_bins=frozen["architecture"]["spatial_bins"],
                  reject_threshold=operating["cutoff"])
    reference = create_dataset(cfg, ("val_gallery",))["val_gallery"]
    x, y = tensorize(reference)
    model = FindKinEmbedding(cfg.embedding_dim, spatial_bins=cfg.spatial_bins)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    g = embed(model, x)
    args.output.mkdir(parents=True, exist_ok=False)
    copyfile(checkpoint, args.output / "findkin_embedding.pt")
    cfg.save(args.output / "config.json")
    gallery = args.output / "gallery.npz"
    np.savez(gallery, embeddings=g, labels=y.numpy())
    write_json(args.output / "operating-point.json", {
        "partition": "validation", "gallery_role": "original validation gallery only",
        "checkpoint_sha256": digest, "manifest_sha256": cfg.lfw_manifest_sha256,
        "gallery_sha256": sha256(gallery.read_bytes()).hexdigest(),
        "freeze_sha256": final["freeze_sha256"],
        "models": {"trained_cnn": {"threshold": operating["cutoff"]}},
    })
    print(f"Demo bundle: {args.output} ({len(y)} validation gallery images)")


if __name__ == "__main__":
    main()
