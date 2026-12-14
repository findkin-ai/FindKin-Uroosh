import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from findkin.config import FindKinConfig
from findkin.data import (
    COCOForestPersonsDataset,
    CelebADataset,
    SyntheticIdentityDataset,
    read_celeba_manifest,
    seed_everything,
    split_gallery_probes,
    stratified_identity_split,
)
from findkin.models import FindKinEmbedding
from findkin.retrieval import build_gallery, retrieval_rank_metrics


def create_dataset(config: FindKinConfig, splits: tuple[str, ...] = ()):
    kind = config.dataset_kind
    if kind in ("celeba", "lfw"):
        if not splits or "shifted_test_locked" in splits:
            raise ValueError("Select explicit unlocked face splits")
        path, root, digest = config.face_source
        manifest, _ = read_celeba_manifest(path, digest, dataset="LFW" if kind == "lfw" else "CelebA")
        return {
            split: CelebADataset(path, root, config.image_size, split, manifest=manifest)
            for split in splits
        }
    if kind == "forestpersons":
        dataset = COCOForestPersonsDataset(
            config.forestpersons_root, config.coco_annotation, config.image_size
        )
        if not len(dataset):
            raise ValueError("ForestPersons annotations contain no supported identity-labelled samples")
        return dataset
    return SyntheticIdentityDataset(
        config.num_synthetic_identities,
        config.images_per_identity,
        config.image_size,
        config.seed,
    )


def train(config: FindKinConfig) -> dict:
    started = perf_counter()
    if config.epochs < 1 or config.batch_size < 1 or config.learning_rate <= 0:
        raise ValueError("Epochs, batch size and learning rate must be positive")
    device = torch.device(config.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested, but this PyTorch environment cannot use CUDA")
    if config.image_size < 4 or config.embedding_dim < 1 or config.spatial_bins < 1:
        raise ValueError("Image size must be at least 4, with positive embedding size and spatial bins")
    output_dir = Path(config.output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {output_dir} already exists")
    seed_everything(config.seed)
    if config.dataset_kind in ("celeba", "lfw"):
        source, _, pinned = config.face_source
        kind = config.dataset_kind
        _, digest = read_celeba_manifest(source, pinned, dataset="LFW" if kind == "lfw" else "CelebA")
        setattr(config, f"{kind}_manifest_sha256", digest)
    loaded = create_dataset(config, ("train", "val_gallery", "val"))
    if isinstance(loaded, dict):
        train_set, val_set = loaded["train"], loaded["val"]
        test_size = None
    else:
        train_set, val_set, test_set = stratified_identity_split(
            loaded, config.train_split, config.val_split, config.seed
        )
        test_size = len(test_set)
    train_ids = sorted({int(train_set[i][1]) for i in range(len(train_set))})
    config.training_identity_ids = train_ids
    label_to_index = {label: index for index, label in enumerate(train_ids)}
    num_classes = len(label_to_index)
    val_gallery, val_probes = (
        (loaded["val_gallery"], val_set) if isinstance(loaded, dict) else split_gallery_probes(val_set)
    )
    model = FindKinEmbedding(config.embedding_dim, spatial_bins=config.spatial_bins).to(config.device)
    criterion = nn.CrossEntropyLoss(label_smoothing=config.label_smoothing)
    classifier = nn.Linear(config.embedding_dim, num_classes).to(config.device)
    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(classifier.parameters()), lr=config.learning_rate
    )
    shuffle_rng = torch.Generator().manual_seed(config.seed) if config.dataset_kind == "lfw" else None
    augment_rng = torch.Generator(device=device).manual_seed(config.seed) if config.horizontal_flip else None
    train_loader = DataLoader(train_set, batch_size=config.batch_size, shuffle=True, generator=shuffle_rng)
    history = []

    for epoch in range(config.epochs):
        model.train()
        classifier.train()
        total_loss = 0.0
        correct = 0
        count = 0
        for images, batch_labels, _ in train_loader:
            images = images.to(config.device)
            batch_labels = torch.as_tensor(
                [label_to_index[int(label)] for label in batch_labels],
                dtype=torch.long,
                device=config.device,
            )
            if config.horizontal_flip:
                flip = torch.rand(len(images), device=images.device, generator=augment_rng) < 0.5
                images = torch.where(flip[:, None, None, None], images.flip(-1), images)
            embeddings = model(images)
            logits = classifier(embeddings * config.logit_scale)
            loss = criterion(logits, batch_labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(images)
            correct += (logits.argmax(1) == batch_labels).sum().item()
            count += len(images)
        val_vectors, val_labels = build_gallery(model, val_gallery, config.device)
        query_vectors, query_labels = build_gallery(model, val_probes, config.device)
        val_metrics = retrieval_rank_metrics(query_vectors, query_labels, val_vectors, val_labels)
        history.append({
            "epoch": epoch + 1,
            "loss": total_loss / count,
            "accuracy": correct / count,
            "val_rank1": val_metrics["rank1_accuracy"],
            "val_map": val_metrics["mean_average_precision"],
        })

    # The saved gallery is for interactive use. It has no validation-fitted cutoff.
    gallery_set = val_gallery if isinstance(loaded, dict) else train_set
    gallery, gallery_labels = build_gallery(model, gallery_set, config.device)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".findkin-", dir=output_dir.parent) as staging:
        staged = Path(staging) / "run"
        staged.mkdir()
        model.save(staged / "findkin_embedding.pt")
        config.save(staged / "config.json")
        np.savez(staged / "gallery.npz", embeddings=gallery, labels=gallery_labels)
        (staged / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        (staged / "timing.json").write_text(json.dumps({"seconds": perf_counter() - started}), encoding="utf-8")
        staged.rename(output_dir)
    return {"history": history, "train": len(train_set), "val": len(val_set),
            "test": test_size, "num_classes": num_classes}
