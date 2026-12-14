"""Train controlled LFW candidates using training records and original validation only."""
import argparse
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from findkin.config import FindKinConfig
from findkin.data import CelebADataset, seed_everything
from findkin.models import FindKinEmbedding
from findkin.retrieval import retrieval_rank_metrics
from findkin.train import create_dataset


BASE_CONFIG = Path("configs/lfw-baseline.json")
EXPANSION = Path("data/manifests/lfw-tuning-train.json")
PROFILES = {
    "long_ce": {"expanded": False, "bins": 1, "epochs": 30, "mode": "ce", "balanced": False, "augment": False},
    "expanded_ce": {"expanded": True, "bins": 1, "epochs": 24, "mode": "ce", "balanced": False, "augment": False},
    "spatial_ce": {"expanded": True, "bins": 2, "epochs": 24, "mode": "ce", "balanced": True, "augment": True},
    "spatial_supcon": {"expanded": True, "bins": 2, "epochs": 24, "mode": "supcon", "balanced": True, "augment": True},
    "spatial_triplet": {"expanded": True, "bins": 2, "epochs": 24, "mode": "triplet", "balanced": True, "augment": True},
    "spatial_cosface": {"expanded": True, "bins": 2, "epochs": 24, "mode": "cosface", "balanced": True, "augment": True},
}


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")


def tensorize(dataset):
    rows = [dataset[i] for i in range(len(dataset))]
    return torch.stack([row[0] for row in rows]), torch.tensor([row[1] for row in rows])


def supervised_contrastive(z, labels, temperature=0.1):
    """Average negative log-softmax over all same-label non-self comparisons."""
    diagonal = torch.eye(len(z), device=z.device, dtype=torch.bool)
    positive = (labels[:, None] == labels[None, :]) & ~diagonal
    positive_count = positive.sum(dim=1)
    if not bool((positive_count > 0).all()):
        raise ValueError("Each supervised contrastive anchor requires a positive")
    logits = (z @ z.T / temperature).masked_fill(diagonal, -torch.inf)
    logprob = logits - torch.logsumexp(logits, dim=1, keepdim=True)
    return -(logprob.masked_fill(~positive, 0).sum(1) / positive_count).mean()


def batch_hard_triplet(z, labels, margin=0.2):
    """Use the furthest same-identity and nearest different-identity example."""
    same = labels[:, None] == labels[None, :]
    diagonal = torch.eye(len(z), device=z.device, dtype=torch.bool)
    positive = same & ~diagonal
    negative = ~same
    if not bool((positive.any(1) & negative.any(1)).all()):
        raise ValueError("Every triplet anchor requires both a positive and a negative")
    distance = (2 - 2 * (z @ z.T)).clamp_min(0)
    hardest_positive = distance.masked_fill(~positive, -torch.inf).max(1).values
    hardest_negative = distance.masked_fill(~negative, torch.inf).min(1).values
    return (hardest_positive - hardest_negative + margin).clamp_min(0).mean()


def balanced_batches(labels, rng, identities_per_batch=16, views=3):
    groups = [torch.where(labels == label)[0] for label in labels.unique()]
    count = math.ceil(len(labels) / (identities_per_batch * views))
    if len(groups) < identities_per_batch or min(map(len, groups)) < views:
        raise ValueError("Balanced batches require sufficient identities and views")
    for _ in range(count):
        identities = torch.randperm(len(groups), generator=rng)[:identities_per_batch]
        yield torch.cat([groups[i][torch.randperm(len(groups[i]), generator=rng)[:views]]
                         for i in identities.tolist()])


def augment(inputs, rng):
    n = len(inputs)
    flip = torch.rand((n, 1, 1, 1), generator=rng) < 0.5
    brightness = 0.7 + 0.6 * torch.rand((n, 1, 1, 1), generator=rng)
    contrast = 0.8 + 0.4 * torch.rand((n, 1, 1, 1), generator=rng)
    colored = torch.where(flip, inputs.flip(-1), inputs)
    return ((colored - 0.5) * contrast + 0.5).mul(brightness).clamp(0, 1)


@torch.inference_mode()
def embed(model, images):
    model.eval()
    return torch.cat([model(chunk) for chunk in images.split(80)]).numpy()


def datasets(profile):
    baseline = FindKinConfig.load(BASE_CONFIG)
    data = create_dataset(baseline, ("train", "val_gallery", "val"))
    provenance = sha256(Path(baseline.lfw_manifest).read_bytes()).hexdigest()
    if profile["expanded"]:
        content = EXPANSION.read_bytes()
        expansion = json.loads(content)
        if expansion["original_manifest_sha256"] != provenance:
            raise ValueError("Expansion belongs to a different source split")
        old = json.loads(Path(baseline.lfw_manifest).read_bytes())["records"]
        excluded = {Path(row["path"]).parent.name for row in old if row["split"] != "train"}
        if any(Path(row["path"]).parent.name in excluded for row in expansion["records"]):
            raise ValueError("Expansion contains an original held-out identity")
        data["train"] = CelebADataset(EXPANSION, baseline.lfw_root, baseline.image_size,
                                     "train", manifest=expansion)
        provenance = sha256(content).hexdigest()
    return data, provenance


def run(variant, seed, output):
    profile = PROFILES[variant]
    output.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    seed_everything(seed)
    data, source_digest = datasets(profile)
    print(f"{variant}: decoding {len(data['train'])} verification-bound training images", flush=True)
    train_x, raw_labels = tensorize(data["train"])
    gallery_x, gallery_labels = tensorize(data["val_gallery"])
    query_x, query_labels = tensorize(data["val"])
    identities, labels = raw_labels.unique(sorted=True, return_inverse=True)
    if set(identities.tolist()).intersection(gallery_labels.tolist()):
        raise ValueError("Training identities overlap validation")
    model = FindKinEmbedding(128, spatial_bins=profile["bins"])
    head = nn.Linear(128, len(identities))
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()),
                                  lr=1e-3, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, profile["epochs"], eta_min=1e-4)
    shuffle_rng = torch.Generator().manual_seed(seed)
    augment_rng = torch.Generator().manual_seed(seed + 1000)
    history = []
    best = (-1.0, -1.0)
    best_epoch = 0
    best_state = None
    milestones = {}
    for epoch in range(1, profile["epochs"] + 1):
        model.train()
        head.train()
        if profile["balanced"]:
            batches = balanced_batches(labels, shuffle_rng)
        else:
            batches = torch.randperm(len(labels), generator=shuffle_rng).split(32)
        total_loss = correct = seen = 0
        for ids in batches:
            x, y = train_x[ids], labels[ids]
            if profile["augment"]:
                x = augment(x, augment_rng)
            z = model(x)
            if profile["mode"] == "cosface":
                adjusted = F.linear(z, F.normalize(head.weight, dim=1))
                adjusted = adjusted - 0.20 * F.one_hot(y, num_classes=len(identities))
                logits = adjusted * 24
            else:
                logits = head(z * 16)
            loss = F.cross_entropy(logits, y)
            if profile["mode"] == "supcon":
                loss = loss + 0.5 * supervised_contrastive(z, y)
            if profile["mode"] == "triplet":
                loss = loss + 0.5 * batch_hard_triplet(z, y)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            total_loss += loss.detach().item() * len(ids)
            correct += int((logits.detach().argmax(dim=1) == y).sum())
            seen += len(ids)
        q = embed(model, query_x)
        g = embed(model, gallery_x)
        ranks = retrieval_rank_metrics(q, query_labels.numpy(), g, gallery_labels.numpy())
        scores = q @ g.T
        relevant = query_labels.numpy()[:, None] == gallery_labels.numpy()[None, :]
        retrieval_ce = np.logaddexp.reduce(scores * 16, axis=1) - np.logaddexp.reduce(
            np.where(relevant, scores * 16, -np.inf), axis=1
        )
        row = {"epoch": epoch, "train_loss": total_loss / seen,
               "train_accuracy_with_margin_when_used": correct / seen,
               "val_rank1": ranks["rank1_accuracy"], "val_map": ranks["mean_average_precision"],
               "val_retrieval_nll_scale16": float(retrieval_ce.mean()),
               "lr": optimizer.param_groups[0]["lr"]}
        history.append(row)
        key = (row["val_map"], row["val_rank1"])
        if key > best:
            best, best_epoch = key, epoch
            best_state = deepcopy(model.state_dict())
        if epoch in (3, 10, 20, 30):
            milestones[str(epoch)] = row
        if epoch in (1, 3, 10, 20, 30) or epoch % 5 == 0:
            print(f"{variant} seed {seed} epoch {epoch} loss {row['train_loss']:.3f} "
                  f"train accuracy {row['train_accuracy_with_margin_when_used']:.3f} "
                  f"val mAP {row['val_map']:.3f}, Rank-1 {row['val_rank1']:.3f}", flush=True)
        schedule.step()
        if epoch >= 10 and epoch - best_epoch >= 8:
            break
    model.load_state_dict(best_state)
    model.save(output / "model.pt")
    report = {"variant": variant, "seed": seed, "profile": profile,
              "scope": "training and original validation only", "training_source_sha256": source_digest,
              "image_size": 64, "dimension": 128, "training_identities": len(identities),
              "training_images": len(train_x), "best_epoch": best_epoch, "best_val_map": best[0],
              "best_val_rank1": best[1], "milestones": milestones, "history": history,
              "seconds": perf_counter() - start}
    write_json(output / "training.json", report)
    print(f"{variant} seed {seed}: best epoch {best_epoch}, mAP {best[0]:.4f}, "
          f"Rank-1 {best[1]:.4f}, {report['seconds']:.1f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=PROFILES)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    run(args.variant, args.seed, args.output)


if __name__ == "__main__":
    main()
