import argparse
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch
from torch import nn
from torch.utils.data import DataLoader

from findkin.data import (SyntheticIdentityDataset, seed_everything, split_gallery_probes,
                          stratified_identity_split)
from findkin.retrieval import build_gallery, retrieval_rank_metrics
from findkin.models import FindKinEmbedding, ResNet18Embedding


def train_one(model, train_set, epochs: int, seed: int):
    seed_everything(seed)
    labels = sorted({int(train_set[i][1]) for i in range(len(train_set))})
    label_map = {label: i for i, label in enumerate(labels)}
    classifier = nn.Linear(128, len(labels))
    optimizer = torch.optim.Adam(list(model.parameters()) + list(classifier.parameters()), lr=1e-3)
    loader = DataLoader(train_set, batch_size=32, shuffle=True)
    for _ in range(epochs):
        model.train()
        classifier.train()
        for images, batch_labels, _ in loader:
            embeddings = model(images)
            logits = classifier(embeddings)
            mapped = torch.tensor([label_map[int(v)] for v in batch_labels])
            loss = nn.CrossEntropyLoss()(logits, mapped)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--output", required=True, help="Fresh output directory")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)

    rows = []
    for seed in (42, 123, 2026):
        dataset = SyntheticIdentityDataset(seed=seed)
        train_set, _, test_set = stratified_identity_split(dataset, 0.7, 0.15, seed)
        gallery, probes = split_gallery_probes(test_set)
        for name in ("custom_cnn", "resnet18_scratch"):
            seed_everything(seed)
            model = (FindKinEmbedding(128) if name == "custom_cnn"
                     else ResNet18Embedding(128, pretrained=False))
            model = train_one(model, train_set, args.epochs, seed)
            gallery_vectors, gallery_labels = build_gallery(model, gallery)
            vectors, labels = build_gallery(model, probes)
            metrics = retrieval_rank_metrics(vectors, labels, gallery_vectors, gallery_labels)
            rows.append({"baseline": name, "seed": seed, **metrics})
    path = output / "baseline_results.json"
    path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(json.dumps({"output": str(path), "results": rows}, indent=2))


if __name__ == "__main__":
    main()
