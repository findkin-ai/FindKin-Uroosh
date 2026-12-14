"""Shared preprocessing, cached gallery validation, and identity ranking for the demos."""
from pathlib import Path
from typing import BinaryIO

import numpy as np
from PIL import Image
import torch

from findkin.models import FindKinEmbedding
from findkin.retrieval import cosine_search


def load_configured_encoder(path, config):
    encoder = FindKinEmbedding(config.embedding_dim, spatial_bins=config.spatial_bins)
    encoder.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return encoder.eval()


def load_gallery(path: str | Path | BinaryIO, embedding_dim: int) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as cache:
        if not {"embeddings", "labels"} <= set(cache.files):
            raise ValueError("Gallery cache must contain embeddings and labels")
        vectors = np.asarray(cache["embeddings"], dtype=np.float32)
        labels = np.asarray(cache["labels"])
    if vectors.ndim != 2 or vectors.shape[1] != embedding_dim:
        raise ValueError(f"Gallery vectors must have shape (images, {embedding_dim})")
    if not len(vectors):
        raise ValueError("Gallery is empty. Supply a cache with at least one enrolled image.")
    if labels.shape != (len(vectors),) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("Gallery must contain one integer identity label per image")
    if not np.isfinite(vectors).all() or not np.allclose(
        np.linalg.norm(vectors, axis=1), 1.0, atol=1e-3, rtol=0
    ):
        raise ValueError("Gallery vectors must be finite and L2-normalized")
    return vectors, labels


def prepare_face(image: Image.Image, size: int) -> torch.Tensor:
    image = image.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)
    array = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255.0
    return torch.from_numpy(array)


@torch.inference_mode()
def rank_candidates(model, query, vectors, labels, limit=5):
    """Return the highest-scoring reference row per identity, in stable score order."""
    embedding = model(query.unsqueeze(0)).numpy()[0]
    scores, rows = cosine_search(embedding, vectors, np.arange(len(labels)), len(labels))
    seen = set()
    candidates = []
    for score, row in zip(scores, rows):
        label = int(labels[row])
        if label in seen:
            continue
        seen.add(label)
        candidates.append((int(row), label, float(np.clip(score, -1, 1))))
        if len(candidates) == limit:
            break
    return candidates
