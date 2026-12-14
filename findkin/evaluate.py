from pathlib import Path

import numpy as np

from findkin.config import FindKinConfig
from findkin.models import FindKinEmbedding
from findkin.retrieval import binary_similarity_metrics, build_gallery, retrieval_rank_metrics


def summarize_retrieval(probes, probe_labels, gallery, gallery_labels, threshold):
    """Separate enrolled-query ranking from unknown-query rejection."""
    if not np.isfinite(threshold):
        raise ValueError("The similarity threshold must be finite")
    scores = probes @ gallery.T
    best = scores.argmax(axis=1)
    top_scores = scores[np.arange(len(probes)), best]
    known = np.isin(probe_labels, gallery_labels)
    correct = gallery_labels[best] == probe_labels
    accepted = top_scores.astype(np.float64) >= threshold

    ranks = dict.fromkeys(
        ("recall_at_1", "recall_at_5", "recall_at_10", "rank1_accuracy", "mean_average_precision")
    )
    if known.any():
        ranks = retrieval_rank_metrics(probes[known], probe_labels[known], gallery, gallery_labels)
    pair_metrics = binary_similarity_metrics(scores, probe_labels[:, None] == gallery_labels[None, :])
    return {
        "probe_count": len(probe_labels),
        "gallery_count": len(gallery_labels),
        "known_probe_count": int(known.sum()),
        "unknown_probe_count": int((~known).sum()),
        "top1_accuracy": ranks["rank1_accuracy"],
        "accepted_accuracy": float(correct[accepted].mean()) if accepted.any() else None,
        "rejection_rate": float((~accepted).mean()),
        "mean_similarity": float(top_scores.mean()),
        "false_acceptance_rate": float(accepted[~known].mean()) if (~known).any() else None,
        "false_rejection_rate": float((~accepted[known]).mean()) if known.any() else None,
        "known_wrong_match_rate": float((accepted[known] & ~correct[known]).mean()) if known.any() else None,
        "threshold": float(threshold),
        **ranks,
        "pair_verification": pair_metrics,
        "top_result_correctness": binary_similarity_metrics(top_scores, correct),
    }, scores


def evaluate(model_path: str, gallery_dataset, probe_dataset, threshold: float = 0.5,
             example_count: int = 0, *, include_validation_scores: bool = False):
    config_path = Path(model_path).parent / "config.json"
    config = FindKinConfig.load(config_path) if config_path.is_file() else FindKinConfig()
    model = FindKinEmbedding.load(model_path, config.embedding_dim)
    gallery_vectors, gallery_labels = build_gallery(model, gallery_dataset)
    probe_vectors, probe_labels = build_gallery(model, probe_dataset)

    metrics, scores = summarize_retrieval(
        probe_vectors, probe_labels, gallery_vectors, gallery_labels, threshold
    )
    trained_ids = config.training_identity_ids
    metrics["checkpoint_training_identity_overlap"] = (
        sorted(set(probe_labels.tolist()) & set(trained_ids)) if trained_ids is not None else None
    )
    if include_validation_scores:
        best = scores.argmax(axis=1)
        enrolled = np.isin(probe_labels, gallery_labels)
        metrics["validation_scores"] = [
            {"probe_index": row, "identity": int(probe_labels[row]),
             "enrolled": bool(enrolled[row]), "correct": bool(gallery_labels[j] == probe_labels[row]),
             "top_cosine": float(scores[row, j])}
            for row, j in enumerate(best)
        ]
    if example_count:
        indices = getattr(probe_dataset, "indices", range(len(probe_labels)))
        gallery_indices = getattr(gallery_dataset, "indices", range(len(gallery_labels)))
        # Spread the examples across the probe set, including each end.
        rows = np.linspace(0, len(probe_labels) - 1, min(example_count, len(probe_labels)), dtype=int)
        metrics["examples"] = []
        for row in rows:
            best = int(np.argmax(scores[row]))
            genuine = scores[row, gallery_labels == probe_labels[row]]
            metrics["examples"].append({
                "query_index": int(indices[row]),
                "query_identity": int(probe_labels[row]),
                "top_gallery_index": int(gallery_indices[best]),
                "top_gallery_identity": int(gallery_labels[best]),
                "top_cosine": float(scores[row, best]),
                "best_genuine_cosine": float(genuine.max()) if genuine.size else None,
            })
    return metrics
