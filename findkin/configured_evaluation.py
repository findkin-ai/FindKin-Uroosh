"""Configuration-aware CLI evaluation using the archived scoring definitions."""
import numpy as np

from findkin.demo_inference import load_configured_encoder
from findkin.evaluate import summarize_retrieval
from findkin.retrieval import build_gallery


def evaluate_checkpoint(model_path, config, gallery, probes, threshold, example_count=0,
                        *, include_validation_scores=False):
    model = load_configured_encoder(model_path, config)
    gallery_vectors, gallery_labels = build_gallery(model, gallery)
    probe_vectors, probe_labels = build_gallery(model, probes)
    metrics, scores = summarize_retrieval(
        probe_vectors, probe_labels, gallery_vectors, gallery_labels, threshold,
    )
    trained = config.training_identity_ids
    metrics["checkpoint_training_identity_overlap"] = (
        sorted(set(probe_labels.tolist()) & set(trained)) if trained is not None else None
    )
    if include_validation_scores or example_count:
        best = scores.argmax(axis=1)
        enrolled = np.isin(probe_labels, gallery_labels)
        if include_validation_scores:
            metrics["validation_scores"] = [
                {"probe_index": i, "identity": int(label), "enrolled": bool(enrolled[i]),
                 "correct": bool(gallery_labels[best[i]] == label), "top_cosine": float(scores[i, best[i]])}
                for i, label in enumerate(probe_labels)
            ]
        if example_count:
            query_indices = getattr(probes, "indices", range(len(probes)))
            gallery_indices = getattr(gallery, "indices", range(len(gallery)))
            examples = []
            for i in np.linspace(0, len(probes) - 1, min(example_count, len(probes)), dtype=int):
                row = best[i]
                genuine = scores[i, gallery_labels == probe_labels[i]]
                examples.append({
                    "query_index": int(query_indices[i]), "query_identity": int(probe_labels[i]),
                    "top_gallery_index": int(gallery_indices[row]),
                    "top_gallery_identity": int(gallery_labels[row]), "top_cosine": float(scores[i, row]),
                    "best_genuine_cosine": float(genuine.max()) if genuine.size else None,
                })
            metrics["examples"] = examples
    return metrics
