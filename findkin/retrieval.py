import numpy as np
import torch
from torch.utils.data import DataLoader
from sklearn.metrics import average_precision_score, roc_auc_score


@torch.inference_mode()
def build_gallery(model: torch.nn.Module, dataset, device: str = "cpu"):
    if not len(dataset):
        raise ValueError("Cannot embed an empty dataset")
    model.eval()
    loader = DataLoader(dataset, batch_size=64, shuffle=False)
    vectors, labels = [], []
    for images, batch_labels, _ in loader:
        vectors.append(model(images.to(device)).cpu().numpy())
        labels.extend([int(label) for label in batch_labels])
    return np.vstack(vectors).astype(np.float32), np.asarray(labels)


def cosine_search(query: np.ndarray, gallery: np.ndarray,
                  gallery_labels: np.ndarray, top_k: int = 5):
    query = query.astype(np.float32, copy=False)
    gallery = gallery.astype(np.float32, copy=False)
    scores = gallery @ query
    order = np.argsort(-scores, axis=0, kind="stable")[:top_k]
    return scores[order], gallery_labels[order]


def retrieval_rank_metrics(
    probe_vectors: np.ndarray,
    probe_labels: np.ndarray,
    gallery_vectors: np.ndarray,
    gallery_labels: np.ndarray,
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict:
    """Compute rank-based metrics without treating cosine similarity as probability."""
    probe_vectors = np.asarray(probe_vectors, dtype=np.float32)
    probe_labels = np.asarray(probe_labels).reshape(-1)
    gallery_vectors = np.asarray(gallery_vectors, dtype=np.float32)
    gallery_labels = np.asarray(gallery_labels).reshape(-1)
    if probe_vectors.shape[0] != probe_labels.shape[0]:
        raise ValueError("probe_vectors and probe_labels must contain the same number of rows")
    if gallery_vectors.shape[0] != gallery_labels.shape[0]:
        raise ValueError("gallery_vectors and gallery_labels must contain the same number of rows")

    scores = probe_vectors @ gallery_vectors.T
    order = np.argsort(-scores, axis=1, kind="stable")
    metrics = {}
    for k in ks:
        effective_k = min(k, gallery_vectors.shape[0])
        hit = np.mean([
            int(probe_labels[i] in gallery_labels[order[i, :effective_k]])
            for i in range(len(probe_labels))
        ]) if len(probe_labels) else 0.0
        metrics[f"recall_at_{k}"] = float(hit)

    positive = []
    ap_labels = []
    for i, expected in enumerate(probe_labels):
        ranking = gallery_labels[order[i]]
        binary = (ranking == expected).astype(np.int32)
        ap_labels.append(binary)
        positive.append(binary[:1].mean() if binary.size else 0.0)
    metrics["rank1_accuracy"] = float(np.mean(positive))

    # Per-query AP (binary relevance) is mean-free when a query identity is absent.
    query_aps = []
    for binary in ap_labels:
        relevant = int(binary.sum())
        if relevant:
            hit_count = 0
            precision_sum = 0.0
            for position, is_relevant in enumerate(binary, start=1):
                if is_relevant:
                    hit_count += 1
                    precision_sum += hit_count / position
            query_aps.append(precision_sum / relevant)
    metrics["mean_average_precision"] = float(np.mean(query_aps)) if query_aps else 0.0
    return metrics


def binary_similarity_metrics(
    scores: np.ndarray,
    labels: np.ndarray,
) -> dict:
    """Evaluate genuine/impostor similarity pairs with ROC and threshold-independent AUC."""
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).reshape(-1).astype(bool)
    if scores.shape != labels.shape:
        raise ValueError("scores and labels must have the same shape")
    if not np.isfinite(scores).all():
        raise ValueError("scores must contain only finite values")
    genuine = scores[labels]
    impostor = scores[~labels]
    if not genuine.size or not impostor.size:
        return {
            "roc_auc": None,
            "average_precision": None,
            "genuine_count": int(genuine.size),
            "impostor_count": int(impostor.size),
        }
    binary_labels = labels.astype(np.int32)
    return {
        "roc_auc": float(roc_auc_score(binary_labels, scores)),
        "average_precision": float(average_precision_score(binary_labels, scores)),
        "genuine_count": int(genuine.size),
        "impostor_count": int(impostor.size),
        "genuine_mean": float(genuine.mean()),
        "impostor_mean": float(impostor.mean()),
    }


def select_similarity_threshold(
    scores: np.ndarray,
    labels: np.ndarray,
    objective: str = "youden",
) -> dict:
    """Fit a cosine threshold on a validation set only.

    Youden objective maximizes TPR-FPR. A 'target_far' objective can be used later
    without changing the test set. No shifted-test score is allowed in this function.
    """
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).reshape(-1).astype(bool)
    if scores.shape != labels.shape:
        raise ValueError("scores and labels must have the same shape")
    if not np.isfinite(scores).all():
        raise ValueError("scores must contain only finite values")
    if not labels.any() or labels.all():
        raise ValueError("threshold fitting requires both positive and negative validation pairs")

    thresholds = np.unique(np.r_[scores, np.nextafter(scores.max(), np.inf)])[::-1]
    rows = []
    for threshold in thresholds:
        accepted = scores >= threshold
        tp = np.mean(accepted & labels)
        fp = np.mean(accepted & ~labels)
        tn = np.mean(~accepted & ~labels)
        fn = np.mean(~accepted & labels)
        rows.append({
            "threshold": float(threshold),
            "tpr": float(tp / labels.mean()),
            "far": float(fp / (~labels).mean()),
            "frr": float(fn / labels.mean()),
            "tnr": float(tn / (~labels).mean()),
        })

    if objective == "youden":
        selected = max(rows, key=lambda row: row["tpr"] - row["far"])
    else:
        raise ValueError(f"Unknown threshold objective: {objective}")
    return selected
