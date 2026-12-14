import numpy as np


def reject_by_similarity(scores: np.ndarray, threshold: float = 0.5) -> np.ndarray:
    scores = np.asarray(scores).reshape(-1)
    return scores >= threshold
