import numpy as np
from scipy.optimize import minimize


def platt_scale(scores: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Return fitted values for the supplied samples (in-sample only)."""
    return apply_calibrator(scores, *fit_calibrator(scores, labels))


def fit_calibrator(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    if scores.shape != labels.shape or not np.isfinite(scores).all():
        raise ValueError("Calibration requires matching finite scores and labels")
    if not np.array_equal(np.unique(labels), [0, 1]):
        raise ValueError("Calibration requires both correct and incorrect validation outcomes")
    labels = labels.astype(np.float64)

    def objective(parameters):
        offset, inverse_temperature = parameters
        logits = inverse_temperature * (scores - offset)
        loss = np.logaddexp(0.0, logits) - labels * logits
        return float(np.mean(loss))

    result = minimize(
        objective,
        x0=np.asarray([float(np.mean(scores)), 1.0]),
        bounds=[(float(scores.min() - 1), float(scores.max() + 1)), (0.05, 20.0)],
        method="L-BFGS-B",
    )
    if not result.success:
        raise RuntimeError(f"Calibration fit failed: {result.message}")
    return tuple(float(value) for value in result.x)


def apply_calibrator(scores: np.ndarray, offset: float, inverse_temperature: float) -> np.ndarray:
    logits = inverse_temperature * (np.asarray(scores).reshape(-1) - offset)
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -50.0, 50.0)))


def calibration_bins(confidence: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> list[dict]:
    confidence = np.asarray(confidence, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels).reshape(-1)
    if n_bins < 1 or not len(confidence) or confidence.shape != labels.shape:
        raise ValueError("Calibration requires a positive bin count and matching nonempty inputs")
    if not np.isfinite(confidence).all() or np.any((confidence < 0) | (confidence > 1)):
        raise ValueError("Confidence must contain finite probabilities in [0, 1]")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Calibration labels must be binary")

    edges = np.linspace(0, 1, n_bins + 1)
    indices = np.searchsorted(edges[1:-1], confidence, side="right")
    bins = []
    for index, (lower, upper) in enumerate(zip(edges[:-1], edges[1:])):
        mask = indices == index
        if mask.any():
            bins.append({
                "lower": float(lower),
                "upper": float(upper),
                "count": int(mask.sum()),
                "mean_confidence": float(confidence[mask].mean()),
                "accuracy": float(labels[mask].mean()),
            })
    return bins


def expected_calibration_error(confidence: np.ndarray, labels: np.ndarray,
                               n_bins: int = 10) -> float:
    bins = calibration_bins(confidence, labels, n_bins)
    return sum(row["count"] * abs(row["mean_confidence"] - row["accuracy"]) for row in bins) / np.size(labels)


def temperature_scale(logits: np.ndarray, temperature: float) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64).reshape(-1)
    temperature = max(float(temperature), 1e-6)
    logits = logits / temperature
    logits = np.clip(logits, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-logits))


def fit_temperature(scores: np.ndarray, labels: np.ndarray) -> float:
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    labels = np.asarray(labels, dtype=np.float64).reshape(-1)

    def objective(log_temperature):
        temperature = np.exp(log_temperature[0])
        probabilities = temperature_scale(scores, temperature)
        loss = -(labels * np.log(probabilities + 1e-12)
                 + (1 - labels) * np.log1p(-probabilities + 1e-12)).mean()
        return float(loss)

    result = minimize(objective, x0=np.asarray([0.0]),
                      bounds=[(-4.0, 4.0)], method="L-BFGS-B")
    return float(np.exp(result.x[0]))


def coverage_accuracy_curve(confidence: np.ndarray, labels: np.ndarray,
                            fractions: int = 20) -> list[dict]:
    confidence = np.asarray(confidence).reshape(-1)
    labels = np.asarray(labels).reshape(-1).astype(bool)
    order = np.argsort(-confidence)
    curve = []
    for count in np.linspace(max(1, len(order) // fractions), len(order), fractions,
                             dtype=int):
        selected = order[:count]
        curve.append({
            "coverage": float(count / len(order)),
            "accuracy": float(labels[selected].mean()),
        })
    return curve
