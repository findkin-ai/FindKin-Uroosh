"""Smoke-test the separate quality inputs without weights or restricted datasets."""
import numpy as np
import torch

from scripts.quality_study_data import LABELS, SIZE, statistical_features, variants
from scripts.run_quality_study import QualityCNN, TransferNet, assess, normalize


def test_quality_degradations_are_reproducible():
    rng = np.random.default_rng(12)
    image = rng.integers(0, 256, (SIZE, SIZE, 3), dtype=np.uint8)
    rows, strengths = variants(image, 341)
    replay, replay_strengths = variants(image, 341)
    assert strengths == replay_strengths
    assert len(rows) == len(LABELS)
    assert all(np.array_equal(a, b) for a, b in zip(rows, replay))
    assert all(not np.array_equal(row, image) for row in rows[1:])
    six = statistical_features(np.stack(rows))
    assert six.shape == (4, 6)
    assert np.isfinite(six).all()
    assert six[2, 0] < six[0, 0]
    assert six[1, 3] < six[0, 3]


def test_quality_model_outputs_and_metric_order():
    batch = np.zeros((2, SIZE, SIZE, 3), dtype=np.uint8)
    with torch.inference_mode():
        assert QualityCNN().eval()(normalize(batch)).shape == (2, 4)
        mobile = TransferNet().eval()
        assert mobile(normalize(batch, imagenet=True)).shape == (2, 4)
    assert not any(parameter.requires_grad for parameter in mobile.features.parameters())
    result = assess(np.arange(4), np.eye(4))
    assert result["accuracy"] == result["macro"]["f1-score"] == 1
    assert result["confusion"] == np.eye(4, dtype=int).tolist()
