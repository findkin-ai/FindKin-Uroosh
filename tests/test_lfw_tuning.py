import numpy as np
import pytest
import torch

from findkin.lfw_tune import batch_hard_triplet, supervised_contrastive
from findkin.lfw_tune_select import apply_probability, candidate_rows, fit_probability


def test_supervised_contrastive_prefers_close_positives_and_has_finite_gradient():
    labels = torch.tensor([0, 0, 1, 1])
    good = torch.tensor([[1., 0.], [1., 0.], [-1., 0.], [-1., 0.]], requires_grad=True)
    bad = good.detach()[[0, 2, 1, 3]]
    loss = supervised_contrastive(good, labels)
    assert loss < supervised_contrastive(bad, labels)
    assert batch_hard_triplet(good, labels) < batch_hard_triplet(bad, labels)
    loss.backward()
    assert torch.isfinite(good.grad).all()
    with pytest.raises(ValueError, match="positive"):
        supervised_contrastive(good, torch.arange(4))


def test_rejection_margin_uses_next_distinct_identity():
    gallery = np.array([1, 1, 2, 3])
    queries = np.array([1, 4])
    scores = np.array([[.95, .94, .80, .50], [.60, .59, .63, .70]])
    features, correct, known = candidate_rows(scores, queries, gallery)
    assert features[:, 1] == pytest.approx([.15, .07])
    assert correct.tolist() == [True, False]
    assert known.tolist() == [True, False]


def test_serialized_probability_transforms_and_constant():
    features = np.array([[.1, .02], [.3, .01], [.8, .08], [.9, .14]])
    labels = np.array([0, 0, 1, 1])
    for name in ("logistic_cosine", "logistic_top_and_margin", "isotonic_cosine"):
        predicted = apply_probability(fit_probability(name, features, labels), features)
        assert predicted[-1] > predicted[0]
        assert np.all((predicted >= 0) & (predicted <= 1))
    assert apply_probability(fit_probability("constant", features, labels), features) == pytest.approx([.5] * 4)
