from io import BytesIO

import numpy as np
import torch

from findkin.lfw_compliance_dev import pareto, slim_channels
from findkin.lfw_compliance_shift import measures
from findkin.models import FindKinEmbedding


def test_true_channel_pruning_reduces_dense_model_size_and_preserves_source():
    model = FindKinEmbedding(128, spatial_bins=2).eval()
    image = torch.zeros(1, 3, 64, 64)
    full_width = slim_channels(model, 1)
    slim = slim_channels(model)
    assert torch.allclose(model(image), full_width(image))
    assert slim(image).shape == (1, 128)
    assert sum(p.numel() for p in slim.parameters()) < sum(p.numel() for p in model.parameters())
    assert tuple(layer.out_channels for layer in slim.modules() if isinstance(layer, torch.nn.Conv2d)) == (24, 48, 96)
    source, reduced = BytesIO(), BytesIO()
    torch.save(model.state_dict(), source)
    torch.save(slim.state_dict(), reduced)
    assert reduced.tell() < source.tell()
    assert model.backbone[0].out_channels == 32


def test_pareto_compares_accuracy_and_all_costs():
    points = {
        "a": {"rank1_accuracy": .4, "size": 10, "latency": 3},
        "b": {"rank1_accuracy": .3, "size": 10, "latency": 4},
        "c": {"rank1_accuracy": .35, "size": 8, "latency": 4},
        "d": {"rank1_accuracy": .4, "size": 10, "latency": 3},
    }
    pareto(points, ("size", "latency"))
    assert points["a"]["dominated_by_size_latency"] == []
    assert points["b"]["dominated_by_size_latency"] == ["a", "c", "d"]


def test_all_known_rejections_count_as_missed_not_unknown_far():
    gallery = np.eye(2, dtype=np.float32)
    labels = np.array([1, 2])
    probes = gallery * 0.4
    report = measures(probes, labels, gallery, labels, .8)
    assert report["rank1_accuracy"] == 1
    assert report["rejected"] == 2
    assert report["macro_f1_with_rejections"] == 0
    assert report["false_acceptance_rate"] is None
