import torch
import numpy as np
import pytest

from findkin.config import FindKinConfig
from findkin.data import SyntheticIdentityDataset, split_gallery_probes, stratified_identity_split
from findkin.models import FindKinEmbedding
from findkin.robustness import corruption
from findkin.retrieval import (
    binary_similarity_metrics,
    retrieval_rank_metrics,
    select_similarity_threshold,
)
from findkin.calibration import calibration_bins, expected_calibration_error, platt_scale
from findkin.reject import reject_by_similarity
from findkin.efficiency import measure_latency
from findkin.evaluate import summarize_retrieval
from findkin.train import train
from findkin.calibration import fit_temperature, temperature_scale, coverage_accuracy_curve


def test_synthetic_dataset_and_split():
    dataset = SyntheticIdentityDataset(num_identities=4, images_per_identity=6)
    train, val, test = stratified_identity_split(dataset, 0.7, 0.15)
    assert len(train) > 0
    assert len(test) > 0
    image, label, metadata = dataset[0]
    assert image.shape == (3, 128, 128)
    assert isinstance(label, int)
    assert {"visibility", "pose", "scene"} <= metadata.keys()


def test_embedding_normalized():
    model = FindKinEmbedding(32)
    output = model(torch.zeros(2, 3, 128, 128))
    norms = output.norm(dim=1)
    assert output.shape == (2, 32)
    assert torch.allclose(norms, torch.ones(2), atol=1e-5)


def test_supporting_modules():
    images = torch.rand(2, 3, 128, 128)
    noisy = corruption(images, "noise", 1.0)
    assert noisy.shape == images.shape
    scores = np.asarray([0.2, 0.8])
    calibrated = platt_scale(scores, np.asarray([0, 1]))
    assert calibrated.shape == scores.shape
    assert np.all((calibrated >= 0) & (calibrated <= 1))
    assert reject_by_similarity(scores, 0.5).tolist() == [False, True]
    metrics = measure_latency(FindKinEmbedding(32), repeats=2)
    assert metrics["parameter_count"] > 0


def test_temperature_and_coverage():
    scores = np.asarray([0.2, 0.4, 0.7, 0.9])
    labels = np.asarray([0, 0, 1, 1])
    temperature = fit_temperature(scores, labels)
    calibrated = temperature_scale(scores, temperature)
    curve = coverage_accuracy_curve(calibrated, labels)
    assert calibrated.shape == scores.shape
    assert len(curve) > 0


def test_new_corruptions():
    images = torch.rand(2, 3, 128, 128)
    jpeg = corruption(images, "jpeg", 1.0)
    occluded = corruption(images, "occlusion", 1.0)
    low_light = corruption(images, "low_light", 1.0)
    assert jpeg.shape == images.shape
    assert occluded.shape == images.shape
    assert low_light.max() <= images.max()


def test_identity_splits_do_not_overlap():
    dataset = SyntheticIdentityDataset(num_identities=6, images_per_identity=8, seed=42)
    train, val, test = stratified_identity_split(dataset, 0.7, 0.15, 42)
    train_ids = {int(dataset[i][1]) for i in train.indices}
    val_ids = {int(dataset[i][1]) for i in val.indices}
    test_ids = {int(dataset[i][1]) for i in test.indices}
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_reusable_rank_and_open_set_metrics():
    probe_vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    gallery_vectors = np.asarray([[1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    probe_labels = np.asarray([10, 20])
    gallery_labels = np.asarray([10, 20])
    rank = retrieval_rank_metrics(probe_vectors, probe_labels, gallery_vectors, gallery_labels)
    assert rank["recall_at_1"] == 1.0
    assert rank["recall_at_5"] == 1.0
    assert rank["mean_average_precision"] == 1.0

    open_set = binary_similarity_metrics(
        np.asarray([0.9, 0.1, 0.8, 0.2]),
        np.asarray([True, False, True, False]),
    )
    assert open_set["roc_auc"] == 1.0
    assert open_set["average_precision"] == 1.0


def test_threshold_is_selected_only_from_supplied_pairs():
    selected = select_similarity_threshold(
        np.asarray([0.95, 0.80, 0.40, 0.20]),
        np.asarray([True, True, False, False]),
    )
    assert 0.0 <= selected["threshold"] <= 1.0
    assert selected["tpr"] == 1.0

    # With no score separation, an abstain-all threshold ties and is preferred.
    tied = select_similarity_threshold(np.array([1.0, 1.0]), np.array([True, False]))
    assert tied["threshold"] > 1.0
    assert tied["far"] == 0.0


def test_paired_split_enrolls_every_query_identity_without_reusing_images():
    dataset = SyntheticIdentityDataset(num_identities=6, images_per_identity=4, image_size=24)
    train_set, validation, test = stratified_identity_split(dataset, 0.5, 0.2, 42)
    gallery, queries = split_gallery_probes(test)
    assert set(gallery.indices).isdisjoint(queries.indices)
    assert {dataset[i][1] for i in gallery.indices} == {dataset[i][1] for i in queries.indices}
    assert len(gallery) + len(queries) == len(test)
    fitted_ids = {dataset[i][1] for part in (train_set, validation) for i in part.indices}
    assert not fitted_ids & {dataset[i][1] for i in queries.indices}


def test_hand_rank_and_rejection_denominators():
    gallery = np.array([[1, 0], [.8, .6], [.6, .8]], dtype=np.float32)
    labels = np.array([1, 2, 2])
    queries = np.array([[1, 0], [-1, 0], [1, 0], [-1, 0]], dtype=np.float32)
    metrics, _ = summarize_retrieval(queries, np.array([2, 2, 99, 99]), gallery, labels, .5)
    assert metrics["known_probe_count"] == 2
    assert metrics["unknown_probe_count"] == 2
    assert metrics["rank1_accuracy"] == .5
    assert metrics["mean_average_precision"] == pytest.approx(((.5 + 2 / 3) / 2 + 1) / 2)
    assert metrics["false_acceptance_rate"] == .5
    assert metrics["false_rejection_rate"] == .5
    assert metrics["known_wrong_match_rate"] == .5
    assert metrics["accepted_accuracy"] == 0.0

    absent, _ = summarize_retrieval(queries[:1], np.array([99]), gallery, labels, .5)
    assert absent["rank1_accuracy"] is None
    assert absent["false_rejection_rate"] is None
    assert absent["pair_verification"]["roc_auc"] is None


def test_ece_bins_cover_every_probability_including_endpoints():
    confidence = np.array([0, .5, 1, .73])
    labels = np.array([1, 1, 0, 0])
    bins = calibration_bins(confidence, labels)
    assert sum(row["count"] for row in bins) == 4
    assert expected_calibration_error(confidence, labels) == pytest.approx((1 + .5 + 1 + .73) / 4)
    with pytest.raises(ValueError, match="matching nonempty"):
        expected_calibration_error(np.array([]), np.array([]))


def test_training_refuses_existing_output(tmp_path):
    marker = tmp_path / "findkin_embedding.pt"
    marker.write_bytes(b"preserve")
    with pytest.raises(FileExistsError):
        train(FindKinConfig(output_dir=str(tmp_path)))
    assert marker.read_bytes() == b"preserve"


def test_spatial_training_checkpoint_is_evaluable_from_cli(tmp_path, monkeypatch, capsys):
    import json
    import sys

    from findkin.cli import main
    from findkin.config import FindKinConfig
    from findkin.train import train

    output = tmp_path / "spatial"
    config = FindKinConfig(image_size=16, embedding_dim=8, spatial_bins=2,
                           num_synthetic_identities=8, images_per_identity=4,
                           batch_size=16, epochs=1, output_dir=str(output))
    train(config)
    path = output / "findkin_embedding.pt"
    weights = torch.load(path, map_location="cpu", weights_only=True)
    assert weights["backbone.13.weight"].shape == (8, 512)
    monkeypatch.setattr(sys, "argv", ["findkin", "evaluate", "--model", str(path), "--examples", "1"])
    main()
    report = json.loads(capsys.readouterr().out)
    assert report["known_probe_count"] == report["probe_count"] > 0
    assert report["checkpoint_training_identity_overlap"] == []
    assert len(report["examples"]) == 1


def test_gallery_validation_rejects_empty_or_incompatible_cache(tmp_path):
    from app import load_gallery

    cache = tmp_path / "gallery.npz"
    np.savez(cache, embeddings=np.empty((0, 32), dtype=np.float32), labels=np.array([], dtype=int))
    with pytest.raises(ValueError, match="Gallery is empty"):
        load_gallery(cache, 32)
    vectors = np.eye(32, dtype=np.float32)[:2]
    np.savez(cache, embeddings=vectors, labels=np.array([3]))
    with pytest.raises(ValueError, match="integer identity label"):
        load_gallery(cache, 32)
    labels = np.array([3, 17])
    np.savez(cache, embeddings=vectors, labels=labels)
    with pytest.raises(ValueError, match="must have shape"):
        load_gallery(cache, 64)
    assert np.array_equal(load_gallery(cache, 32)[1], labels)
