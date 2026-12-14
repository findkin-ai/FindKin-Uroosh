import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

from final_eval import main as final_main
from findkin.config import FindKinConfig
from findkin.data import read_celeba_manifest
from findkin.real_pilot import run, select_candidate_cutoff
from findkin.train import create_dataset
from scripts.build_celeba_subset import main as build
from scripts.build_celeba_subset import verify_images


def test_real_dataset_configuration_cannot_fall_back(tmp_path):
    with pytest.raises(ValueError, match="requires both"):
        create_dataset(FindKinConfig(dataset="celeba", celeba_root=str(tmp_path)), ("train",))
    with pytest.raises(ValueError, match="requires both"):
        create_dataset(FindKinConfig(celeba_manifest="missing.json"), ("train",))
    with pytest.raises(ValueError, match="conflict"):
        create_dataset(FindKinConfig(dataset="synthetic", forestpersons_root=str(tmp_path)))


def test_candidate_cutoff_uses_unknown_far_and_correct_known_accepts():
    scores = [.96, .83, .92, .78, .63]
    known = [True, True, True, False, False]
    correct = [True, True, False, False, False]
    result = select_candidate_cutoff(scores, known, correct, 0)
    assert result["threshold"] == .83
    assert result["validation_unknown_far"] == 0
    assert result["validation_correct_accept_rate"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="enrolled and unknown"):
        select_candidate_cutoff([.5], [True], [True], .05)


def test_pixel_duplicates_and_corrupt_input_are_detected(tmp_path):
    first, second = tmp_path / "a.png", tmp_path / "b.png"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(first)
    second.write_bytes(first.read_bytes())
    with pytest.raises(ValueError, match="Exact decoded image duplicate"):
        verify_images([(first, "train"), (second, "val")])
    second.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="could not be decoded"):
        verify_images([(second, "train")])


def test_manifest_pipeline_uses_heldout_images_and_frozen_cutoff(tmp_path, monkeypatch):
    root = tmp_path / "raw"
    images = root / "img_align_celeba" / "img_align_celeba"
    images.mkdir(parents=True)
    identity, attrs = [], ["image_id,Eyeglasses,Wearing_Hat,Blurry"]
    for label in range(1, 7):
        for i in range(4):
            name = f"{label:03d}{i:03d}.png"
            Image.new("RGB", (16, 16), (label * 30, 40 * i, label * i + 30)).save(images / name)
            identity.append(f"{name} {label}")
            attrs.append(f"{name},{1 if i == 3 else -1},-1,-1")
    (root / "identity_CelebA.txt").write_text("\n".join(identity), encoding="utf-8")
    (root / "list_attr_celeba.csv").write_text("\n".join(attrs), encoding="utf-8")
    plan = tmp_path / "plan.json"
    plan.write_text(json.dumps({
        "approval": "fixture", "protocol": "heldout_identity", "seed": 42,
        "identity_counts": {"train": 2, "validation_known": 1, "validation_unknown": 1,
                            "test_known": 1, "test_unknown": 1},
        "images_per_identity": {"train": 2, "gallery": 1, "query": 1, "unknown": 1, "shift": 1},
        "shift_attributes": ["Eyeglasses"],
    }), encoding="utf-8")
    manifest = tmp_path / "manifest.json"
    monkeypatch.setattr(sys, "argv", ["builder", "--root", str(root), "--plan", str(plan),
                                     "--output", str(manifest)])
    build()
    metadata, digest = read_celeba_manifest(manifest)
    assert metadata["split_counts"]["shifted_test_locked"] == 1
    assert all(r["split"] != "shifted_test_locked" for r in metadata["records"])
    assert metadata["selected_decodable_images"] == 11
    locked = manifest.with_name(metadata["shift_manifest"])

    config = FindKinConfig(dataset="celeba", celeba_manifest=str(manifest), celeba_root=str(root),
                           epochs=1, image_size=16, embedding_dim=8, batch_size=4)
    training = create_dataset(config, ("train",))["train"]
    sample, _, _ = training[0]
    source_path = root / training.records[0]["path"]
    original_bytes = source_path.read_bytes()
    source_path.write_bytes(original_bytes + b" ")
    with pytest.raises(ValueError, match="source image changed"):
        training[0]
    source_path.write_bytes(original_bytes)
    assert sample.shape == (3, 16, 16)
    assert np.isfinite(sample.numpy()).all() and 0 <= sample.min() <= sample.max() <= 1
    with pytest.raises(ValueError, match="explicit unlocked"):
        create_dataset(config, ("shifted_test_locked",))

    # A missing companion should prevent final evaluation, never development work.
    locked_fixture = locked.read_bytes()
    locked.unlink()
    report_dir, model_dir = tmp_path / "report", tmp_path / "model"
    result = run(config, report_dir, model_dir, .05)
    assert set(result["clean_test"]) == {"trained_cnn", "untrained_cnn", "corner_rgb"}
    assert all(metrics["known_probe_count"] == metrics["unknown_probe_count"] == 1
               for metrics in result["clean_test"].values())
    assert FindKinConfig.load(model_dir / "config.json").celeba_manifest_sha256 == digest
    assert (report_dir / "operating-point.json").is_file()
    from app import build_demo
    demo = build_demo(str(model_dir / "findkin_embedding.pt"), str(model_dir / "gallery.npz"))
    assert not any(f.api_name == "synthetic_example" for f in demo.fns.values())
    retrieve = next(f.fn for f in demo.fns.values() if f.api_name == "retrieve")
    upload = np.rint(sample.numpy().transpose(1, 2, 0) * 255).astype(np.uint8)
    assert retrieve(upload)[1].count("<li>") == 1

    from findkin.cli import main as cli_main
    score_path = report_dir / "validation-scores.json"
    monkeypatch.setattr(sys, "argv", [
        "findkin", "evaluate", "--model", str(model_dir / "findkin_embedding.pt"),
        "--partition", "validation", "--protocol", "open-set", "--validation-scores", str(score_path),
    ])
    cli_main()
    scores = json.loads(score_path.read_text(encoding="utf-8"))
    assert scores["partition"] == "validation" and len(scores["scores"]) == 2

    locked.write_bytes(locked_fixture + b" ")
    final_output = report_dir / "fixture-final.json"
    monkeypatch.setattr(sys, "argv", [
        "final_eval", "--model", str(model_dir / "findkin_embedding.pt"),
        "--operating-point", str(report_dir / "operating-point.json"), "--output", str(final_output),
    ])
    with pytest.raises(SystemExit) as error:
        final_main()
    assert error.value.code == 2
    assert not final_output.exists()
    locked.write_bytes(locked_fixture)
    final_main()
    assert json.loads(final_output.read_text(encoding="utf-8"))["known_probe_count"] == 1
