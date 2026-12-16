"""Check private scenario assignments using throwaway generated fixtures."""
import json

import pytest

from scripts import run_private_testing as runner


def test_read_authorized_plan_and_enforce_folder_assignments(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    for role in ("found", "missing", "unrelated", "robustness"):
        directory = tmp_path / role
        directory.mkdir()
        (directory / "generated.png").write_bytes(role.encode())
    assignments = {key: {"missing": "generated.png", "found": "generated.png"}
                   for key in runner.SCENARIOS}
    manifest = tmp_path / "scenarios.json"
    manifest.write_text(json.dumps({"authorized": True, "scenarios": assignments,
                                    "robustness": ["generated.png"]}), encoding="utf-8")
    photos, probes = runner.load_assignments()
    assert photos["missing-first"] == {"missing": b"missing", "found": b"found"}
    assert photos["unrelated-similar"] == {"missing": b"unrelated", "found": b"unrelated"}
    assert probes == [b"robustness"]
    with pytest.raises(ValueError, match="plain filename"):
        runner.private_image("../generated.png", "missing")


def test_require_private_authorization(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    (tmp_path / "scenarios.json").write_text('{"authorized": false}', encoding="utf-8")
    with pytest.raises(ValueError, match="confirm authorization"):
        runner.load_assignments()
