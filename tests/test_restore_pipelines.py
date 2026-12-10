import hashlib
import json

import pytest

from scripts.restore_pipelines import restore


def test_import_original_checks_source_and_preserves_valid_destination(tmp_path):
    destination = tmp_path / "artifacts/M3/locked/pipeline.joblib"
    source = tmp_path / "handoff/artifacts/M3/locked/pipeline.joblib"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"original")
    meta = {
        "model": "M3",
        "run_id": "locked",
        "artifact_path": "artifacts/M3/locked/pipeline.joblib",
        "artifact_sha256": hashlib.sha256(b"original").hexdigest(),
    }
    restore(tmp_path, meta, source_dir=tmp_path / "handoff")
    assert destination.read_bytes() == b"original"
    source.write_bytes(b"wrong")
    restore(tmp_path, meta, source_dir=tmp_path / "handoff")
    assert destination.read_bytes() == b"original"
    destination.unlink()
    with pytest.raises(ValueError, match="M3.*SHA-256"):
        restore(tmp_path, meta, source_dir=tmp_path / "handoff")
    assert not destination.exists()


def test_missing_pipeline_requires_original_without_training(tmp_path):
    meta = {
        "model": "M3",
        "run_id": "locked",
        "artifact_path": "artifacts/M3/locked/pipeline.joblib",
        "artifact_sha256": hashlib.sha256(b"original").hexdigest(),
    }
    with pytest.raises(FileNotFoundError, match="source-dir"):
        restore(tmp_path, meta)


def test_import_rejects_wrong_model_run_path(tmp_path):
    meta = {
        "model": "M3",
        "run_id": "locked",
        "artifact_path": "artifacts/M4/other/pipeline.joblib",
        "artifact_sha256": hashlib.sha256(b"original").hexdigest(),
    }
    with pytest.raises(ValueError, match="model/run"):
        restore(tmp_path, meta, source_dir=tmp_path / "handoff")


def test_import_rejects_wrong_handoff_metadata(tmp_path):
    source = tmp_path / "handoff/M3/locked/pipeline.joblib"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"original")
    meta = {
        "model": "M3",
        "run_id": "locked",
        "artifact_path": "artifacts/M3/locked/pipeline.joblib",
        "artifact_sha256": hashlib.sha256(b"original").hexdigest(),
    }
    source.with_name("metadata.json").write_text(json.dumps({**meta, "run_id": "other"}), "utf-8")
    with pytest.raises(ValueError, match="handoff metadata"):
        restore(tmp_path, meta, source_dir=tmp_path / "handoff")
    assert not (tmp_path / meta["artifact_path"]).exists()


def test_restore_reuses_only_the_locked_file(tmp_path):
    path = tmp_path / "artifacts/M3/locked/pipeline.joblib"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"locked")
    meta = {
        "model": "M3",
        "artifact_path": "artifacts/M3/locked/pipeline.joblib",
        "run_id": "locked",
        "artifact_sha256": hashlib.sha256(b"locked").hexdigest(),
    }
    restore(tmp_path, meta)
    path.write_bytes(b"different run")
    with pytest.raises(ValueError, match="differs from released M3"):
        restore(tmp_path, meta)
    assert path.read_bytes() == b"different run"
