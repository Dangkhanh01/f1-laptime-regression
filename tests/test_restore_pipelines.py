import hashlib

import pytest

from scripts.restore_pipelines import restore


def test_restore_reuses_only_the_locked_file(tmp_path):
    path = tmp_path / "pipeline.joblib"
    path.write_bytes(b"locked")
    meta = {
        "model": "M3",
        "artifact_path": path.name,
        "artifact_sha256": hashlib.sha256(b"locked").hexdigest(),
    }
    restore(tmp_path, meta)
    path.write_bytes(b"different run")
    with pytest.raises(ValueError, match="differs from released M3"):
        restore(tmp_path, meta)
    assert path.read_bytes() == b"different run"
