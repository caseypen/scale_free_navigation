from pathlib import Path

import pytest

from scale_free_nav.study.ledger import ordered_log


def test_recovery_checks_ownership_hash_context_and_partial_line(tmp_path):
    path = tmp_path / "trial"
    meta = dict(sha256="seedA", count=2, workers=1)
    rows = [dict(seed=3), dict(seed=4)]
    with ordered_log(path, meta, rows) as (offset, append):
        assert offset == 0
        append(rows[0])
        with pytest.raises(BlockingIOError):
            with ordered_log(path, meta, rows, resume=True):
                pass
    with (path / "episodes.jsonl").open("ab") as f:
        f.write(b'{"seed":4')
    with ordered_log(path, dict(meta, workers=3), rows, resume=True) as (
        offset,
        append,
    ):
        assert offset == 1
        append(rows[1])
    assert Path(path / "episodes.partial").read_bytes() == b'{"seed":4'
    with ordered_log(path, meta, rows, resume=True) as (offset, _):
        assert offset == 2
    for config, spec in [(dict(meta, sha256="seedB"), rows), (meta, rows[::-1])]:
        with pytest.raises(ValueError):
            with ordered_log(path, config, spec, resume=True):
                pass
