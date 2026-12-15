"""Append-only ordered episode logs with explicit, checked resume on Linux."""

import fcntl
import json
from contextlib import contextmanager
from pathlib import Path


def _valid_prefix(log, expected, fields):
    count = 0
    for index, line in enumerate(iter(log.readline, b"")):
        if not line.endswith(b"\n"):
            # Interrupted final write. Keep a copy, recompute that entire episode.
            Path(log.name).with_suffix(".partial").write_bytes(line)
            log.truncate(log.tell() - len(line))
            log.seek(0, 2)
            break
        row = json.loads(line)
        if index >= len(expected) or any(
            row.get(k, "none" if k == "mask" else None) != expected[index][k]
            for k in fields
        ):
            raise ValueError(f"Trial mismatch at line {index + 1} of {log.name}")
        count += 1
    return count


@contextmanager
def ordered_log(out, config, identities, resume=False):
    """Only resume the exact same grid, checkpoint and protocol (workers may vary)."""
    out = Path(out)
    out.mkdir(exist_ok=resume, parents=True)
    config = json.loads(json.dumps(config, default=str))
    descriptor = out / "config.json"
    with (out / "episodes.jsonl").open("a+b") as log:
        fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if descriptor.exists():
            saved = json.loads(descriptor.read_text())
            for key, val in config.items():
                if (
                    key not in ("workers", "ckpt", "out", "torch")
                    and saved.get(key, "none" if key == "mask" else None) != val
                ):
                    raise ValueError(f"Cannot resume after changing {key}")
            if saved.get("torch") != config.get("torch"):
                raise ValueError("Use original PyTorch version for paired trials")
        elif log.tell():
            raise ValueError("Existing results lack config.json")
        else:
            descriptor.write_text(json.dumps(config, indent=2))
        log.seek(0)
        start = _valid_prefix(log, identities, list(identities[0])) if identities else 0

        def append(row):
            log.write((json.dumps(row, allow_nan=False) + "\n").encode())
            log.flush()

        yield start, append
