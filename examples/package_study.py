"""Build a local research handoff with portable observations and selected weights."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from examples.export_study import REPORT, STUDY
from examples.train_routing import ROUTES, SEEDS

SOURCE_DIRS = ("scale_free_nav", "examples", "simulators", "tests", "assets")
INCLUDE = (
    ".py",
    ".toml",
    ".md",
    ".html",
    ".yaml",
    ".cpp",
    ".gif",
    ".png",
    ".json",
    ".txt",
    ".yml",
)
PRIVATE = re.compile(
    rb"@(?:\d{1,3}\.){3}\d{1,3}|/home/[a-zA-Z0-9_-]+/|[-]{5}BEGIN OPENSSH PRIVATE KEY"
)


def files():
    yield from map(
        Path,
        ("pyproject.toml", "README.md", "LICENSE", "checkpoints/flow_meta_v4_s4.pt"),
    )
    for folder in SOURCE_DIRS:
        for path in sorted(Path(folder).rglob("*")):
            if path.name == "LICENSE" or path.suffix in INCLUDE:
                yield path
    for path in sorted(REPORT.rglob("*")):
        if path.is_file() and not any(x.startswith(".") for x in path.parts):
            yield path


def build(out):
    """Keep only validated source records and checkpoints. No host scripts or raw logs."""
    configs = json.loads((REPORT / "source_data/training.json").read_text())
    out.parent.mkdir(parents=True, exist_ok=True)
    manifest = {}
    tmp = out.with_suffix(".partial")
    with ZipFile(tmp, "w", compression=ZIP_DEFLATED) as z:

        def add(name, data):
            if name in manifest or PRIVATE.search(data):
                raise ValueError(f"Duplicate or private input: {name}")
            stored = name.endswith((".zip", ".gif", ".png", ".pdf"))
            z.writestr(name, data, compress_type=ZIP_STORED if stored else ZIP_DEFLATED)
            manifest[name] = sha256(data).hexdigest()

        for path in files():
            if path.is_symlink() or not path.is_file():
                raise ValueError(f"Unexpected input {path}")
            add(path.as_posix(), path.read_bytes())
        for seed in SEEDS:
            for label in [
                f"student_strict/s{seed}",
                *(f"route13/{route}_s{seed}" for route in ROUTES),
            ]:
                cfg = configs[label + ".json"]
                model = STUDY / (label + ".pt")
                weights = model.read_bytes()
                if sha256(weights).hexdigest() != cfg["checkpoint_sha256"]:
                    raise ValueError(f"Checkpoint mismatch {model}")
                add(model.as_posix(), weights)
                add(
                    model.with_suffix(".json").as_posix(),
                    json.dumps(cfg, indent=2).encode(),
                )
        z.writestr(
            "SHA256SUMS", "".join(f"{v}  {p}\n" for p, v in sorted(manifest.items()))
        )
    with ZipFile(tmp) as z:
        bad = z.testzip()
        if bad is not None:
            raise ValueError(f"Bad member {bad}")
    tmp.replace(out)
    sha = sha256(out.read_bytes()).hexdigest()
    out.with_suffix(".zip.sha256").write_text(f"{sha}  {out.name}\n")
    print(f"Packed {len(manifest)} files, {out.stat().st_size} bytes, SHA256 {sha}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=STUDY / "publication_kit.zip")
    build(parser.parse_args().out)
