"""File-side of the model registry: install a trained model folder as a new version.

Layout on disk:
    DATA_DIR/models/mobile/v3/model.json, group1-shard*.bin, metadata.json, metrics.json
    DATA_DIR/models/server/v2/model.keras, metadata.json, metrics.json

Standard library only (testable without TensorFlow).
"""
from __future__ import annotations

import json
import os
import shutil
import zipfile
from pathlib import Path
from typing import BinaryIO, Union

from .db import Database

REQUIRED_FILE = {"mobile": "model.json", "server": "model.keras"}
KINDS = tuple(REQUIRED_FILE)


def safe_extract_zip(src: Union[str, Path, BinaryIO], dest: Path, max_total_mb: float = 300) -> None:
    """Extract a zip, refusing path traversal ("zip slip") and zip bombs."""
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(src) as z:
        total = 0
        for info in z.infolist():
            target = (dest / info.filename).resolve()
            if target != dest and not str(target).startswith(str(dest) + os.sep):
                raise ValueError(f"Unsafe path in zip: {info.filename}")
            total += info.file_size
            if total > max_total_mb * 1024 * 1024:
                raise ValueError("Zip too large")
        z.extractall(dest)
    # If everything was wrapped in a single folder, flatten it.
    entries = [p for p in dest.iterdir() if p.name != "__MACOSX"]
    if len(entries) == 1 and entries[0].is_dir():
        inner = entries[0]
        for p in inner.iterdir():
            shutil.move(str(p), dest / p.name)
        inner.rmdir()
    shutil.rmtree(dest / "__MACOSX", ignore_errors=True)


def _read_json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def install_model_dir(src_dir: Path, kind: str, db: Database, models_dir: Path,
                      activate: bool = True, move: bool = False) -> dict:
    """Copy a trained model folder into the registry as the next version and register it."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    src_dir = Path(src_dir)
    if not (src_dir / REQUIRED_FILE[kind]).exists():
        raise ValueError(f"{kind} model folder must contain {REQUIRED_FILE[kind]}")

    version = db.next_model_version(kind)
    rel = f"{kind}/v{version}"
    dest = models_dir / rel
    if dest.exists():
        shutil.rmtree(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    (shutil.move if move else shutil.copytree)(str(src_dir), str(dest))

    metadata = _read_json(dest / "metadata.json")
    metrics = _read_json(dest / "metrics.json")
    metadata["version"] = version
    (dest / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    db.register_model(kind, version, rel, metrics, metadata, activate=activate)
    return {"kind": kind, "version": version, "path": rel, "metrics": metrics, "active": activate}
