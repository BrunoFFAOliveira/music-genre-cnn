"""Persistent experiment metadata and artifact integrity."""
import json
import os
from pathlib import Path
from datetime import datetime, timezone
from .integrity import file_sha256
from .data_loader import load_json
def save_json(data, path):
    """Atomically serialize JSON-compatible data."""
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, allow_nan=False, ensure_ascii=False)
    os.replace(temporary, path)

def utc_stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")

def make_attempt(parent):
    path = parent / f"attempt_{utc_stamp()}"
    path.mkdir(parents=True, exist_ok=False)
    return path

def verified_fold(parent):
    marker = parent / "completed.json"
    if not marker.is_file():
        return None
    summary = load_json(marker)
    attempt = parent / summary["attempt"]
    for name, digest in summary["fingerprints"].items():
        if file_sha256(attempt / name) != digest:
            raise RuntimeError(f"Invalid completed-fold artifact: {attempt / name}")
    return summary
