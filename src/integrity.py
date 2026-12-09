"""Streaming file integrity checks."""
import hashlib
from pathlib import Path

def file_sha256(file_path, chunk_size=8 * 1024 * 1024):
    """Return the SHA-256 digest without loading the complete file into memory."""
    path = Path(file_path)
    if not path.is_file():
        raise FileNotFoundError(path)
    if chunk_size <= 0:
        raise ValueError("Chunk size must be positive.")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()
