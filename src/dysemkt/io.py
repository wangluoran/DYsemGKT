from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np


def to_seconds(timestamps) -> np.ndarray:
    """Normalise epoch timestamps to seconds.

    Some datasets (e.g. XES3G5M) store timestamps in milliseconds, which makes
    any second-based time encoding meaningless. Values beyond ~1e11 (which
    corresponds to the year 5138 in seconds) are treated as milliseconds.
    """
    values = np.asarray(timestamps)
    if values.size and float(np.nanmax(values)) > 1e11:
        return values.astype(np.float64) / 1000.0
    return values.astype(np.float64)


def read_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()

