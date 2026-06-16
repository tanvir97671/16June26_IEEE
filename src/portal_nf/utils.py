from __future__ import annotations

import hashlib
import os
import random
from pathlib import Path
from typing import Iterable

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def stable_bucket(value: str, cardinality: int, namespace: str) -> int:
    try:
        numeric = int(float(value))
        return numeric % cardinality
    except (TypeError, ValueError, OverflowError):
        payload = f"{namespace}:{value}".encode("utf-8", errors="replace")
        digest = hashlib.blake2b(payload, digest_size=8).digest()
        return int.from_bytes(digest, "little") % cardinality


def newest_checkpoint(paths: Iterable[Path]) -> Path | None:
    candidates = [path for path in paths if path.exists()]
    return max(candidates, key=lambda path: path.stat().st_mtime) if candidates else None


def atomic_text(path: str | Path, text: str) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    os.replace(temporary, output)

