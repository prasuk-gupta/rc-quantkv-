"""Console + file logging and a small JSONL results writer."""

from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from typing import Any

_FMT = "%(asctime)s | %(levelname)-7s | %(name)-24s | %(message)s"
_DATEFMT = "%H:%M:%S"


def get_logger(
    name: str = "rc_quantkv",
    level: int = logging.INFO,
    log_file: str | None = None,
) -> logging.Logger:
    """Return a configured logger. Idempotent -- repeat calls add no handlers."""
    logger = logging.getLogger(name)
    if logger.handlers:
        return logger

    logger.setLevel(level)
    logger.propagate = False

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(logging.Formatter(_FMT, datefmt=_DATEFMT))
    logger.addHandler(stream)

    if log_file:
        os.makedirs(os.path.dirname(log_file) or ".", exist_ok=True)
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(logging.Formatter(_FMT, datefmt=_DATEFMT))
        logger.addHandler(fh)

    return logger


class ResultsWriter:
    """Append-only JSONL sink for benchmark rows.

    One row per (method, budget, context_length) cell. Append-only on purpose:
    a crashed sweep keeps every result it already produced.
    """

    def __init__(self, path: str, run_metadata: dict[str, Any] | None = None):
        self.path = path
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        self._meta = run_metadata or {}
        self._n = 0

    def write(self, row: dict[str, Any]) -> None:
        payload = dict(row)
        payload.setdefault("timestamp", datetime.now(timezone.utc).isoformat())
        if self._meta:
            payload.setdefault("run", self._meta)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(payload, default=str) + "\n")
        self._n += 1

    @property
    def n_rows(self) -> int:
        return self._n

    @staticmethod
    def read(path: str) -> list[dict[str, Any]]:
        rows = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
