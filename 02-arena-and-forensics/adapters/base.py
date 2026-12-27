"""Base interface and deterministic hashing helpers for Arena Evaluation Adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
import hashlib
from pathlib import Path
from typing import Any

from engine.archive import EvolutionaryArchive


def sha256_file(path: str | Path) -> str:
    p = Path(path)
    if not p.exists() or not p.is_file():
        return ""
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class AdapterSyncReport:
    arena_id: str
    candidates_ingested: int
    matches_ingested: int
    bandit_events_ingested: int
    champion_name: str | None = None
    champion_model: str | None = None
    champion_fitness: float | None = None
    notes: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)


class BaseArenaAdapter(ABC):
    arena_id: str

    def __init__(self, blitz_root: str | Path = r"D:\tri-model-blitz") -> None:
        self.blitz_root = Path(blitz_root)

    @abstractmethod
    def sync(self, archive: EvolutionaryArchive) -> AdapterSyncReport:
        """Ingest verified artifacts, compute pairwise matches, and update archive."""
