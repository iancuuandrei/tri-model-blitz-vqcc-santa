"""MAP-Elites Quality-Diversity Grid & ShinkaEvolve Structural Novelty Filter.

Maintains a 2D behavioral-descriptor archive per arena so structurally diverse
elites (e.g., low-qubit vs low-Toffoli quantum circuits, fast-decode vs high-ratio
codecs, family-specialist calculator solvers) survive alongside the global champion.
"""

from __future__ import annotations

import ast
from collections import Counter
from dataclasses import dataclass, field
import math
from pathlib import Path
import random
import re
from typing import Any, Sequence

from .archive import CandidateRecord


@dataclass(frozen=True)
class AxisSpec:
    """Descriptor axis definition for MAP-Elites binning."""

    name: str
    label: str
    kind: str  # "numeric" or "categorical"
    bins: tuple[Any, ...]  # numeric: bin boundaries (len = n_bins - 1); categorical: category names
    labels: tuple[str, ...]

    @property
    def size(self) -> int:
        return len(self.labels)

    def bin_index(self, value: Any) -> int:
        if self.kind == "categorical":
            s = str(value).strip().lower()
            for idx, cat in enumerate(self.bins):
                if s == str(cat).strip().lower():
                    return idx
            return len(self.labels) - 1
        # Numeric axis: bins are strictly increasing split points
        try:
            x = float(value)
        except (TypeError, ValueError):
            return 0
        for idx, edge in enumerate(self.bins):
            if x <= float(edge):
                return idx
        return len(self.labels) - 1


@dataclass
class GridConfig:
    arena_id: str
    direction: str  # "minimize" or "maximize"
    x_axis: AxisSpec
    y_axis: AxisSpec
    baseline_scale: float = 1.0


DEFAULT_ARENA_GRIDS: dict[str, GridConfig] = {
    "codec_avx512": GridConfig(
        arena_id="codec_avx512",
        direction="maximize",
        x_axis=AxisSpec(
            name="ratio",
            label="Compression Ratio",
            kind="numeric",
            bins=(2.0, 2.5, 3.2, 3.8),
            labels=("<2.0x", "2.0-2.5x", "2.5-3.2x", "3.2-3.8x", ">=3.8x"),
        ),
        y_axis=AxisSpec(
            name="decode_mbps",
            label="Decode Speed (MB/s)",
            kind="numeric",
            bins=(1.0, 1000.0, 2500.0, 4500.0),
            labels=("Formal Spec", "<1 GB/s", "1.0-2.5 GB/s", "2.5-4.5 GB/s", ">=4.5 GB/s"),
        ),
        baseline_scale=15.0,
    ),
    "vqcc_invsqrt": GridConfig(
        arena_id="vqcc_invsqrt",
        direction="minimize",
        x_axis=AxisSpec(
            name="qubit_bin",
            label="Peak Qubits (Q_peak)",
            kind="numeric",
            bins=(115.0, 140.0, 180.0, 240.0),
            labels=("<=115 Q", "116-140 Q", "141-180 Q", "181-240 Q", ">240 Q"),
        ),
        y_axis=AxisSpec(
            name="toffoli_bin",
            label="Toffoli Count (N_Toffoli)",
            kind="numeric",
            bins=(1600.0, 2600.0, 4500.0, 7000.0),
            labels=("<=1.6k", "1.6-2.6k", "2.6-4.5k", "4.5-7.0k", ">7.0k"),
        ),
        baseline_scale=2076774.0,
    ),
    "santa_2026": GridConfig(
        arena_id="santa_2026",
        direction="minimize",
        x_axis=AxisSpec(
            name="puzzle_family",
            label="Puzzle Family",
            kind="categorical",
            bins=("powers", "tight", "sequence", "shared", "products", "random"),
            labels=("Powers", "Tight", "Sequence", "Shared", "Products", "Random"),
        ),
        y_axis=AxisSpec(
            name="ops_per_target",
            label="Ops / Target",
            kind="numeric",
            bins=(3.0, 5.0, 8.0, 15.0),
            labels=("<=3.0", "3.0-5.0", "5.0-8.0", "8.0-15.0", ">15.0"),
        ),
        baseline_scale=20000.0,
    ),
    "symplectic_integrator": GridConfig(
        arena_id="symplectic_integrator",
        direction="minimize",
        x_axis=AxisSpec(
            name="order_bin",
            label="Integrator Order",
            kind="numeric",
            bins=(2.0, 4.0, 6.0, 8.0),
            labels=("<=2", "3-4", "5-6", "7-8", ">8"),
        ),
        y_axis=AxisSpec(
            name="stages_bin",
            label="Force Evaluations / Step",
            kind="numeric",
            bins=(4.0, 8.0, 16.0, 32.0),
            labels=("<=4", "5-8", "9-16", "17-32", ">32"),
        ),
        baseline_scale=1e-6,
    ),
    "autocorrelation_ineq": GridConfig(
        arena_id="autocorrelation_ineq",
        direction="minimize",
        x_axis=AxisSpec(
            name="support_dim_bin",
            label="Step Function Dimension",
            kind="numeric",
            bins=(50.0, 200.0, 1000.0, 5000.0),
            labels=("<=50", "51-200", "201-1k", "1k-5k", ">5k"),
        ),
        y_axis=AxisSpec(
            name="sparsity_bin",
            label="Active Support Fraction",
            kind="numeric",
            bins=(0.25, 0.5, 0.75, 0.9),
            labels=("<=25%", "25-50%", "50-75%", "75-90%", ">90%"),
        ),
        baseline_scale=1.505,
    ),
}


def build_grid_for_arena(
    arena_id: str,
    direction: str | None = None,
    candidates: Sequence[CandidateRecord] = (),
) -> "MAPElitesGrid":
    if arena_id in DEFAULT_ARENA_GRIDS:
        cfg = DEFAULT_ARENA_GRIDS[arena_id]
        if direction and direction != cfg.direction:
            cfg = GridConfig(
                arena_id=arena_id,
                direction=direction,
                x_axis=cfg.x_axis,
                y_axis=cfg.y_axis,
                baseline_scale=cfg.baseline_scale,
            )
    else:
        cfg = GridConfig(
            arena_id=arena_id,
            direction=direction or "minimize",
            x_axis=AxisSpec("x_desc", "Descriptor X", "numeric", (0.25, 0.5, 0.75), ("Q1", "Q2", "Q3", "Q4")),
            y_axis=AxisSpec("y_desc", "Descriptor Y", "numeric", (0.25, 0.5, 0.75), ("Q1", "Q2", "Q3", "Q4")),
            baseline_scale=1.0,
        )
    grid = MAPElitesGrid(cfg)
    for c in candidates:
        if c.verified:
            grid.insert(c)
    return grid


@dataclass
class MAPElitesGrid:
    """2D Quality-Diversity archive preserving best elite per behavioral cell."""

    config: GridConfig
    cells: dict[tuple[int, int], CandidateRecord] = field(default_factory=dict)
    history: list[CandidateRecord] = field(default_factory=list)

    def _is_better(self, new_fitness: float, old_fitness: float) -> bool:
        if self.config.direction == "minimize":
            return new_fitness < old_fitness
        return new_fitness > old_fitness

    def cell_for(self, candidate: CandidateRecord) -> tuple[int, int]:
        x_val = candidate.descriptors.get(self.config.x_axis.name, 0.0)
        y_val = candidate.descriptors.get(self.config.y_axis.name, 0.0)
        return (self.config.x_axis.bin_index(x_val), self.config.y_axis.bin_index(y_val))

    def insert(self, candidate: CandidateRecord) -> tuple[bool, tuple[int, int], str | None]:
        """Attempt to insert a verified candidate into its behavioral cell."""
        key = self.cell_for(candidate)
        self.history.append(candidate)
        existing = self.cells.get(key)
        if existing is None:
            self.cells[key] = candidate
            return True, key, None
        if self._is_better(candidate.fitness, existing.fitness):
            self.cells[key] = candidate
            return True, key, existing.candidate_id
        return False, key, None

    @property
    def total_cells(self) -> int:
        return self.config.x_axis.size * self.config.y_axis.size

    @property
    def occupied_cells(self) -> int:
        return len(self.cells)

    @property
    def coverage(self) -> float:
        return self.occupied_cells / max(self.total_cells, 1)

    def normalized_quality(self, fitness: float) -> float:
        scale = max(abs(self.config.baseline_scale), 1e-9)
        if self.config.direction == "minimize":
            # Higher quality when fitness << baseline_scale; bounded cleanly
            return scale / (max(fitness, 1e-9) + 0.05 * scale)
        return max(fitness, 0.0) / scale

    @property
    def qd_score(self) -> float:
        return sum(self.normalized_quality(c.fitness) for c in self.cells.values())

    def global_champion(self, exclude_baselines: bool = False) -> CandidateRecord | None:
        pool = list(self.cells.values())
        if exclude_baselines:
            non_base = [c for c in pool if c.island != "island_baseline"]
            if non_base:
                pool = non_base
        if not pool:
            return None
        reverse = self.config.direction == "maximize"
        return sorted(pool, key=lambda c: c.fitness, reverse=reverse)[0]

    def island_champions(self) -> dict[str, CandidateRecord]:
        by_island: dict[str, list[CandidateRecord]] = {}
        for c in self.history:
            if c.verified:
                by_island.setdefault(c.island, []).append(c)
        reverse = self.config.direction == "maximize"
        return {
            island: sorted(items, key=lambda c: c.fitness, reverse=reverse)[0]
            for island, items in by_island.items()
        }

    def sample_migrant(
        self,
        exclude_island: str,
        rng: random.Random | None = None,
    ) -> CandidateRecord | None:
        """Select a strong diverse elite from a rival island for cross-pollination."""
        rng = rng or random.Random(42)
        rivals = [
            c for c in self.cells.values()
            if c.island != exclude_island and c.island != "island_baseline"
        ]
        if not rivals:
            rivals = [c for c in self.history if c.island != exclude_island and c.island != "island_baseline"]
        if not rivals:
            return None
        reverse = self.config.direction == "maximize"
        ranked = sorted(rivals, key=lambda c: c.fitness, reverse=reverse)
        # Rank-weighted sampling biased toward top-3 rival elites
        top = ranked[: min(3, len(ranked))]
        weights = [1.0 / (i + 1) for i in range(len(top))]
        return rng.choices(top, weights=weights, k=1)[0]

    def to_matrix(self) -> dict[str, Any]:
        """Serialize grid as 2D matrix [y][x] for JSON snapshots & HTML dashboards."""
        nx = self.config.x_axis.size
        ny = self.config.y_axis.size
        matrix: list[list[dict[str, Any] | None]] = [[None for _ in range(nx)] for _ in range(ny)]
        for (ix, iy), cand in self.cells.items():
            matrix[iy][ix] = {
                "candidate_id": cand.candidate_id,
                "name": cand.name,
                "model_id": cand.model_id,
                "sub_model": cand.sub_model,
                "island": cand.island,
                "generation": cand.generation,
                "fitness": cand.fitness,
                "novelty_score": cand.novelty_score,
                "descriptors": cand.descriptors,
                "secondary_metrics": cand.secondary_metrics,
                "strategy_tags": cand.strategy_tags,
            }
        return {
            "arena_id": self.config.arena_id,
            "direction": self.config.direction,
            "x_axis": {
                "name": self.config.x_axis.name,
                "label": self.config.x_axis.label,
                "labels": list(self.config.x_axis.labels),
            },
            "y_axis": {
                "name": self.config.y_axis.name,
                "label": self.config.y_axis.label,
                "labels": list(self.config.y_axis.labels),
            },
            "occupied_cells": self.occupied_cells,
            "total_cells": self.total_cells,
            "coverage": round(self.coverage, 4),
            "qd_score": round(self.qd_score, 4),
            "matrix": matrix,
        }


# ==============================================================================
# ShinkaEvolve-inspired Structural / AST / Feature Novelty Filter
# ==============================================================================

_TOKEN_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*|[0-9]+(?:\.[0-9]+)?|[+\-*/=<>!&|^~%]+")


class NoveltyFilter:
    """Lightweight structural/AST/feature novelty scorer to flag duplicate mutations."""

    def __init__(self, duplicate_threshold: float = 0.08) -> None:
        self.duplicate_threshold = duplicate_threshold
        self._vectors: list[tuple[str, str, Counter[str]]] = []  # (candidate_id, sha256, features)

    @staticmethod
    def extract_python_ast_features(source: str) -> Counter[str]:
        feats: Counter[str] = Counter()
        try:
            tree = ast.parse(source)
        except SyntaxError:
            return NoveltyFilter.extract_token_features(source)
        skip = {"Load", "Store", "Del", "Module", "arguments", "arg", "Name", "Constant"}
        for node in ast.walk(tree):
            tname = type(node).__name__
            if tname not in skip:
                feats[f"ast:{tname}"] += 1
            if isinstance(node, ast.FunctionDef):
                feats[f"fn_args:{len(node.args.args)}"] += 1
            elif isinstance(node, ast.BinOp):
                feats[f"binop:{type(node.op).__name__}"] += 1
            elif isinstance(node, ast.Compare):
                for op in node.ops:
                    feats[f"cmp:{type(op).__name__}"] += 1
            for child in ast.iter_child_nodes(node):
                cname = type(child).__name__
                if tname not in skip and cname not in skip:
                    feats[f"edge:{tname}->{cname}"] += 1
        return feats

    @staticmethod
    def extract_token_features(text: str, max_tokens: int = 4000) -> Counter[str]:
        feats: Counter[str] = Counter()
        tokens = _TOKEN_RE.findall(text)[:max_tokens]
        # Normalize long numeric literals to shape buckets so structure dominates over constants
        norm: list[str] = []
        for tok in tokens:
            if tok[0].isdigit():
                norm.append(f"NUM{min(len(tok), 6)}")
            else:
                norm.append(tok.lower())
        for tok in norm:
            feats[f"tok:{tok}"] += 1
        for a, b, c in zip(norm, norm[1:], norm[2:]):
            feats[f"tri:{a}_{b}_{c}"] += 1
        return feats

    def extract_candidate_features(
        self,
        candidate: CandidateRecord,
        inline_code: str | None = None,
    ) -> Counter[str]:
        feats: Counter[str] = Counter()

        # 1. Code or artifact structural features
        code_text = inline_code
        if code_text is None and candidate.code_path:
            p = Path(candidate.code_path)
            if p.exists() and p.is_file():
                try:
                    raw = p.read_bytes()[:65536]
                    code_text = raw.decode("utf-8", errors="ignore")
                except OSError:
                    code_text = None

        if code_text:
            if candidate.code_path.endswith(".py"):
                feats.update(self.extract_python_ast_features(code_text))
            else:
                feats.update(self.extract_token_features(code_text))

        # 2. Algorithmic & behavioral signature features
        for tag in candidate.strategy_tags:
            feats[f"tag:{tag.lower()}"] += 3
        for insp in candidate.cross_domain_inspirations:
            feats[f"insp:{insp.lower()}"] += 2
        for k, v in candidate.descriptors.items():
            if isinstance(v, (int, float)):
                bucket = round(math.log10(abs(v) + 1.0), 1)
                feats[f"desc:{k}:{bucket}"] += 2
            else:
                feats[f"desc:{k}:{str(v).lower()}"] += 2
        if candidate.diff_summary:
            for tok in _TOKEN_RE.findall(candidate.diff_summary.lower())[:200]:
                if len(tok) >= 3:
                    feats[f"diff:{tok}"] += 1

        if not feats:
            feats[f"name:{candidate.name.lower()}"] = 1
        return feats

    @staticmethod
    def cosine_similarity(a: Counter[str], b: Counter[str]) -> float:
        if not a or not b:
            return 0.0
        # Iterate over smaller counter for speed
        if len(a) > len(b):
            a, b = b, a
        dot = sum(val * b.get(k, 0) for k, val in a.items())
        if dot == 0:
            return 0.0
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / (na * nb)

    def score_and_register(
        self,
        candidate: CandidateRecord,
        inline_code: str | None = None,
    ) -> tuple[float, bool]:
        """Compute novelty in [0, 1] relative to registered archive and register candidate."""
        feats = self.extract_candidate_features(candidate, inline_code=inline_code)
        if not self._vectors:
            self._vectors.append((candidate.candidate_id, candidate.artifact_sha256, feats))
            return 1.0, False

        max_sim = 0.0
        exact_hash_dup = False
        for cid, sha, prev_feats in self._vectors:
            if cid == candidate.candidate_id:
                continue
            if candidate.artifact_sha256 and sha and candidate.artifact_sha256 == sha:
                exact_hash_dup = True
                max_sim = 1.0
                break
            sim = self.cosine_similarity(feats, prev_feats)
            if sim > max_sim:
                max_sim = sim

        novelty = max(0.0, min(1.0, 1.0 - max_sim))
        is_dup = exact_hash_dup or (novelty < self.duplicate_threshold)
        self._vectors.append((candidate.candidate_id, candidate.artifact_sha256, feats))
        return round(novelty, 4), is_dup
