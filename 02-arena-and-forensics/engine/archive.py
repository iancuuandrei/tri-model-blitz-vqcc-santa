"""Persistent Evolutionary Archive backed by SQLite + JSON snapshots.

Implements multi-arena, multi-island lineage tracking (AlphaEvolve + ShinkaEvolve)
with deterministic SHA-256 provenance, pairwise verified match storage, bandit
reward logging, and full JSON snapshot import/export.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterable, Sequence


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def stable_id(*parts: Any) -> str:
    h = hashlib.sha256()
    for p in parts:
        h.update(str(p).encode("utf-8"))
        h.update(b"\x1f")
    return h.hexdigest()[:20]


@dataclass
class ArenaSpec:
    arena_id: str
    title: str
    domain: str
    objective_name: str
    direction: str  # "minimize" or "maximize"
    referee_spec: dict[str, Any] = field(default_factory=dict)
    descriptor_config: dict[str, Any] = field(default_factory=dict)
    baseline_score: float | None = None
    sota_score: float | None = None
    created_utc: str = field(default_factory=utc_now_iso)
    updated_utc: str = field(default_factory=utc_now_iso)

    def __post_init__(self) -> None:
        if self.direction not in ("minimize", "maximize"):
            raise ValueError(f"direction must be 'minimize' or 'maximize', got {self.direction!r}")


@dataclass
class CandidateRecord:
    candidate_id: str
    arena_id: str
    name: str
    generation: int
    island: str
    model_id: str
    fitness: float
    sub_model: str = ""
    parent_ids: list[str] = field(default_factory=list)
    secondary_metrics: dict[str, Any] = field(default_factory=dict)
    descriptors: dict[str, Any] = field(default_factory=dict)
    verified: bool = True
    verification_stage: str = "verified"
    strategy_tags: list[str] = field(default_factory=list)
    cross_domain_inspirations: list[str] = field(default_factory=list)
    code_path: str = ""
    artifact_sha256: str = ""
    diff_summary: str = ""
    novelty_score: float = 1.0
    is_duplicate: bool = False
    marginal_gain: float = 0.0
    created_utc: str = field(default_factory=utc_now_iso)


@dataclass
class MatchRecord:
    match_id: str
    arena_id: str
    instance_id: str
    match_type: str
    player_a: str
    player_b: str
    outcome: float  # 1.0 = A wins, 0.5 = draw, 0.0 = B wins
    score_a: float | None = None
    score_b: float | None = None
    weight: float = 1.0
    generation: int = 0
    candidate_a_id: str = ""
    candidate_b_id: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    created_utc: str = field(default_factory=utc_now_iso)


@dataclass
class BanditEvent:
    event_id: str
    arena_id: str
    generation: int
    arm_type: str  # "model" or "hypothesis_family"
    arm_name: str
    reward: float
    candidate_id: str = ""
    notes: str = ""
    created_utc: str = field(default_factory=utc_now_iso)


@dataclass
class GenerationSnapshot:
    snapshot_id: str
    arena_id: str
    generation: int
    best_fitness: float
    champion_id: str
    champion_model: str
    qd_score: float = 0.0
    coverage: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)
    created_utc: str = field(default_factory=utc_now_iso)


DEFAULT_ARENAS: list[ArenaSpec] = [
    ArenaSpec(
        arena_id="codec_avx512",
        title="Lean 4 Verified AVX-512 Lossless Codec",
        domain="systems_compression",
        objective_name="pareto_score",
        direction="maximize",
        referee_spec={
            "corpora": ["silesia", "holdout_sealed"],
            "baselines": ["misa77", "zstd", "lz4"],
            "formal_verifier": "Lean 4 zero-sorry decode_encode_roundtrip",
            "hardware_referee": "01-codec-lean4-avx512/bench/run_baselines.py (CPU-pinned Zen 5)",
            "anti_hack": [
                "No custom axioms, sorryAx, Lean.ofReduceBool, or Lean.trustCompiler.",
                "Sealed holdout corpus is strictly read-only; no corpus-specific dictionary hardcoding.",
                "Bit-exact SHA-256 roundtrip required on every file before timing counts.",
            ],
        },
        baseline_score=14.1,
        sota_score=19.8,
    ),
    ArenaSpec(
        arena_id="vqcc_invsqrt",
        title="Google Quantum VQCC Inverse Square Root",
        domain="quantum_compilation",
        objective_name="C_fusion",
        direction="minimize",
        referee_spec={
            "target": "exp(2*pi*i / sqrt(x))",
            "rel_tol": 2.0**-24,
            "formula": "C_fusion = Q_peak * (N_Toffoli + 0.25 * (N_T_direct + N_T_synth))",
            "verifier": "04-google-quantum-vqcc/neon_research_and_verifier/independent_verifier.py",
            "anti_hack": [
                "Zero-trust independent replay required: input register restored and all ancillas clean.",
                "All non-Clifford Rz rotations priced via Ross-Selinger synthesis epsilon budget.",
                "No metadata tampering or hidden unpriced phase gates.",
            ],
        },
        baseline_score=2076774.0,
        sota_score=1819124.0,
    ),
    ArenaSpec(
        arena_id="santa_2026",
        title="Santa 2026 Elf Calculator (200 Puzzles)",
        domain="combinatorial_synthesis",
        objective_name="total_ops",
        direction="minimize",
        referee_spec={
            "dataset": "03-santa-2026-elf-calc/data/synthetic_practice_200.csv",
            "verifier": "Independent integer replay checking value_limit, register bounds, exact targets",
            "anti_hack": [
                "All 200 puzzles must pass independent replay with zero overflow or divide-by-zero.",
                "Register index bounds and initial register state strictly enforced.",
            ],
        },
        baseline_score=197022.0,
        sota_score=13906.0,
    ),
    ArenaSpec(
        arena_id="symplectic_integrator",
        title="Frontier Science: High-Order Symplectic Integrator",
        domain="frontier_science",
        objective_name="energy_drift_per_eval",
        direction="minimize",
        referee_spec={
            "verifier": "Long-horizon Hamiltonian Kepler + Henon-Heiles conservation harness",
            "anti_hack": [
                "Exact symplecticity Jacobian check det(J^T Omega J - Omega) < 1e-13.",
                "Evaluated on held-out eccentricities and chaotic trajectories.",
            ],
        },
        baseline_score=1.0e-6,
        sota_score=1.0e-9,
    ),
    ArenaSpec(
        arena_id="autocorrelation_ineq",
        title="Frontier Science: Autoconvolution / Autocorrelation Inequality",
        domain="frontier_science",
        objective_name="autoconvolution_bound",
        direction="minimize",
        referee_spec={
            "verifier": "Exact rational/interval-arithmetic step-function bound verifier",
            "anti_hack": [
                "Certificate verified with exact rational arithmetic (no floating-point rounding drift).",
                "Non-negativity and normalization sum(f_i) = N strictly enforced.",
            ],
        },
        baseline_score=1.505,
        sota_score=1.5028,
    ),
]


SCHEMA_SQL = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS arenas (
    arena_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    domain TEXT NOT NULL,
    objective_name TEXT NOT NULL,
    direction TEXT NOT NULL,
    referee_spec TEXT NOT NULL DEFAULT '{}',
    descriptor_config TEXT NOT NULL DEFAULT '{}',
    baseline_score REAL,
    sota_score REAL,
    created_utc TEXT NOT NULL,
    updated_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS candidates (
    candidate_id TEXT PRIMARY KEY,
    arena_id TEXT NOT NULL REFERENCES arenas(arena_id) ON DELETE CASCADE,
    name TEXT NOT NULL,
    generation INTEGER NOT NULL DEFAULT 0,
    island TEXT NOT NULL,
    model_id TEXT NOT NULL,
    sub_model TEXT NOT NULL DEFAULT '',
    parent_ids TEXT NOT NULL DEFAULT '[]',
    fitness REAL NOT NULL,
    secondary_metrics TEXT NOT NULL DEFAULT '{}',
    descriptors TEXT NOT NULL DEFAULT '{}',
    verified INTEGER NOT NULL DEFAULT 1,
    verification_stage TEXT NOT NULL DEFAULT 'verified',
    strategy_tags TEXT NOT NULL DEFAULT '[]',
    cross_domain_inspirations TEXT NOT NULL DEFAULT '[]',
    code_path TEXT NOT NULL DEFAULT '',
    artifact_sha256 TEXT NOT NULL DEFAULT '',
    diff_summary TEXT NOT NULL DEFAULT '',
    novelty_score REAL NOT NULL DEFAULT 1.0,
    is_duplicate INTEGER NOT NULL DEFAULT 0,
    marginal_gain REAL NOT NULL DEFAULT 0.0,
    created_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_candidates_arena ON candidates(arena_id);
CREATE INDEX IF NOT EXISTS idx_candidates_island ON candidates(arena_id, island);
CREATE INDEX IF NOT EXISTS idx_candidates_model ON candidates(model_id);

CREATE TABLE IF NOT EXISTS matches (
    match_id TEXT PRIMARY KEY,
    arena_id TEXT NOT NULL REFERENCES arenas(arena_id) ON DELETE CASCADE,
    instance_id TEXT NOT NULL,
    match_type TEXT NOT NULL,
    player_a TEXT NOT NULL,
    player_b TEXT NOT NULL,
    score_a REAL,
    score_b REAL,
    outcome REAL NOT NULL,
    weight REAL NOT NULL DEFAULT 1.0,
    generation INTEGER NOT NULL DEFAULT 0,
    candidate_a_id TEXT NOT NULL DEFAULT '',
    candidate_b_id TEXT NOT NULL DEFAULT '',
    metadata TEXT NOT NULL DEFAULT '{}',
    created_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_matches_arena ON matches(arena_id);
CREATE INDEX IF NOT EXISTS idx_matches_players ON matches(player_a, player_b);

CREATE TABLE IF NOT EXISTS bandit_events (
    event_id TEXT PRIMARY KEY,
    arena_id TEXT NOT NULL REFERENCES arenas(arena_id) ON DELETE CASCADE,
    generation INTEGER NOT NULL DEFAULT 0,
    arm_type TEXT NOT NULL,
    arm_name TEXT NOT NULL,
    reward REAL NOT NULL,
    candidate_id TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    created_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_bandit_type ON bandit_events(arm_type, arm_name);

CREATE TABLE IF NOT EXISTS generation_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    arena_id TEXT NOT NULL REFERENCES arenas(arena_id) ON DELETE CASCADE,
    generation INTEGER NOT NULL,
    best_fitness REAL NOT NULL,
    champion_id TEXT NOT NULL,
    champion_model TEXT NOT NULL,
    qd_score REAL NOT NULL DEFAULT 0.0,
    coverage REAL NOT NULL DEFAULT 0.0,
    metadata TEXT NOT NULL DEFAULT '{}',
    created_utc TEXT NOT NULL
);
"""


class EvolutionaryArchive:
    """SQLite-backed evolutionary archive with JSON snapshot export/import."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path))
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "EvolutionaryArchive":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

    # ------------------------------------------------------------------ Arenas
    def register_default_arenas(self) -> None:
        for spec in DEFAULT_ARENAS:
            self.upsert_arena(spec)

    def upsert_arena(self, spec: ArenaSpec) -> None:
        now = utc_now_iso()
        self._conn.execute(
            """
            INSERT INTO arenas (
                arena_id, title, domain, objective_name, direction,
                referee_spec, descriptor_config, baseline_score, sota_score,
                created_utc, updated_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(arena_id) DO UPDATE SET
                title=excluded.title,
                domain=excluded.domain,
                objective_name=excluded.objective_name,
                direction=excluded.direction,
                referee_spec=excluded.referee_spec,
                descriptor_config=excluded.descriptor_config,
                baseline_score=excluded.baseline_score,
                sota_score=excluded.sota_score,
                updated_utc=excluded.updated_utc
            """,
            (
                spec.arena_id,
                spec.title,
                spec.domain,
                spec.objective_name,
                spec.direction,
                json.dumps(spec.referee_spec, sort_keys=True),
                json.dumps(spec.descriptor_config, sort_keys=True),
                spec.baseline_score,
                spec.sota_score,
                spec.created_utc,
                now,
            ),
        )
        self._conn.commit()

    def get_arena(self, arena_id: str) -> ArenaSpec | None:
        row = self._conn.execute(
            "SELECT * FROM arenas WHERE arena_id = ?", (arena_id,)
        ).fetchone()
        return self._row_to_arena(row) if row else None

    def list_arenas(self) -> list[ArenaSpec]:
        rows = self._conn.execute("SELECT * FROM arenas ORDER BY arena_id").fetchall()
        return [self._row_to_arena(r) for r in rows]

    @staticmethod
    def _row_to_arena(row: sqlite3.Row) -> ArenaSpec:
        return ArenaSpec(
            arena_id=row["arena_id"],
            title=row["title"],
            domain=row["domain"],
            objective_name=row["objective_name"],
            direction=row["direction"],
            referee_spec=json.loads(row["referee_spec"]),
            descriptor_config=json.loads(row["descriptor_config"]),
            baseline_score=row["baseline_score"],
            sota_score=row["sota_score"],
            created_utc=row["created_utc"],
            updated_utc=row["updated_utc"],
        )

    # -------------------------------------------------------------- Candidates
    def upsert_candidate(self, rec: CandidateRecord) -> None:
        self._conn.execute(
            """
            INSERT INTO candidates (
                candidate_id, arena_id, name, generation, island, model_id, sub_model,
                parent_ids, fitness, secondary_metrics, descriptors, verified,
                verification_stage, strategy_tags, cross_domain_inspirations,
                code_path, artifact_sha256, diff_summary, novelty_score,
                is_duplicate, marginal_gain, created_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(candidate_id) DO UPDATE SET
                name=excluded.name,
                generation=excluded.generation,
                island=excluded.island,
                model_id=excluded.model_id,
                sub_model=excluded.sub_model,
                parent_ids=excluded.parent_ids,
                fitness=excluded.fitness,
                secondary_metrics=excluded.secondary_metrics,
                descriptors=excluded.descriptors,
                verified=excluded.verified,
                verification_stage=excluded.verification_stage,
                strategy_tags=excluded.strategy_tags,
                cross_domain_inspirations=excluded.cross_domain_inspirations,
                code_path=excluded.code_path,
                artifact_sha256=excluded.artifact_sha256,
                diff_summary=excluded.diff_summary,
                novelty_score=excluded.novelty_score,
                is_duplicate=excluded.is_duplicate,
                marginal_gain=excluded.marginal_gain
            """,
            (
                rec.candidate_id,
                rec.arena_id,
                rec.name,
                rec.generation,
                rec.island,
                rec.model_id,
                rec.sub_model,
                json.dumps(rec.parent_ids),
                float(rec.fitness),
                json.dumps(rec.secondary_metrics, sort_keys=True),
                json.dumps(rec.descriptors, sort_keys=True),
                1 if rec.verified else 0,
                rec.verification_stage,
                json.dumps(rec.strategy_tags),
                json.dumps(rec.cross_domain_inspirations),
                rec.code_path,
                rec.artifact_sha256,
                rec.diff_summary,
                float(rec.novelty_score),
                1 if rec.is_duplicate else 0,
                float(rec.marginal_gain),
                rec.created_utc,
            ),
        )
        self._conn.commit()

    def upsert_candidates_bulk(self, recs: Iterable[CandidateRecord]) -> int:
        count = 0
        with self._conn:
            for rec in recs:
                self._conn.execute(
                    """
                    INSERT INTO candidates (
                        candidate_id, arena_id, name, generation, island, model_id, sub_model,
                        parent_ids, fitness, secondary_metrics, descriptors, verified,
                        verification_stage, strategy_tags, cross_domain_inspirations,
                        code_path, artifact_sha256, diff_summary, novelty_score,
                        is_duplicate, marginal_gain, created_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(candidate_id) DO UPDATE SET
                        name=excluded.name,
                        generation=excluded.generation,
                        island=excluded.island,
                        model_id=excluded.model_id,
                        sub_model=excluded.sub_model,
                        parent_ids=excluded.parent_ids,
                        fitness=excluded.fitness,
                        secondary_metrics=excluded.secondary_metrics,
                        descriptors=excluded.descriptors,
                        verified=excluded.verified,
                        verification_stage=excluded.verification_stage,
                        strategy_tags=excluded.strategy_tags,
                        cross_domain_inspirations=excluded.cross_domain_inspirations,
                        code_path=excluded.code_path,
                        artifact_sha256=excluded.artifact_sha256,
                        diff_summary=excluded.diff_summary,
                        novelty_score=excluded.novelty_score,
                        is_duplicate=excluded.is_duplicate,
                        marginal_gain=excluded.marginal_gain
                    """,
                    (
                        rec.candidate_id,
                        rec.arena_id,
                        rec.name,
                        rec.generation,
                        rec.island,
                        rec.model_id,
                        rec.sub_model,
                        json.dumps(rec.parent_ids),
                        float(rec.fitness),
                        json.dumps(rec.secondary_metrics, sort_keys=True),
                        json.dumps(rec.descriptors, sort_keys=True),
                        1 if rec.verified else 0,
                        rec.verification_stage,
                        json.dumps(rec.strategy_tags),
                        json.dumps(rec.cross_domain_inspirations),
                        rec.code_path,
                        rec.artifact_sha256,
                        rec.diff_summary,
                        float(rec.novelty_score),
                        1 if rec.is_duplicate else 0,
                        float(rec.marginal_gain),
                        rec.created_utc,
                    ),
                )
                count += 1
        return count

    def list_candidates(
        self,
        arena_id: str | None = None,
        island: str | None = None,
        verified_only: bool = False,
    ) -> list[CandidateRecord]:
        clauses: list[str] = []
        params: list[Any] = []
        if arena_id is not None:
            clauses.append("arena_id = ?")
            params.append(arena_id)
        if island is not None:
            clauses.append("island = ?")
            params.append(island)
        if verified_only:
            clauses.append("verified = 1")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM candidates {where} ORDER BY generation ASC, candidate_id ASC",
            params,
        ).fetchall()
        return [self._row_to_candidate(r) for r in rows]

    def get_candidate(self, candidate_id: str) -> CandidateRecord | None:
        row = self._conn.execute(
            "SELECT * FROM candidates WHERE candidate_id = ?", (candidate_id,)
        ).fetchone()
        return self._row_to_candidate(row) if row else None

    def get_arena_champion(
        self,
        arena_id: str,
        island: str | None = None,
        verified_only: bool = True,
        exclude_baselines: bool = False,
    ) -> CandidateRecord | None:
        arena = self.get_arena(arena_id)
        if arena is None:
            return None
        cands = self.list_candidates(arena_id=arena_id, island=island, verified_only=verified_only)
        if exclude_baselines:
            cands = [c for c in cands if c.island != "island_baseline"]
        # Prefer primary/full-benchmark entries over per-slice/sub-family records when tagged
        primary = [c for c in cands if not c.secondary_metrics.get("is_slice_record", False)]
        pool = primary if primary else cands
        if not pool:
            return None
        reverse = arena.direction == "maximize"
        return sorted(pool, key=lambda c: c.fitness, reverse=reverse)[0]

    @staticmethod
    def _row_to_candidate(row: sqlite3.Row) -> CandidateRecord:
        return CandidateRecord(
            candidate_id=row["candidate_id"],
            arena_id=row["arena_id"],
            name=row["name"],
            generation=row["generation"],
            island=row["island"],
            model_id=row["model_id"],
            sub_model=row["sub_model"],
            parent_ids=json.loads(row["parent_ids"]),
            fitness=float(row["fitness"]),
            secondary_metrics=json.loads(row["secondary_metrics"]),
            descriptors=json.loads(row["descriptors"]),
            verified=bool(row["verified"]),
            verification_stage=row["verification_stage"],
            strategy_tags=json.loads(row["strategy_tags"]),
            cross_domain_inspirations=json.loads(row["cross_domain_inspirations"]),
            code_path=row["code_path"],
            artifact_sha256=row["artifact_sha256"],
            diff_summary=row["diff_summary"],
            novelty_score=float(row["novelty_score"]),
            is_duplicate=bool(row["is_duplicate"]),
            marginal_gain=float(row["marginal_gain"]),
            created_utc=row["created_utc"],
        )

    # ----------------------------------------------------------------- Matches
    def upsert_matches_bulk(self, matches: Iterable[MatchRecord]) -> int:
        count = 0
        with self._conn:
            for m in matches:
                self._conn.execute(
                    """
                    INSERT INTO matches (
                        match_id, arena_id, instance_id, match_type,
                        player_a, player_b, score_a, score_b, outcome, weight,
                        generation, candidate_a_id, candidate_b_id, metadata, created_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(match_id) DO UPDATE SET
                        score_a=excluded.score_a,
                        score_b=excluded.score_b,
                        outcome=excluded.outcome,
                        weight=excluded.weight,
                        generation=excluded.generation,
                        candidate_a_id=excluded.candidate_a_id,
                        candidate_b_id=excluded.candidate_b_id,
                        metadata=excluded.metadata
                    """,
                    (
                        m.match_id,
                        m.arena_id,
                        m.instance_id,
                        m.match_type,
                        m.player_a,
                        m.player_b,
                        m.score_a,
                        m.score_b,
                        float(m.outcome),
                        float(m.weight),
                        m.generation,
                        m.candidate_a_id,
                        m.candidate_b_id,
                        json.dumps(m.metadata, sort_keys=True),
                        m.created_utc,
                    ),
                )
                count += 1
        return count

    def list_matches(self, arena_id: str | None = None) -> list[MatchRecord]:
        if arena_id is not None:
            rows = self._conn.execute(
                "SELECT * FROM matches WHERE arena_id = ? ORDER BY match_id", (arena_id,)
            ).fetchall()
        else:
            rows = self._conn.execute("SELECT * FROM matches ORDER BY arena_id, match_id").fetchall()
        return [
            MatchRecord(
                match_id=r["match_id"],
                arena_id=r["arena_id"],
                instance_id=r["instance_id"],
                match_type=r["match_type"],
                player_a=r["player_a"],
                player_b=r["player_b"],
                score_a=r["score_a"],
                score_b=r["score_b"],
                outcome=float(r["outcome"]),
                weight=float(r["weight"]),
                generation=r["generation"],
                candidate_a_id=r["candidate_a_id"],
                candidate_b_id=r["candidate_b_id"],
                metadata=json.loads(r["metadata"]),
                created_utc=r["created_utc"],
            )
            for r in rows
        ]

    # ----------------------------------------------------------- Bandit Events
    def upsert_bandit_events_bulk(self, events: Iterable[BanditEvent]) -> int:
        count = 0
        with self._conn:
            for e in events:
                self._conn.execute(
                    """
                    INSERT INTO bandit_events (
                        event_id, arena_id, generation, arm_type, arm_name,
                        reward, candidate_id, notes, created_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(event_id) DO UPDATE SET
                        reward=excluded.reward,
                        notes=excluded.notes
                    """,
                    (
                        e.event_id,
                        e.arena_id,
                        e.generation,
                        e.arm_type,
                        e.arm_name,
                        float(e.reward),
                        e.candidate_id,
                        e.notes,
                        e.created_utc,
                    ),
                )
                count += 1
        return count

    def list_bandit_events(
        self,
        arm_type: str | None = None,
        arena_id: str | None = None,
    ) -> list[BanditEvent]:
        clauses: list[str] = []
        params: list[Any] = []
        if arm_type is not None:
            clauses.append("arm_type = ?")
            params.append(arm_type)
        if arena_id is not None:
            clauses.append("arena_id = ?")
            params.append(arena_id)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self._conn.execute(
            f"SELECT * FROM bandit_events {where} ORDER BY generation, event_id",
            params,
        ).fetchall()
        return [
            BanditEvent(
                event_id=r["event_id"],
                arena_id=r["arena_id"],
                generation=r["generation"],
                arm_type=r["arm_type"],
                arm_name=r["arm_name"],
                reward=float(r["reward"]),
                candidate_id=r["candidate_id"],
                notes=r["notes"],
                created_utc=r["created_utc"],
            )
            for r in rows
        ]

    # ---------------------------------------------------- Generation Snapshots
    def upsert_generation_snapshot(self, snap: GenerationSnapshot) -> None:
        self._conn.execute(
            """
            INSERT INTO generation_snapshots (
                snapshot_id, arena_id, generation, best_fitness,
                champion_id, champion_model, qd_score, coverage, metadata, created_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(snapshot_id) DO UPDATE SET
                best_fitness=excluded.best_fitness,
                champion_id=excluded.champion_id,
                champion_model=excluded.champion_model,
                qd_score=excluded.qd_score,
                coverage=excluded.coverage,
                metadata=excluded.metadata
            """,
            (
                snap.snapshot_id,
                snap.arena_id,
                snap.generation,
                float(snap.best_fitness),
                snap.champion_id,
                snap.champion_model,
                float(snap.qd_score),
                float(snap.coverage),
                json.dumps(snap.metadata, sort_keys=True),
                snap.created_utc,
            ),
        )
        self._conn.commit()

    def list_generation_snapshots(self, arena_id: str | None = None) -> list[GenerationSnapshot]:
        if arena_id is not None:
            rows = self._conn.execute(
                "SELECT * FROM generation_snapshots WHERE arena_id = ? ORDER BY generation",
                (arena_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM generation_snapshots ORDER BY arena_id, generation"
            ).fetchall()
        return [
            GenerationSnapshot(
                snapshot_id=r["snapshot_id"],
                arena_id=r["arena_id"],
                generation=r["generation"],
                best_fitness=float(r["best_fitness"]),
                champion_id=r["champion_id"],
                champion_model=r["champion_model"],
                qd_score=float(r["qd_score"]),
                coverage=float(r["coverage"]),
                metadata=json.loads(r["metadata"]),
                created_utc=r["created_utc"],
            )
            for r in rows
        ]

    # ----------------------------------------------------- Clear / Sync helper
    def clear_arena_data(self, arena_id: str) -> None:
        """Remove dynamic entries for an arena prior to a clean re-sync."""
        with self._conn:
            self._conn.execute("DELETE FROM matches WHERE arena_id = ?", (arena_id,))
            self._conn.execute("DELETE FROM bandit_events WHERE arena_id = ?", (arena_id,))
            self._conn.execute("DELETE FROM generation_snapshots WHERE arena_id = ?", (arena_id,))
            self._conn.execute("DELETE FROM candidates WHERE arena_id = ?", (arena_id,))

    # ----------------------------------------------------------- JSON Snapshot
    def export_json_snapshot(self, output_path: str | Path) -> Path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": "alphaevolve-arena-v1",
            "exported_utc": utc_now_iso(),
            "db_path": str(self.db_path),
            "arenas": [asdict(a) for a in self.list_arenas()],
            "candidates": [asdict(c) for c in self.list_candidates()],
            "matches": [asdict(m) for m in self.list_matches()],
            "bandit_events": [asdict(e) for e in self.list_bandit_events()],
            "generation_snapshots": [asdict(s) for s in self.list_generation_snapshots()],
        }
        out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out

    def import_json_snapshot(self, snapshot_path: str | Path) -> dict[str, int]:
        data = json.loads(Path(snapshot_path).read_text(encoding="utf-8"))
        for a in data.get("arenas", []):
            self.upsert_arena(ArenaSpec(**a))
        c_count = self.upsert_candidates_bulk(
            CandidateRecord(**c) for c in data.get("candidates", [])
        )
        m_count = self.upsert_matches_bulk(
            MatchRecord(**m) for m in data.get("matches", [])
        )
        b_count = self.upsert_bandit_events_bulk(
            BanditEvent(**e) for e in data.get("bandit_events", [])
        )
        for s in data.get("generation_snapshots", []):
            self.upsert_generation_snapshot(GenerationSnapshot(**s))
        return {
            "arenas": len(data.get("arenas", [])),
            "candidates": c_count,
            "matches": m_count,
            "bandit_events": b_count,
        }

    def summary_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for tbl in ("arenas", "candidates", "matches", "bandit_events", "generation_snapshots"):
            counts[tbl] = int(
                self._conn.execute(f"SELECT COUNT(*) FROM {tbl}").fetchone()[0]
            )
        return counts
