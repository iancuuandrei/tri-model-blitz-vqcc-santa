"""Read-only inputs: the arena archive and the codec benchmark files.

Nothing here writes outside this plugin. The live database runs in WAL mode, so
even a `mode=ro` connection would drop `-shm`/`-wal` sidecars beside it. The
bytes are copied to a private temp directory and the copy is opened instead.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, replace
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
from statistics import median
import sys
import tempfile
import time
from typing import Any

PLUGIN_ROOT = Path(__file__).resolve().parent
ARENA_ROOT = PLUGIN_ROOT.parent
CODEC_ROOT = ARENA_ROOT.parent / "01-codec-lean4-avx512"
DEFAULT_DB = ARENA_ROOT / "arena_state.db"

# Must be set before numpy loads. The matrices here are tiny, so extra BLAS threads only wait on
# each other, and on this shared machine they disturb the codec timings.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

if str(ARENA_ROOT) not in sys.path:
    sys.path.insert(0, str(ARENA_ROOT))
_dont_write_bytecode = sys.dont_write_bytecode
sys.dont_write_bytecode = True  # the engine directory is not ours, so leave its cache alone

from engine.archive import (  # noqa: E402
    ArenaSpec,
    BanditEvent,
    CandidateRecord,
    EvolutionaryArchive,
    GenerationSnapshot,
    MatchRecord,
)

sys.dont_write_bytecode = _dont_write_bytecode

BASELINE_ISLAND = "island_baseline"
HYBRID_ISLAND = "island_hybrid"
BASELINE_MODEL = "Baseline-Ref"

# Metadata keys that name the sub-benchmark a candidate was scored on.
STRATUM_KEYS = ("corpus", "n_p", "family")
FULL_BENCHMARK = "full"


# ----------------------------------------------------------------- Arena archive


@dataclass(frozen=True)
class ArenaState:
    """One consistent snapshot of the archive."""

    arenas: dict[str, ArenaSpec]
    candidates: dict[str, CandidateRecord]
    matches: list[MatchRecord]
    bandit_events: list[BanditEvent]
    generations: list[GenerationSnapshot]
    source: str
    sha256: str

    def candidates_in(self, arena_id: str) -> list[CandidateRecord]:
        return [c for c in self.candidates.values() if c.arena_id == arena_id and c.verified]


def stratum_of(candidate: CandidateRecord) -> str:
    """Sub-benchmark a candidate was scored on. Costs only compare within one."""
    for key in STRATUM_KEYS:
        value = candidate.secondary_metrics.get(key)
        if value is not None:
            return f"{key}={value}"
    return FULL_BENCHMARK


def short_name(name: str, stratum: str) -> str:
    """Candidate name without a suffix that only repeats its sub-benchmark."""
    key, _, value = stratum.partition("=")
    for suffix in (f"_{value}", f"_{key.replace('_', '')}{value}"):
        name = name.removesuffix(suffix)
    return name


def stratum_order(stratum: str) -> tuple[str, float, str]:
    """Sort key that puts n_p=6 before n_p=10."""
    key, _, value = stratum.partition("=")
    try:
        return key, float(value), ""
    except ValueError:
        return key, math.inf, value


def _fingerprint(paths: Iterable[Path]) -> list[tuple[int, int] | None]:
    return [(p.stat().st_mtime_ns, p.stat().st_size) if p.exists() else None for p in paths]


def _copy_database(db_path: Path, target_dir: Path, attempts: int = 10) -> str:
    """Copy the database and its WAL, retrying if a writer touched them midway."""
    sources = [db_path, Path(f"{db_path}-wal")]
    for _ in range(attempts):
        before = _fingerprint(sources)
        digest = hashlib.sha256()
        for path in sources:
            copy = target_dir / path.name
            copy.unlink(missing_ok=True)
            if path.exists():
                shutil.copyfile(path, copy)
                digest.update(copy.read_bytes())
        if _fingerprint(sources) == before:
            return digest.hexdigest()
        time.sleep(0.2)
    raise RuntimeError(f"{db_path} kept changing while it was being copied")


def load_arena_state(db_path: str | Path = DEFAULT_DB) -> ArenaState:
    db_path = Path(db_path).resolve()
    if not db_path.exists():
        raise FileNotFoundError(f"arena database not found: {db_path}")
    with tempfile.TemporaryDirectory(prefix="meta_evolution_") as tmp:
        sha256 = _copy_database(db_path, Path(tmp))
        with EvolutionaryArchive(Path(tmp) / db_path.name) as archive:
            return ArenaState(
                arenas={a.arena_id: a for a in archive.list_arenas()},
                candidates={c.candidate_id: c for c in archive.list_candidates()},
                matches=archive.list_matches(),
                bandit_events=archive.list_bandit_events(),
                generations=archive.list_generation_snapshots(),
                source=str(db_path),
                sha256=sha256,
            )


# -------------------------------------------------------------- Codec benchmarks


@dataclass(frozen=True)
class CodecRun:
    """One codec level on one corpus, timed in one session."""

    name: str
    family: str
    build: str  # sha256 of the binary
    corpus: str
    original_bytes: int
    compressed_bytes: int
    decode_rounds: tuple[tuple[float, ...], ...]  # MB/s, grouped by independent round
    encode_mbps: float | None
    evolved: bool  # produced by an arena island, not a published reference

    @property
    def ratio(self) -> float:
        return self.original_bytes / self.compressed_bytes

    @property
    def decode_mbps(self) -> float:
        return median(sample for passes in self.decode_rounds for sample in passes)


@dataclass(frozen=True)
class CodecSession:
    """Runs timed the same way, on the same CPU, back to back.

    Decode speed is only comparable inside a session: one binary has run more than ten
    times faster in one session than in another.
    """

    key: str
    title: str
    protocol: str
    runs: tuple[CodecRun, ...]

    def on(self, corpus: str) -> list[CodecRun]:
        return [r for r in self.runs if r.corpus == corpus]

    @property
    def evolved(self) -> list[CodecRun]:
        return [r for r in self.runs if r.evolved]

    @property
    def corpora(self) -> list[str]:
        return sorted({r.corpus for r in self.runs}, key=lambda c: (c != "silesia", c))

    @property
    def raced(self) -> list[str]:
        """Corpora where evolved codecs and published references were both timed."""
        return [c for c in self.corpora if len({r.evolved for r in self.on(c)}) == 2]


def timed_alone(sessions: Iterable[CodecSession]) -> list[str]:
    """Evolved codecs that no session has raced against a published reference."""
    raced, alone = set(), set()
    for session in sessions:
        (raced if session.raced else alone).update(r.family for r in session.evolved)
    return sorted(alone - raced)


def _recomputes(row: dict[str, Any], speeds: list[float], reported_median: float) -> bool:
    """Whether a row's ratio and median speed follow from its own raw numbers."""
    ratio = row["original_bytes"] / row["compressed_bytes"]
    return math.isclose(ratio, row["ratio"], rel_tol=1e-9) and math.isclose(
        median(speeds), reported_median, rel_tol=1e-9
    )


def load_direct_session(codec_root: Path = CODEC_ROOT) -> CodecSession:
    """Published reference codecs, timed through direct library calls."""
    data = json.loads((codec_root / "bench" / "baselines_zen5.json").read_text(encoding="utf-8"))
    passes = int(data["metadata"]["decode_passes"])
    versions = data["metadata"]["versions"]
    runs = []
    for row in data["summary"]:
        name, samples = f"{row['codec']}-{row['level']}", row["decode_MB_s"]["samples"]
        if not _recomputes(row, samples, row["decode_MB_s"]["median"]):
            raise ValueError(f"{name} on {row['corpus']}: the ratio or median speed does not recompute")
        runs.append(
            CodecRun(
                name=name,
                family=row["codec"],
                build=versions[row["codec"]]["adapter_sha256"],
                corpus=row["corpus"],
                original_bytes=int(row["original_bytes"]),
                compressed_bytes=int(row["compressed_bytes"]),
                decode_rounds=tuple(
                    tuple(samples[i : i + passes]) for i in range(0, len(samples), passes)
                ),
                encode_mbps=float(row["encode_MB_s"]["median"]),
                evolved=False,
            )
        )
    return CodecSession(
        key="direct",
        title="Direct library calls",
        protocol=f"ctypes call, CPU {data['metadata']['cpu']}, {data['metadata']['rounds']}x{passes} passes",
        runs=tuple(runs),
    )


def _load_json(path: Path) -> dict[str, Any] | None:
    """Parsed object, or None for files that are not one (other agents may be mid-write)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


REPORT_KEYS = {
    "referee_sha256", "candidate_sha256", "candidate", "timing", "cpu", "passes", "level", "suite",
    "summary", "pass",
}  # fmt: skip


def _refusal(path: Path, report: dict[str, Any], claimed: str | None) -> str | None:
    """Why a referee report cannot be used, or None if it can."""
    sidecar = Path(f"{path}.sha256")
    if not sidecar.exists():
        return "no digest sidecar"
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if sidecar.read_text(encoding="utf-8").split()[:1] != [digest]:
        return "does not match its digest sidecar"
    if claimed and claimed != digest:
        return "does not match the digest in summary.json"
    if report["pass"] is not True:
        return "the referee recorded a failure"
    if not all(_recomputes(r, r["decode_MB_s"], r["median_MB_s"]) for r in report["summary"].values()):
        return "a ratio or median speed does not recompute"
    return None


def _island_summary(directory: Path) -> dict[str, Any]:
    """The island's own summary, or {} if it has none in the layout used here."""
    summary = _load_json(directory / "summary.json") or {}
    sections = [summary.get("levels"), summary.get("reference_runs", {})]
    usable = "codec" in summary and all(
        isinstance(s, dict) and all(isinstance(entry, dict) for entry in s.values()) for s in sections
    )
    return summary if usable else {}


def _islands(codec_root: Path) -> list[Path]:
    return [d for d in sorted((codec_root / "arena").glob("*")) if d.is_dir()]


def _codec_names(codec_root: Path) -> tuple[dict[str, str], dict[str, str]]:
    """Codec names by binary hash: published references, and what the islands call their own."""
    data = json.loads((codec_root / "bench" / "baselines_zen5.json").read_text(encoding="utf-8"))
    references = {v["adapter_sha256"]: name for name, v in data["metadata"]["versions"].items()}
    summaries = [_island_summary(directory) for directory in _islands(codec_root)]
    return references, {s["candidate_sha256"]: s["codec"] for s in summaries if "candidate_sha256" in s}


def load_referee_sessions(
    directory: Path, codec_root: Path = CODEC_ROOT, key: str | None = None
) -> tuple[list[CodecSession], list[str]]:
    """Sessions built from the passing referee reports under one directory.

    Codecs are identified by binary hash, not file name, so a renamed reference cannot
    pass itself off as an evolved codec. Repeated runs of one binary and level become
    extra rounds. Reports timed on another CPU, protocol or referee build form their own
    session.
    Returns the sessions and a list of refused reports with the reason.
    """
    key = key or directory.name
    references, evolved = _codec_names(codec_root)
    summary = _island_summary(directory)
    claimed_digests = {
        entry.get("report"): entry.get("report_sha256")
        for section in ("levels", "reference_runs")
        for entry in summary.get(section, {}).values()
    }
    refused: list[str] = []
    sizes: dict[tuple[str, int, str], int] = {}
    by_protocol: dict[str, list[dict[str, Any]]] = {}
    for path in sorted([*directory.glob("*.json"), *directory.glob("reports/*.json")]):
        report = _load_json(path)
        if report is None or not REPORT_KEYS <= report.keys() or report["suite"] == "smoke":
            continue
        reason = _refusal(path, report, claimed_digests.get(path.name))
        if reason is None:
            build = report["candidate_sha256"], int(report["level"])
            for corpus, row in report["summary"].items():
                if sizes.setdefault((*build, corpus), row["compressed_bytes"]) != row["compressed_bytes"]:
                    reason = "an earlier run of the same binary compressed to another size"
        if reason:
            refused.append(f"{key}/{path.name}: {reason}")
            continue
        protocol = (
            f"{report['timing']}, CPU {report['cpu']}, {report['passes']} passes, "
            f"referee {report['referee_sha256'][:6]}"
        )
        by_protocol.setdefault(protocol, []).append(report)

    sessions = []
    for protocol, reports in sorted(by_protocol.items()):
        name = key if len(by_protocol) == 1 else f"{key} ({protocol})"
        runs = tuple(_referee_runs(reports, references, evolved, summary))
        sessions.append(CodecSession(name, f"Referee, {name}", protocol, runs))
    return sessions, refused


def _referee_runs(
    reports: list[dict[str, Any]],
    references: dict[str, str],
    evolved: dict[str, str],
    summary: dict[str, Any],
) -> list[CodecRun]:
    names = evolved | references  # an island cannot claim a reference binary as its own

    def family_of(report: dict[str, Any]) -> str:
        return str(names.get(report["candidate_sha256"]) or Path(report["candidate"]).stem)

    builds: dict[tuple[str, int], set[str]] = {}
    for report in reports:
        slot = (family_of(report), int(report["level"]))
        builds.setdefault(slot, set()).add(report["candidate_sha256"])

    runs: dict[tuple[str, int, str], CodecRun] = {}
    for report in reports:
        sha, family, level = report["candidate_sha256"], family_of(report), int(report["level"])
        build = f"@{sha[:6]}" if len(builds[family, level]) > 1 else ""
        encodes = {}
        if sha == summary.get("candidate_sha256"):
            encodes = summary.get("levels", {}).get(str(level), {}).get("summary", {})
        for corpus, row in report["summary"].items():
            run = CodecRun(
                name=f"{family}{build}-{level}",
                family=family,
                build=sha,
                corpus=corpus,
                original_bytes=int(row["original_bytes"]),
                compressed_bytes=int(row["compressed_bytes"]),
                decode_rounds=(tuple(row["decode_MB_s"]),),
                encode_mbps=encodes.get(corpus, {}).get("encode_MB_s"),
                evolved=sha not in references,
            )
            if earlier := runs.get((sha, level, corpus)):
                run = replace(run, decode_rounds=earlier.decode_rounds + run.decode_rounds)
            runs[sha, level, corpus] = run
    return list(runs.values())


def load_codec_sessions(codec_root: Path = CODEC_ROOT) -> tuple[list[CodecSession], list[str]]:
    """Direct-library baselines, then the referee sessions of every island.

    New islands are picked up as soon as their referee reports land. Also returns the
    reports that were refused, with reasons.
    """
    sessions, refused = [load_direct_session(codec_root)], []
    for directory, key in [
        (codec_root / "bench" / "referee" / "reports", "references only"),
        *((d, d.name) for d in _islands(codec_root)),
    ]:
        found, skipped = load_referee_sessions(directory, codec_root, key)
        sessions += found
        refused += skipped
    return sessions, refused
