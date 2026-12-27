"""
Cross-Model Zero-Trust Tournament Harness for Project 4 (VQCC).

Author: Agent D3 (Antigravity / Gemini Neon)

Discovers exported circuits (.json and .kmx) produced by:
  - Agent D1 (Opus 5.6): ../results/ and ../src/
  - Agent D2 (Astra):    ../astra_optimizer/
(plus optional extra directories via --dirs), independently verifies EVERY
candidate through the zero-trust verifier (`independent_verifier.py`), and
prints a ranked leaderboard table with cryptographic SHA-256 verification receipts.

STRICT DIRECTORY OWNERSHIP: This script ONLY reads from sibling agent folders
and writes optional receipt reports strictly inside `neon_research_and_verifier/`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Sequence

from independent_verifier import (
    DEFAULT_REL_TOL,
    INVSQRT_REFERENCE_SCORES,
    VerificationResult,
    load_circuit_file,
    verify_invsqrt_circuit,
)


SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent

DEFAULT_AGENT_SEARCH_DIRS: list[tuple[str, Path]] = [
    ("Agent D1 (Opus 5.6)", PROJECT_ROOT / "results"),
    ("Agent D1 (Opus 5.6)", PROJECT_ROOT / "src"),
    ("Agent D2 (Astra)", PROJECT_ROOT / "astra_optimizer"),
]

# Directory names to skip when scanning recursively
SKIP_DIR_NAMES = frozenset({".git", ".venv", "__pycache__", ".pytest_cache", ".temp", "node_modules"})


@dataclass
class TournamentEntry:
    owner: str
    path: Path
    result: VerificationResult


def _looks_like_circuit_json(path: Path) -> bool:
    """Fast heuristic filter so non-circuit JSON files (configs, logs, receipts) are skipped."""
    try:
        raw = path.read_bytes()
        if len(raw) > 250 * 1024 * 1024:
            return False
        data = json.loads(raw.decode("utf-8"))
    except Exception:
        return False
    if not isinstance(data, dict):
        return False
    has_gates = any(k in data and isinstance(data[k], list) for k in ("gates", "operations", "ops", "instructions", "circuit"))
    has_inputs = any(
        k in data and data[k] is not None
        for k in ("input_qubits", "num_input_qubits", "n_input", "input_width", "n_p")
    ) or (isinstance(data.get("registers"), dict) and "x" in data["registers"])
    return has_gates and has_inputs


def discover_circuits(
    search_roots: Sequence[tuple[str, Path]] | None = None,
) -> list[tuple[str, Path]]:
    """Recursively discover candidate .json and .kmx circuit files across agent directories."""
    roots = list(search_roots) if search_roots is not None else list(DEFAULT_AGENT_SEARCH_DIRS)
    found: list[tuple[str, Path]] = []
    seen: set[Path] = set()

    for owner, root in roots:
        if not root.exists() or not root.is_dir():
            continue
        for item in sorted(root.rglob("*")):
            if any(part in SKIP_DIR_NAMES for part in item.parts):
                continue
            if not item.is_file():
                continue
            resolved = item.resolve()
            if resolved in seen:
                continue
            suffix = item.suffix.lower()
            if suffix == ".kmx":
                seen.add(resolved)
                found.append((owner, resolved))
            elif suffix == ".json" and _looks_like_circuit_json(resolved):
                seen.add(resolved)
                found.append((owner, resolved))

    return found


def run_tournament(
    search_roots: Sequence[tuple[str, Path]] | None = None,
    *,
    mode: str = "auto",
    shots_per_x: int = 8,
    max_samples: int = 16_384,
    rel_tol: float = DEFAULT_REL_TOL,
) -> list[TournamentEntry]:
    """Discover, independently verify, and rank all candidate circuits."""
    discovered = discover_circuits(search_roots)
    entries: list[TournamentEntry] = []

    for owner, path in discovered:
        spec = load_circuit_file(path)
        res = verify_invsqrt_circuit(
            spec,
            rel_tol=rel_tol,
            mode=mode,
            max_samples=max_samples,
            shots_per_x=shots_per_x,
        )
        entries.append(TournamentEntry(owner=owner, path=path, result=res))

    # Rank: valid circuits first (ascending C_fusion), then invalid circuits by name
    entries.sort(
        key=lambda e: (
            0 if e.result.valid else 1,
            e.result.cost.C_fusion if e.result.valid else float("inf"),
            e.result.circuit_name,
        )
    )
    return entries


def format_leaderboard(entries: Sequence[TournamentEntry]) -> str:
    """Format a clean ranked leaderboard table + SHA-256 verification receipts."""
    lines: list[str] = []
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%SZ")
    lines.append("=" * 112)
    lines.append(f"VQCC ZERO-TRUST CROSS-MODEL TOURNAMENT LEADERBOARD   (UTC {ts})")
    lines.append("=" * 112)

    if not entries:
        lines.append("No candidate circuits (.json / .kmx) discovered yet in agent directories.")
        lines.append("Checked: ../results/, ../src/, ../astra_optimizer/")
        lines.append("=" * 112)
        return "\n".join(lines)

    header = (
        f"{'Rank':<5} {'Status':<7} {'Owner':<20} {'Circuit':<24} "
        f"{'Q_pk':>5} {'N_Tof':>7} {'N_T':>9} {'C_fusion':>13} {'err/tol':>8} {'vs Ref':>8}"
    )
    lines.append(header)
    lines.append("-" * 112)

    rank_counter = 0
    for entry in entries:
        r = entry.result
        c = r.cost
        acc = r.accuracy
        if r.valid:
            rank_counter += 1
            rank_str = f"#{rank_counter}"
            status = "PASS"
        else:
            rank_str = "DQ"
            status = "FAIL"

        err_ratio_str = f"{acc.worst_err_to_tol_ratio:.3f}" if acc is not None else "n/a"
        n_p = acc.n_p if acc is not None else None
        ref_score = INVSQRT_REFERENCE_SCORES.get(n_p) if n_p is not None else None
        if r.valid and ref_score is not None and c.C_fusion > 0:
            speedup_str = f"{ref_score / c.C_fusion:.2f}x"
        else:
            speedup_str = "-"

        cname = r.circuit_name[:23]
        lines.append(
            f"{rank_str:<5} {status:<7} {entry.owner:<20} {cname:<24} "
            f"{c.Q_peak:>5d} {c.N_Toffoli:>7d} {c.N_T:>9.1f} {c.C_fusion:>13.1f} "
            f"{err_ratio_str:>8} {speedup_str:>8}"
        )

    lines.append("-" * 112)
    lines.append("SHA-256 VERIFICATION RECEIPTS:")
    for entry in entries:
        r = entry.result
        c = r.cost
        verdict = "VERIFIED_PASS" if r.valid else "DISQUALIFIED"
        reason = ""
        if not r.valid and r.violations:
            codes = ",".join(dict.fromkeys(v.code for v in r.violations))
            reason = f" | violations=[{codes}]"
        tamper = ""
        if c.metadata_tampering_warnings:
            tamper = f" | TAMPER_ALERT({len(c.metadata_tampering_warnings)})"
        lines.append(
            f"  [{verdict}] {r.circuit_name} ({entry.owner})\n"
            f"    file:           {entry.path}\n"
            f"    circuit_sha256: {r.circuit_sha256}\n"
            f"    receipt_sha256: {r.receipt_sha256}{reason}{tamper}"
        )
    lines.append("=" * 112)
    return "\n".join(lines)


def write_receipt_json(entries: Sequence[TournamentEntry], output_path: Path) -> Path:
    """Persist structured verification receipts (strictly inside neon_research_and_verifier)."""
    resolved = output_path.resolve()
    if SCRIPT_DIR not in resolved.parents and resolved != SCRIPT_DIR:
        raise PermissionError(
            f"Refusing to write outside neon_research_and_verifier/: {resolved}"
        )
    payload: dict[str, Any] = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "entries": [
            {
                "owner": e.owner,
                "path": str(e.path),
                "verification": e.result.to_dict(),
            }
            for e in entries
        ],
    }
    resolved.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return resolved


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="VQCC Cross-Model Zero-Trust Tournament Harness")
    parser.add_argument(
        "--dirs",
        nargs="*",
        help="Optional extra directories to scan (format: path or Label=path)",
    )
    parser.add_argument("--mode", choices=("auto", "exhaustive"), default="auto")
    parser.add_argument("--shots", type=int, default=8, help="Measurement shots per input x")
    parser.add_argument("--max-samples", type=int, default=16_384)
    parser.add_argument(
        "--write-receipts",
        default=None,
        help="Optional filename inside neon_research_and_verifier/ to save JSON receipts",
    )
    args = parser.parse_args(argv)

    roots = list(DEFAULT_AGENT_SEARCH_DIRS)
    if args.dirs:
        for spec_str in args.dirs:
            if "=" in spec_str:
                label, p_str = spec_str.split("=", 1)
                roots.append((label, Path(p_str)))
            else:
                p = Path(spec_str)
                roots.append((p.name, p))

    entries = run_tournament(
        roots,
        mode=args.mode,
        shots_per_x=args.shots,
        max_samples=args.max_samples,
    )
    print(format_leaderboard(entries))

    if args.write_receipts:
        out = Path(args.write_receipts)
        if not out.is_absolute():
            out = SCRIPT_DIR / out
        saved = write_receipt_json(entries, out)
        print(f"Saved JSON receipts to {saved}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
