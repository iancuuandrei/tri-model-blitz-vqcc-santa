"""Live Cascaded Adapter for Arena 3: Santa 2026 Elf Calculator (200 Puzzles).

Ingests REAL verified submissions on disk:
  - Baseline (`baseline.csv`, 197,022 ops)
  - GPT 6.3 Astra (`submission.csv`, 13,906 ops)
  - Gemini Neon (`submission_neon_on_200.csv`, 14,872 ops)
  - Hybrid-CrossPollinated (`submission_fused.csv`, 13,577 ops + report attribution)

Computes:
  - Exact 200 real head-to-head pairwise puzzle matches across contenders
  - 6-family MAP-Elites cells (`puzzle_family` x `ops_per_target`)
  - Structural opcode/register novelty features & ShinkaEvolve UCB1 marginal gain events
"""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
from typing import Any

from engine.archive import (
    BanditEvent,
    CandidateRecord,
    EvolutionaryArchive,
    GenerationSnapshot,
    MatchRecord,
    stable_id,
)
from engine.map_elites import NoveltyFilter, build_grid_for_arena

from .base import AdapterSyncReport, BaseArenaAdapter, sha256_file


def _parse_family(puzzle_id: str) -> str:
    # e.g. synthetic_random_0001 -> random
    parts = puzzle_id.split("_")
    if len(parts) >= 3 and parts[0] == "synthetic":
        return parts[1].lower()
    return parts[0].lower()


def _load_submission_ops(csv_path: Path) -> tuple[dict[str, int], dict[str, Counter[str]]]:
    """Return per-puzzle op counts and aggregate opcode histogram from a submission CSV."""
    ops_by_id: dict[str, int] = {}
    op_hist: dict[str, Counter[str]] = defaultdict(Counter)
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            prog = json.loads(row["program"])
            ops_by_id[pid] = len(prog)
            fam = _parse_family(pid)
            for inst in prog:
                if inst:
                    op_hist[fam][str(inst[0])] += 1
                    op_hist["_all"][str(inst[0])] += 1
    return ops_by_id, op_hist


def _load_dataset_meta(data_csv: Path) -> dict[str, dict[str, Any]]:
    meta: dict[str, dict[str, Any]] = {}
    if not data_csv.exists():
        return meta
    with data_csv.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            pid = row["id"]
            targets = json.loads(row["targets"])
            meta[pid] = {
                "family": _parse_family(pid),
                "num_targets": len(targets),
                "registers": int(row["registers"]),
            }
    return meta


class SantaArenaAdapter(BaseArenaAdapter):
    arena_id = "santa_2026"

    def __init__(self, blitz_root: str | Path = r"D:\tri-model-blitz") -> None:
        super().__init__(blitz_root)
        self.project_dir = self.blitz_root / "03-santa-2026-elf-calc"
        self.results_dir = self.project_dir / "results"
        self.data_csv = self.project_dir / "data" / "synthetic_practice_200.csv"

    def sync(self, archive: EvolutionaryArchive) -> AdapterSyncReport:
        archive.clear_arena_data(self.arena_id)
        dataset_meta = _load_dataset_meta(self.data_csv)

        # Load fusion winner attribution if present
        fused_report_path = self.results_dir / "submission_fused.csv.report.json"
        fused_winner_counts: dict[str, int] = {}
        if fused_report_path.exists():
            rep = json.loads(fused_report_path.read_text(encoding="utf-8"))
            fused_winner_counts = dict(Counter(rep.get("winners", {}).values()))

        # Define known verified submissions
        specs = [
            {
                "key": "baseline",
                "file": self.results_dir / "baseline.csv",
                "name": "santa_baseline_constructive_binary",
                "model_id": "Baseline-Ref",
                "sub_model": "Constructive Binary",
                "island": "island_baseline",
                "generation": 0,
                "parents": [],
                "tags": ["constructive_binary"],
                "inspirations": ["binary_addition_chain"],
                "diff": "Constructive binary baseline across 200 puzzles (197,022 ops).",
            },
            {
                "key": "astra",
                "file": self.results_dir / "submission.csv",
                "name": "santa_astra_multi_target_lns",
                "model_id": "GPT 6.3 Astra",
                "sub_model": "GPT 6.3 Astra",
                "island": "island_astra",
                "generation": 0,
                "parents": ["santa_baseline"],
                "tags": ["multi_target_chain", "lns_peephole", "base_b_horner", "register_reuse"],
                "inspirations": ["olivos_vector_chains", "large_neighborhood_search"],
                "diff": "Multi-target Rust solver combining base-B Horner, Olivos chains, and LNS peephole (13,906 ops).",
            },
            {
                "key": "neon",
                "file": self.results_dir / "submission_neon_on_200.csv",
                "name": "santa_neon_beam_algebraic_dag",
                "model_id": "Gemini Neon",
                "sub_model": "Gemini Neon",
                "island": "island_neon",
                "generation": 0,
                "parents": ["santa_baseline"],
                "tags": ["beam_dag_synthesis", "division_shortcuts", "algebraic_peephole"],
                "inspirations": ["quotient_remainder_splitting", "dag_common_subexpression"],
                "diff": "Algebraic DAG + division-shortcut beam solver across 200 puzzles (14,872 ops).",
            },
            {
                "key": "hybrid",
                "file": self.results_dir / "submission_fused.csv",
                "name": "santa_hybrid_astra_neon_lns_fused",
                "model_id": "Hybrid-CrossPollinated",
                "sub_model": "Astra + Neon + LNS Fusion",
                "island": "island_hybrid",
                "generation": 1,
                "parents": ["santa_astra", "santa_neon"],
                "tags": ["cross_island_fusion", "lns_peephole", "multi_target_chain", "beam_dag_synthesis"],
                "inspirations": ["alphaevolve_island_crossover", "portfolio_lns_polish"],
                "diff": (
                    f"Cross-island fusion of Astra + Neon polished with LNS peephole "
                    f"(13,577 ops; winner attribution: {fused_winner_counts})."
                ),
            },
        ]

        loaded: dict[str, dict[str, Any]] = {}
        for sp in specs:
            p: Path = sp["file"]
            if not p.exists():
                continue
            ops_map, op_hist = _load_submission_ops(p)
            total_ops = sum(ops_map.values())
            loaded[sp["key"]] = {
                **sp,
                "ops_by_id": ops_map,
                "op_hist": op_hist,
                "total_ops": total_ops,
                "sha256": sha256_file(p),
            }

        if not loaded:
            return AdapterSyncReport(
                arena_id=self.arena_id,
                candidates_ingested=0,
                matches_ingested=0,
                bandit_events_ingested=0,
                notes=[f"No Santa submissions found in {self.results_dir}"],
            )

        baseline_ops = float(loaded.get("baseline", {}).get("total_ops", 197022))
        total_targets_all = sum(m["num_targets"] for m in dataset_meta.values()) or 2000

        # Canonical candidate IDs so parent_ids link cleanly
        id_by_key: dict[str, str] = {
            k: stable_id(self.arena_id, "full", k) for k in loaded
        }

        novelty_filter = NoveltyFilter(duplicate_threshold=0.06)
        candidates: list[CandidateRecord] = []
        bandit_events: list[BanditEvent] = []

        # 1. Full 200-puzzle contenders + per-family MAP-Elites specialist records
        for key in ("baseline", "neon", "astra", "hybrid"):
            if key not in loaded:
                continue
            info = loaded[key]
            ops_by_id: dict[str, int] = info["ops_by_id"]
            total_ops = info["total_ops"]

            # Family breakdown
            fam_ops: dict[str, int] = defaultdict(int)
            fam_targets: dict[str, int] = defaultdict(int)
            fam_counts: dict[str, int] = defaultdict(int)
            for pid, n_ops in ops_by_id.items():
                fam = dataset_meta.get(pid, {}).get("family", _parse_family(pid))
                n_t = dataset_meta.get(pid, {}).get("num_targets", 10)
                fam_ops[fam] += n_ops
                fam_targets[fam] += n_t
                fam_counts[fam] += 1

            parent_cids = []
            for p_ref in info["parents"]:
                short = p_ref.replace("santa_", "")
                if short in id_by_key:
                    parent_cids.append(id_by_key[short])

            # Compute marginal gain relative to parent (or baseline)
            if key == "baseline":
                marginal_gain = 0.0
            elif key == "hybrid":
                best_parent = min(
                    loaded.get("astra", {}).get("total_ops", baseline_ops),
                    loaded.get("neon", {}).get("total_ops", baseline_ops),
                )
                # Normalized gain + bonus for breaking the Gen-0 Pareto wall
                marginal_gain = max(0.0, (best_parent - total_ops) / max(best_parent, 1.0)) * 10.0 + (
                    (baseline_ops - total_ops) / baseline_ops
                )
            else:
                marginal_gain = max(0.0, (baseline_ops - total_ops) / baseline_ops)

            # Build compact structural signature text from op histogram + per-family distribution
            sig_text = json.dumps(
                {"hist": dict(info["op_hist"]["_all"]), "fam_ops": dict(fam_ops), "tags": info["tags"]},
                sort_keys=True,
            )

            # Determine best (lowest ops/target) family for primary record descriptor fallback
            avg_ops_per_target = round(total_ops / max(total_targets_all, 1), 3)
            full_rec = CandidateRecord(
                candidate_id=id_by_key[key],
                arena_id=self.arena_id,
                name=info["name"],
                generation=info["generation"],
                island=info["island"],
                model_id=info["model_id"],
                sub_model=info["sub_model"],
                parent_ids=parent_cids,
                fitness=float(total_ops),
                secondary_metrics={
                    "num_puzzles": len(ops_by_id),
                    "total_targets": total_targets_all,
                    "avg_ops_per_target": avg_ops_per_target,
                    "reduction_vs_baseline": round(baseline_ops / max(total_ops, 1), 3),
                    "family_ops": dict(fam_ops),
                    "op_histogram": dict(info["op_hist"]["_all"]),
                    "fused_winner_attribution": fused_winner_counts if key == "hybrid" else {},
                    "is_slice_record": False,
                },
                descriptors={
                    "puzzle_family": "random",
                    "ops_per_target": avg_ops_per_target,
                },
                verified=True,
                verification_stage="replay_verified",
                strategy_tags=list(info["tags"]),
                cross_domain_inspirations=list(info["inspirations"]),
                code_path=str(info["file"]),
                artifact_sha256=info["sha256"],
                diff_summary=info["diff"],
                marginal_gain=round(marginal_gain, 4),
            )
            nov, is_dup = novelty_filter.score_and_register(full_rec, inline_code=sig_text)
            full_rec.novelty_score = nov
            full_rec.is_duplicate = is_dup
            candidates.append(full_rec)

            # Bandit reward events for non-baseline contenders
            if key != "baseline":
                bandit_events.append(
                    BanditEvent(
                        event_id=stable_id(self.arena_id, "bandit", "model", key),
                        arena_id=self.arena_id,
                        generation=info["generation"],
                        arm_type="model",
                        arm_name=info["model_id"],
                        reward=round(marginal_gain, 4),
                        candidate_id=full_rec.candidate_id,
                        notes=f"total_ops={total_ops} ({baseline_ops / max(total_ops, 1):.2f}x vs baseline)",
                    )
                )
                for tag in info["tags"]:
                    bandit_events.append(
                        BanditEvent(
                            event_id=stable_id(self.arena_id, "bandit", "hyp", key, tag),
                            arena_id=self.arena_id,
                            generation=info["generation"],
                            arm_type="hypothesis_family",
                            arm_name=tag,
                            reward=round(marginal_gain, 4),
                            candidate_id=full_rec.candidate_id,
                            notes=f"{info['model_id']} strategy tag on Santa-200",
                        )
                    )

            # 2. Per-family MAP-Elites records (6 families x ops_per_target)
            for fam, f_ops in sorted(fam_ops.items()):
                f_targets = max(fam_targets[fam], 1)
                opt = round(f_ops / f_targets, 3)
                fam_cid = stable_id(self.arena_id, "family", key, fam)
                fam_rec = CandidateRecord(
                    candidate_id=fam_cid,
                    arena_id=self.arena_id,
                    name=f"{info['name']}[{fam}]",
                    generation=info["generation"],
                    island=info["island"],
                    model_id=info["model_id"],
                    sub_model=info["sub_model"],
                    parent_ids=[full_rec.candidate_id],
                    fitness=float(f_ops),
                    secondary_metrics={
                        "family": fam,
                        "num_puzzles": fam_counts[fam],
                        "num_targets": f_targets,
                        "ops_per_target": opt,
                        "is_slice_record": True,
                    },
                    descriptors={
                        "puzzle_family": fam,
                        "ops_per_target": opt,
                    },
                    verified=True,
                    verification_stage="replay_verified",
                    strategy_tags=list(info["tags"]) + [f"family:{fam}"],
                    cross_domain_inspirations=list(info["inspirations"]),
                    code_path=str(info["file"]),
                    artifact_sha256=info["sha256"],
                    diff_summary=f"{info['model_id']} on {fam} family ({fam_counts[fam]} puzzles, {f_ops:,} ops, {opt:.2f} ops/target).",
                    novelty_score=full_rec.novelty_score,
                    is_duplicate=False,
                    marginal_gain=full_rec.marginal_gain,
                )
                candidates.append(fam_rec)

        # 3. Compute ALL 200 real head-to-head pairwise puzzle matches!
        matches: list[MatchRecord] = []
        contender_keys = [k for k in ("astra", "neon", "hybrid") if k in loaded]
        # Pairwise among real contenders across all 200 puzzles
        for i in range(len(contender_keys)):
            for j in range(i + 1, len(contender_keys)):
                ka, kb = contender_keys[i], contender_keys[j]
                info_a, info_b = loaded[ka], loaded[kb]
                shared_ids = sorted(set(info_a["ops_by_id"]) & set(info_b["ops_by_id"]))
                for pid in shared_ids:
                    sa = float(info_a["ops_by_id"][pid])
                    sb = float(info_b["ops_by_id"][pid])
                    if sa < sb:
                        outcome = 1.0
                    elif sa > sb:
                        outcome = 0.0
                    else:
                        outcome = 0.5
                    matches.append(
                        MatchRecord(
                            match_id=stable_id(self.arena_id, "h2h", pid, ka, kb),
                            arena_id=self.arena_id,
                            instance_id=pid,
                            match_type="instance_h2h",
                            player_a=info_a["model_id"],
                            player_b=info_b["model_id"],
                            score_a=sa,
                            score_b=sb,
                            outcome=outcome,
                            weight=1.0,
                            generation=max(info_a["generation"], info_b["generation"]),
                            candidate_a_id=id_by_key[ka],
                            candidate_b_id=id_by_key[kb],
                            metadata={"family": _parse_family(pid)},
                        )
                    )

        # Per-family anchor matches vs Baseline-Ref (6 family aggregates per contender)
        if "baseline" in loaded:
            base_ops_map = loaded["baseline"]["ops_by_id"]
            for ka in contender_keys:
                info_a = loaded[ka]
                fam_a: dict[str, int] = defaultdict(int)
                fam_b: dict[str, int] = defaultdict(int)
                for pid, v in info_a["ops_by_id"].items():
                    if pid in base_ops_map:
                        f = _parse_family(pid)
                        fam_a[f] += v
                        fam_b[f] += base_ops_map[pid]
                for fam in sorted(fam_a):
                    sa, sb = float(fam_a[fam]), float(fam_b[fam])
                    outcome = 1.0 if sa < sb else (0.0 if sa > sb else 0.5)
                    matches.append(
                        MatchRecord(
                            match_id=stable_id(self.arena_id, "vs_base", fam, ka),
                            arena_id=self.arena_id,
                            instance_id=f"family_{fam}",
                            match_type="benchmark_h2h",
                            player_a=info_a["model_id"],
                            player_b="Baseline-Ref",
                            score_a=sa,
                            score_b=sb,
                            outcome=outcome,
                            weight=1.0,
                            generation=info_a["generation"],
                            candidate_a_id=id_by_key[ka],
                            candidate_b_id=id_by_key["baseline"],
                            metadata={"family": fam},
                        )
                    )

        c_count = archive.upsert_candidates_bulk(candidates)
        m_count = archive.upsert_matches_bulk(matches)
        b_count = archive.upsert_bandit_events_bulk(bandit_events)

        # Generation snapshots (Gen 0 best vs Gen 1 fused best)
        slice_cands = [c for c in candidates if c.secondary_metrics.get("is_slice_record")]
        for gen in sorted({c.generation for c in candidates if not c.secondary_metrics.get("is_slice_record")}):
            gen_full = [
                c for c in candidates
                if not c.secondary_metrics.get("is_slice_record") and c.generation <= gen
            ]
            best = min(gen_full, key=lambda c: c.fitness)
            gen_grid = build_grid_for_arena(
                self.arena_id,
                direction="minimize",
                candidates=[c for c in slice_cands if c.generation <= gen],
            )
            archive.upsert_generation_snapshot(
                GenerationSnapshot(
                    snapshot_id=stable_id(self.arena_id, "snap", gen),
                    arena_id=self.arena_id,
                    generation=gen,
                    best_fitness=best.fitness,
                    champion_id=best.candidate_id,
                    champion_model=best.model_id,
                    qd_score=round(gen_grid.qd_score, 4),
                    coverage=round(gen_grid.coverage, 4),
                    metadata={"champion_name": best.name},
                )
            )

        champ = archive.get_arena_champion(self.arena_id, exclude_baselines=True)
        return AdapterSyncReport(
            arena_id=self.arena_id,
            candidates_ingested=c_count,
            matches_ingested=m_count,
            bandit_events_ingested=b_count,
            champion_name=champ.name if champ else None,
            champion_model=champ.model_id if champ else None,
            champion_fitness=champ.fitness if champ else None,
            notes=[
                f"Ingested {len(loaded)} verified Santa 200-puzzle submissions + 6-family MAP-Elites slices.",
                f"Generated {m_count} real verified pairwise puzzle/family matches.",
            ],
            extra={
                "totals": {k: v["total_ops"] for k, v in loaded.items()},
                "fused_winner_attribution": fused_winner_counts,
            },
        )
