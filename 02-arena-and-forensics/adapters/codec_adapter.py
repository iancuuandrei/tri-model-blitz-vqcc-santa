"""Live Cascaded Adapter for Arena 1: Lean 4 Verified AVX-512 Lossless Codec.

Ingests REAL verified data on disk:
  1. Zen 5 CPU-pinned SHA-256-sealed baselines from `bench/baselines_zen5.json`
     (`misa77` L1/3/6/11/13, `zstd` L1/3/11/19, `lz4` L1/9 across Silesia & Holdout)
  2. Wave 1 Lean 4 zero-sorry formally verified codec specifications + golden vectors:
     - `ZPK1` (`Claude Opus 5.6`, `lean/ZenPack/`)
     - `AS64` (`GPT 6.3 Astra`, `competitors/astra_lean/`)
     - `NeonZ5` (`Gemini Neon`, `competitors/neon_lean/`)
  3. Auto-wired Wave 2 C++20/AVX-512 referee JSON ingestion: automatically picks up
     any `bench/wave2_*.json` or `bench/competitors_*.json` matching the Zen 5 summary schema!
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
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

_THEOREM_RE = re.compile(r"^\s*(?:theorem|lemma)\s+[A-Za-z0-9_']+", re.MULTILINE)
_SORRY_RE = re.compile(r"\bsorry\b")


def codec_pareto_score(ratio: float, decode_mbps: float) -> float:
    """Composite Pareto frontier score combining compression ratio & log2 decode speed."""
    return round(float(ratio) * (1.0 + math.log2(max(float(decode_mbps), 0.0) / 100.0 + 1.0)), 4)


def _inspect_lean_format(
    root_dir: Path,
    golden_json: Path,
    audit_lean: Path,
) -> dict[str, Any]:
    """Audit Lean 4 source files & golden vector suite without modifying anything."""
    lean_files: list[Path] = []
    if root_dir.exists():
        for p in sorted(root_dir.rglob("*.lean")):
            if ".lake" in p.parts:
                continue
            lean_files.append(p)

    theorem_count = 0
    total_loc = 0
    sorry_hits = 0
    combined_src_sample: list[str] = []

    for lf in lean_files:
        try:
            txt = lf.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        total_loc += len(txt.splitlines())
        theorem_count += len(_THEOREM_RE.findall(txt))
        # Ignore comments mentioning sorryAx when checking for proof holes
        code_only = re.sub(r"/-.*?-/", "", txt, flags=re.DOTALL)
        code_only = re.sub(r"--.*", "", code_only)
        sorry_hits += len(_SORRY_RE.findall(code_only))
        combined_src_sample.append(txt[:4000])

    # Inspect golden_vectors.json
    num_vectors = 0
    num_malformed = 0
    raw_sum = 0
    packed_sum = 0
    if golden_json.exists():
        gv = json.loads(golden_json.read_text(encoding="utf-8"))
        vecs = gv.get("vectors", []) if isinstance(gv, dict) else gv
        num_vectors = len(vecs)
        if isinstance(gv, dict):
            num_malformed = len(gv.get("malformed", [])) + len(gv.get("mutations", []))
        for v in vecs:
            if not isinstance(v, dict):
                continue
            r_sz = int(v.get("raw_size", v.get("input_bytes", 0)) or 0)
            p_sz = int(v.get("zpk_size", v.get("frame_bytes", v.get("packed_bytes", 0))) or 0)
            if r_sz >= 64 and p_sz > 0:
                raw_sum += r_sz
                packed_sum += p_sz

    golden_ratio = round(raw_sum / packed_sum, 4) if packed_sum > 0 else 1.0
    has_audit = audit_lean.exists()
    sha = sha256_file(golden_json) if golden_json.exists() else (sha256_file(audit_lean) if has_audit else "")

    return {
        "lean_file_count": len(lean_files),
        "total_loc": total_loc,
        "theorem_count": theorem_count,
        "zero_sorry": sorry_hits == 0 and theorem_count > 0,
        "has_audit": has_audit,
        "golden_vectors": num_vectors,
        "malformed_vectors": num_malformed,
        "golden_ratio": golden_ratio,
        "sha256": sha,
        "sample_code": "\n".join(combined_src_sample)[:24000],
    }


def _map_wave2_codec(codec_name: str) -> tuple[str, str, str]:
    low = codec_name.lower()
    if any(k in low for k in ("zpk", "zenpack", "opus")):
        return "Claude Opus 5.6", "ZPK1 AVX-512", "island_opus"
    if any(k in low for k in ("as64", "astra")):
        return "GPT 6.3 Astra", "AS64 AVX-512", "island_astra"
    if any(k in low for k in ("neonz5", "z5pk", "neon")):
        return "Gemini Neon", "NeonZ5 AVX-512", "island_neon"
    if any(k in low for k in ("hybrid", "fused")):
        return "Hybrid-CrossPollinated", "Hybrid AVX-512", "island_hybrid"
    return "Baseline-Ref", codec_name, "island_baseline"


class CodecArenaAdapter(BaseArenaAdapter):
    arena_id = "codec_avx512"

    def __init__(self, blitz_root: str | Path = r"D:\tri-model-blitz") -> None:
        super().__init__(blitz_root)
        self.project_dir = self.blitz_root / "01-codec-lean4-avx512"
        self.bench_dir = self.project_dir / "bench"
        self.baselines_json = self.bench_dir / "baselines_zen5.json"

    def sync(self, archive: EvolutionaryArchive) -> AdapterSyncReport:
        archive.clear_arena_data(self.arena_id)

        candidates: list[CandidateRecord] = []
        matches: list[MatchRecord] = []
        bandit_events: list[BanditEvent] = []
        novelty_filter = NoveltyFilter(duplicate_threshold=0.05)
        notes: list[str] = []

        # ------------------------------------------------------------------
        # 1. Ingest real Zen 5 measured baselines (`bench/baselines_zen5.json`)
        # ------------------------------------------------------------------
        baseline_summaries: list[dict[str, Any]] = []
        if self.baselines_json.exists():
            bz = json.loads(self.baselines_json.read_text(encoding="utf-8"))
            seal = bz.get("metadata", {}).get("seal", sha256_file(self.baselines_json))
            for s in bz.get("summary", []):
                corpus = str(s["corpus"])
                codec = str(s["codec"])
                lvl = int(s["level"])
                ratio = float(s["ratio"])
                enc_med = float(s["encode_MB_s"]["median"])
                dec_med = float(s["decode_MB_s"]["median"])
                pscore = codec_pareto_score(ratio, dec_med)
                baseline_summaries.append(s)

                cid = stable_id(self.arena_id, "zen5_base", corpus, codec, lvl)
                rec = CandidateRecord(
                    candidate_id=cid,
                    arena_id=self.arena_id,
                    name=f"{codec}_L{lvl}_{corpus}",
                    generation=0,
                    island="island_baseline",
                    model_id="Baseline-Ref",
                    sub_model=f"{codec} L{lvl}",
                    parent_ids=[],
                    fitness=pscore,
                    secondary_metrics={
                        "corpus": corpus,
                        "codec": codec,
                        "level": lvl,
                        "ratio": round(ratio, 4),
                        "encode_MB_s": round(enc_med, 2),
                        "decode_MB_s": round(dec_med, 2),
                        "decode_iqr_MB_s": round(float(s["decode_MB_s"].get("iqr", 0.0)), 2),
                        "original_bytes": int(s["original_bytes"]),
                        "compressed_bytes": int(s["compressed_bytes"]),
                        "is_slice_record": corpus != "silesia",
                    },
                    descriptors={
                        "ratio": round(ratio, 4),
                        "decode_mbps": round(dec_med, 2),
                    },
                    verified=True,
                    verification_stage="hardware_zen5_sealed",
                    strategy_tags=[f"baseline_{codec}", f"corpus_{corpus}"],
                    cross_domain_inspirations=[f"zen5_{codec}_baseline"],
                    code_path=str(self.baselines_json),
                    artifact_sha256=seal,
                    diff_summary=(
                        f"Zen 5 CPU-0 sealed baseline `{codec}` L{lvl} on {corpus}: "
                        f"ratio={ratio:.4f}x, enc={enc_med:.1f} MB/s, dec={dec_med:.1f} MB/s."
                    ),
                    marginal_gain=0.0,
                )
                nov, is_dup = novelty_filter.score_and_register(
                    rec, inline_code=json.dumps({"codec": codec, "lvl": lvl, "corpus": corpus, "r": round(ratio, 2)})
                )
                rec.novelty_score = nov
                rec.is_duplicate = is_dup
                candidates.append(rec)
            notes.append(f"Ingested {len(baseline_summaries)} Zen 5 hardware-sealed baseline rows (Silesia + Holdout).")

        # ------------------------------------------------------------------
        # 2. Ingest Wave 1 Lean 4 Formally Verified Formats (ZPK1, AS64, NeonZ5)
        # ------------------------------------------------------------------
        lean_specs = [
            {
                "key": "zpk1",
                "name": "ZPK1_lean4_verified",
                "model_id": "Claude Opus 5.6",
                "sub_model": "ZPK1 (ZenPack v1)",
                "island": "island_opus",
                "root": self.project_dir / "lean" / "ZenPack",
                "golden": self.project_dir / "lean" / "golden_vectors.json",
                "audit": self.project_dir / "lean" / "ZenPack" / "Audit.lean",
                "tags": ["lean4_zero_sorry", "64lane_byte_rans", "separated_fixed_stride_lz", "avx512_vbmi"],
                "insps": ["interleaved_rans_zmm", "formal_roundtrip_proof"],
                "arch_note": "64-lane byte-renormalized rANS + separated fixed-stride LZ77 streams; 12 ZMM resident LUTs.",
            },
            {
                "key": "as64",
                "name": "AS64_lean4_verified",
                "model_id": "GPT 6.3 Astra",
                "sub_model": "AS64 (Six-Plane LZ)",
                "island": "island_astra",
                "root": self.project_dir / "competitors" / "astra_lean",
                "golden": self.project_dir / "competitors" / "astra_lean" / "golden_vectors.json",
                "audit": self.project_dir / "competitors" / "astra_lean" / "Audit.lean",
                "tags": ["lean4_zero_sorry", "six_plane_soa_lz", "zmm_64_control_bytes", "overlapping_match_proof"],
                "insps": ["six_plane_simd_decoupling", "formal_roundtrip_proof"],
                "arch_note": "Six-plane LZ block format with 64-byte ZMM control vectors and split hi/lo distance planes.",
            },
            {
                "key": "neonz5",
                "name": "NeonZ5_lean4_verified",
                "model_id": "Gemini Neon",
                "sub_model": "NeonZ5 (Z5PK v1)",
                "island": "island_neon",
                "root": self.project_dir / "competitors" / "neon_lean",
                "golden": self.project_dir / "competitors" / "neon_lean" / "golden_vectors.json",
                "audit": self.project_dir / "competitors" / "neon_lean" / "Audit.lean",
                "tags": ["lean4_zero_sorry", "32lane_dual_zmm_rans", "4column_soa_lz", "vpermb_periodic_rle"],
                "insps": ["vpermb_periodic_expansion", "formal_roundtrip_proof"],
                "arch_note": "32-way Dual-ZMM AVX-512 rANS + 4-column SOA LZ + VPERMB periodic RLE with zero-sorry proofs.",
            },
        ]

        lean_records: dict[str, tuple[CandidateRecord, dict[str, Any]]] = {}
        for sp in lean_specs:
            if not sp["root"].exists():
                continue
            audit = _inspect_lean_format(sp["root"], sp["golden"], sp["audit"])
            # Wave 1 formal readiness + golden-vector ratio score (clearly separated from Wave 2 hardware MB/s)
            formal_score = codec_pareto_score(audit["golden_ratio"], 0.0)
            cid = stable_id(self.arena_id, "lean4_wave1", sp["key"])

            # Marginal gain for Wave 1: formal completeness (zero-sorry + audit + golden coverage)
            wave1_gain = round(
                (0.5 if audit["zero_sorry"] else 0.0)
                + (0.2 if audit["has_audit"] else 0.0)
                + min(0.3, audit["golden_vectors"] / 100.0 + audit["malformed_vectors"] / 100.0),
                4,
            )

            rec = CandidateRecord(
                candidate_id=cid,
                arena_id=self.arena_id,
                name=sp["name"],
                generation=0,
                island=sp["island"],
                model_id=sp["model_id"],
                sub_model=sp["sub_model"],
                parent_ids=[],
                fitness=formal_score,
                secondary_metrics={
                    "wave": 1,
                    "ratio": audit["golden_ratio"],
                    "decode_MB_s": 0.0,
                    "encode_MB_s": 0.0,
                    "lean_file_count": audit["lean_file_count"],
                    "theorem_count": audit["theorem_count"],
                    "total_loc": audit["total_loc"],
                    "zero_sorry": audit["zero_sorry"],
                    "golden_vectors": audit["golden_vectors"],
                    "malformed_vectors": audit["malformed_vectors"],
                    "is_slice_record": False,
                },
                descriptors={
                    "ratio": audit["golden_ratio"],
                    "decode_mbps": 0.0,  # Placed cleanly in the "Formal Spec" row of MAP-Elites!
                },
                verified=audit["zero_sorry"] and audit["has_audit"],
                verification_stage="formal_lean4",
                strategy_tags=list(sp["tags"]),
                cross_domain_inspirations=list(sp["insps"]),
                code_path=str(sp["audit"]),
                artifact_sha256=audit["sha256"],
                diff_summary=(
                    f"{sp['sub_model']} Lean 4 verified ({audit['theorem_count']} theorems, "
                    f"{audit['golden_vectors']} golden + {audit['malformed_vectors']} negative vectors, "
                    f"zero_sorry={audit['zero_sorry']}). {sp['arch_note']}"
                ),
                marginal_gain=wave1_gain,
            )
            nov, is_dup = novelty_filter.score_and_register(rec, inline_code=audit["sample_code"])
            rec.novelty_score = nov
            rec.is_duplicate = is_dup
            candidates.append(rec)
            lean_records[sp["key"]] = (rec, audit)

            bandit_events.append(
                BanditEvent(
                    event_id=stable_id(self.arena_id, "bandit", "model", cid),
                    arena_id=self.arena_id,
                    generation=0,
                    arm_type="model",
                    arm_name=sp["model_id"],
                    reward=wave1_gain,
                    candidate_id=cid,
                    notes=f"Wave 1 Lean 4 formal verification ({sp['sub_model']})",
                )
            )
            for tag in sp["tags"]:
                bandit_events.append(
                    BanditEvent(
                        event_id=stable_id(self.arena_id, "bandit", "hyp", cid, tag),
                        arena_id=self.arena_id,
                        generation=0,
                        arm_type="hypothesis_family",
                        arm_name=tag,
                        reward=wave1_gain,
                        candidate_id=cid,
                        notes=f"{sp['sub_model']} formal spec tag",
                    )
                )

        # Pairwise Wave 1 Lean 4 Formal Verification Suite matches across ZPK1, AS64, NeonZ5
        lean_keys = sorted(lean_records.keys())
        for i in range(len(lean_keys)):
            for j in range(i + 1, len(lean_keys)):
                ka, kb = lean_keys[i], lean_keys[j]
                ra, aa = lean_records[ka]
                rb, ab = lean_records[kb]
                # Objective, measurable formal verification suite dimensions
                suite_checks = [
                    ("zero_sorry_roundtrip", float(aa["zero_sorry"]), float(ab["zero_sorry"])),
                    ("golden_vector_breadth", float(aa["golden_vectors"] + aa["malformed_vectors"]), float(ab["golden_vectors"] + ab["malformed_vectors"])),
                    ("proven_theorem_coverage", float(aa["theorem_count"]), float(ab["theorem_count"])),
                    ("golden_ratio", float(aa["golden_ratio"]), float(ab["golden_ratio"])),
                ]
                for metric_name, va, vb in suite_checks:
                    outcome = 1.0 if va > vb else (0.0 if va < vb else 0.5)
                    matches.append(
                        MatchRecord(
                            match_id=stable_id(self.arena_id, "wave1_lean", metric_name, ka, kb),
                            arena_id=self.arena_id,
                            instance_id=f"lean4_{metric_name}",
                            match_type="benchmark_h2h",
                            player_a=ra.model_id,
                            player_b=rb.model_id,
                            score_a=va,
                            score_b=vb,
                            outcome=outcome,
                            weight=0.35,  # Provisional Wave 1 formal-spec weight until Wave 2 AVX-512 lands
                            generation=0,
                            candidate_a_id=ra.candidate_id,
                            candidate_b_id=rb.candidate_id,
                            metadata={"wave": 1, "metric": metric_name},
                        )
                    )

        # ------------------------------------------------------------------
        # 3. Auto-wired Wave 2 C++20/AVX-512 Referee JSON Ingestion
        # ------------------------------------------------------------------
        wave2_count = 0
        if self.bench_dir.exists():
            wave2_files = sorted(
                list(self.bench_dir.glob("wave2_*.json"))
                + list(self.bench_dir.glob("competitors_*.json"))
                + list(self.bench_dir.glob("referee_*.json"))
            )
            best_base_by_corpus: dict[str, float] = {}
            for s in baseline_summaries:
                c = str(s["corpus"])
                ps = codec_pareto_score(float(s["ratio"]), float(s["decode_MB_s"]["median"]))
                best_base_by_corpus[c] = max(best_base_by_corpus.get(c, 0.0), ps)

            wave2_by_corpus_model: dict[str, dict[str, CandidateRecord]] = {}
            for wf in wave2_files:
                try:
                    wdata = json.loads(wf.read_text(encoding="utf-8"))
                except Exception:
                    continue
                for s in wdata.get("summary", []):
                    codec = str(s.get("codec", ""))
                    corpus = str(s.get("corpus", "silesia"))
                    lvl = int(s.get("level", 1))
                    ratio = float(s["ratio"])
                    dec_med = float(s["decode_MB_s"]["median"])
                    enc_med = float(s["encode_MB_s"]["median"])
                    model_id, sub_model, island = _map_wave2_codec(codec)
                    pscore = codec_pareto_score(ratio, dec_med)
                    cid = stable_id(self.arena_id, "wave2", wf.name, corpus, codec, lvl)
                    ref_ps = best_base_by_corpus.get(corpus, 15.0)
                    gain = round(max(0.0, pscore / max(ref_ps, 1e-6)), 4)

                    rec = CandidateRecord(
                        candidate_id=cid,
                        arena_id=self.arena_id,
                        name=f"{codec}_L{lvl}_{corpus}",
                        generation=1,
                        island=island,
                        model_id=model_id,
                        sub_model=f"{sub_model} L{lvl}",
                        parent_ids=[],
                        fitness=pscore,
                        secondary_metrics={
                            "wave": 2,
                            "corpus": corpus,
                            "codec": codec,
                            "level": lvl,
                            "ratio": round(ratio, 4),
                            "encode_MB_s": round(enc_med, 2),
                            "decode_MB_s": round(dec_med, 2),
                            "is_slice_record": corpus != "silesia",
                        },
                        descriptors={"ratio": round(ratio, 4), "decode_mbps": round(dec_med, 2)},
                        verified=True,
                        verification_stage="hardware_zen5_sealed",
                        strategy_tags=["wave2_avx512", f"codec_{codec.lower()}"],
                        cross_domain_inspirations=["zen5_avx512_vbmi"],
                        code_path=str(wf),
                        artifact_sha256=sha256_file(wf),
                        diff_summary=f"Wave 2 Zen 5 AVX-512 {codec} L{lvl} on {corpus}: {ratio:.3f}x @ {dec_med:.1f} MB/s.",
                        marginal_gain=gain,
                    )
                    nov, is_dup = novelty_filter.score_and_register(rec, inline_code=json.dumps(rec.secondary_metrics))
                    rec.novelty_score = nov
                    rec.is_duplicate = is_dup
                    candidates.append(rec)
                    wave2_count += 1

                    slot = wave2_by_corpus_model.setdefault(corpus, {})
                    if model_id not in slot or rec.fitness > slot[model_id].fitness:
                        slot[model_id] = rec

                    if model_id != "Baseline-Ref":
                        bandit_events.append(
                            BanditEvent(
                                event_id=stable_id(self.arena_id, "bandit", "wave2", cid),
                                arena_id=self.arena_id,
                                generation=1,
                                arm_type="model",
                                arm_name=model_id,
                                reward=gain,
                                candidate_id=cid,
                                notes=f"Wave 2 {codec} L{lvl} on {corpus}: pareto={pscore:.2f}",
                            )
                        )

            # Pairwise Wave 2 matches across codecs & vs best Zen 5 baseline per corpus
            for corpus, mmap in wave2_by_corpus_model.items():
                mlist = sorted(mmap.keys())
                for i in range(len(mlist)):
                    for j in range(i + 1, len(mlist)):
                        ma, mb = mlist[i], mlist[j]
                        ca, cb = mmap[ma], mmap[mb]
                        outcome = 1.0 if ca.fitness > cb.fitness else (0.0 if ca.fitness < cb.fitness else 0.5)
                        matches.append(
                            MatchRecord(
                                match_id=stable_id(self.arena_id, "wave2_h2h", corpus, ma, mb),
                                arena_id=self.arena_id,
                                instance_id=f"wave2_{corpus}",
                                match_type="pareto_dominance",
                                player_a=ma,
                                player_b=mb,
                                score_a=ca.fitness,
                                score_b=cb.fitness,
                                outcome=outcome,
                                weight=1.0,
                                generation=1,
                                candidate_a_id=ca.candidate_id,
                                candidate_b_id=cb.candidate_id,
                                metadata={"corpus": corpus, "wave": 2},
                            )
                        )
                ref_ps = best_base_by_corpus.get(corpus, 0.0)
                if ref_ps > 0:
                    for ma, ca in mmap.items():
                        if ma == "Baseline-Ref":
                            continue
                        outcome = 1.0 if ca.fitness > ref_ps else (0.0 if ca.fitness < ref_ps else 0.5)
                        matches.append(
                            MatchRecord(
                                match_id=stable_id(self.arena_id, "wave2_vs_base", corpus, ma),
                                arena_id=self.arena_id,
                                instance_id=f"wave2_{corpus}_vs_zen5_sota",
                                match_type="pareto_dominance",
                                player_a=ma,
                                player_b="Baseline-Ref",
                                score_a=ca.fitness,
                                score_b=ref_ps,
                                outcome=outcome,
                                weight=1.0,
                                generation=1,
                                candidate_a_id=ca.candidate_id,
                                metadata={"corpus": corpus, "wave": 2},
                            )
                        )

        notes.append(
            f"Ingested {len(lean_records)} Lean 4 verified Wave 1 formats (ZPK1, AS64, NeonZ5) "
            f"and {wave2_count} Wave 2 AVX-512 referee rows."
        )

        c_count = archive.upsert_candidates_bulk(candidates)
        m_count = archive.upsert_matches_bulk(matches)
        b_count = archive.upsert_bandit_events_bulk(bandit_events)

        # Generation snapshots
        silesia_and_lean = [c for c in candidates if not c.secondary_metrics.get("is_slice_record")]
        for gen in sorted({c.generation for c in silesia_and_lean}):
            pool = [c for c in silesia_and_lean if c.generation <= gen]
            best = max(pool, key=lambda c: c.fitness)
            grid = build_grid_for_arena(self.arena_id, direction="maximize", candidates=pool)
            archive.upsert_generation_snapshot(
                GenerationSnapshot(
                    snapshot_id=stable_id(self.arena_id, "snap", gen),
                    arena_id=self.arena_id,
                    generation=gen,
                    best_fitness=best.fitness,
                    champion_id=best.candidate_id,
                    champion_model=best.model_id,
                    qd_score=round(grid.qd_score, 4),
                    coverage=round(grid.coverage, 4),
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
            notes=notes,
            extra={
                "wave1_lean_formats": list(lean_records.keys()),
                "wave2_entries": wave2_count,
                "zen5_baseline_rows": len(baseline_summaries),
            },
        )
