"""Cross-Domain Prompt & Crossover Sampler (AlphaEvolve + ShinkaEvolve).

Reads:
  - Persistent EvolutionaryArchive + MAP-Elites grid
  - Island Champions & Rival Island Migrants (cross-pollination)
  - Cross-Domain Literature Cards from `research/scout_*.md` (READ-ONLY!)

Emits structured Gen-K Mutation & Crossover Briefs to `prompts/gen_{k}_{island}.md`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import random
import re
from typing import Any, Sequence

from .archive import ArenaSpec, CandidateRecord, EvolutionaryArchive, utc_now_iso
from .elo_bandit import UCB1Bandit
from .map_elites import MAPElitesGrid, build_grid_for_arena


@dataclass
class LiteratureCard:
    card_id: str
    title: str
    source_file: str
    domain: str
    mechanism: str
    target_arenas: list[str] = field(default_factory=list)
    tags: list[str] = field(default_factory=list)


@dataclass
class SampledBrief:
    arena_id: str
    generation: int
    island: str
    model_id: str
    output_path: Path
    parent_champion_id: str | None
    migrant_champion_id: str | None
    injected_mechanisms: list[str]
    markdown: str


ISLAND_TO_MODEL: dict[str, str] = {
    "island_opus": "Claude Opus 5.6",
    "island_astra": "GPT 6.3 Astra",
    "island_neon": "Gemini Neon",
    "island_hybrid": "Hybrid-CrossPollinated",
}

# Built-in cross-domain seed mechanisms (merged with & superseded by research/scout_*.md whenever present)
SEED_LITERATURE_CARDS: list[LiteratureCard] = [
    LiteratureCard(
        card_id="seed_vqcc_windowed_qrom",
        title="Windowed SelectSwap + Measurement-Based Phase Feedback Uncomputation",
        source_file="builtin:quantum_compilation",
        domain="quantum_compilation",
        mechanism=(
            "Fuse Gidney windowed arithmetic with base-4 normalization and measurement-based "
            "phase-feedback uncomputation (canceling sign corrections symbolically across QROM "
            "addresses) to simultaneously cut Q_peak and N_Toffoli."
        ),
        target_arenas=["vqcc_invsqrt"],
        tags=["windowed_arithmetic", "phase_feedback", "selectswap_tradeoff"],
    ),
    LiteratureCard(
        card_id="seed_vqcc_remes_asymmetric",
        title="Asymmetric Guard-Bit Allocation with Lattice-Rounded Remez Polynomials",
        source_file="builtin:approximation_theory",
        domain="numerical_analysis",
        mechanism=(
            "Replace uniform fixed-point rounding with integer-lattice (LLL/CVP) minimax coefficient "
            "rounding tailored to the 2^-24 relative error envelope, trading excess error margin at "
            "large x for 2-3 fewer mantissa bits in the inner Horner multiplier."
        ),
        target_arenas=["vqcc_invsqrt"],
        tags=["lll_remez_quantization", "asymmetric_guard_bits", "minimax_horner"],
    ),
    LiteratureCard(
        card_id="seed_vqcc_karatsuba_pebble",
        title="Bennett Reversible Pebbling Schedule over Piecewise Quadratic Evaluation",
        source_file="builtin:reversible_pebbling",
        domain="complexity_theory",
        mechanism=(
            "Model intermediate register lifetimes as a DAG pebbling game minimizing peak_qubits * "
            "toffoli_volume directly rather than greedy eager uncomputation."
        ),
        target_arenas=["vqcc_invsqrt"],
        tags=["reversible_pebbling", "spacetime_coopt"],
    ),
    LiteratureCard(
        card_id="seed_santa_egraph_equality",
        title="E-Graph Equality Saturation + Commutative Register-Renaming Peephole",
        source_file="builtin:compiler_superopt",
        domain="compiler_optimization",
        mechanism=(
            "Represent straight-line arithmetic DAGs in an e-graph with algebraic rewrites "
            "(distributivity, factoring a*b + a*c -> a*(b+c), common difference extraction) and "
            "extract minimum-instruction schedules under exact register-pressure constraints."
        ),
        target_arenas=["santa_2026"],
        tags=["egraph_saturation", "algebraic_factoring", "register_pressure_ilp"],
    ),
    LiteratureCard(
        card_id="seed_santa_brauer_chain",
        title="Multi-Target Addition-Subtraction-Division Vector Chain (Olivos / Bos-Coster)",
        source_file="builtin:number_theory",
        domain="algorithmic_number_theory",
        mechanism=(
            "Use Bos-Coster / Olivos vector addition-chain reduction jointly across all target "
            "integers in a puzzle, augmented with exact quotient-remainder division shortcuts "
            "and register-live-range-aware LNS local destruction/re-synthesis."
        ),
        target_arenas=["santa_2026"],
        tags=["bos_coster_vector_chain", "division_shortcut", "lns_resynthesis"],
    ),
    LiteratureCard(
        card_id="seed_codec_avx512_vpermb",
        title="AVX-512 VPERMB 64-Byte Branchless Match Expansion + 4-Way Interleaved tANS/rANS",
        source_file="builtin:simd_codecs",
        domain="systems_compression",
        mechanism=(
            "Decouple LZ match parsing from entropy decoding using 64-byte aligned SIMD control "
            "streams and 4-way/8-way interleaved rANS/tANS states decoded purely in ZMM registers "
            "via VPERMB/VPCOMPRESSB/VGF2P8AFFINEQB with zero branch mispredictions."
        ),
        target_arenas=["codec_avx512"],
        tags=["avx512_vpermb", "interleaved_rans", "branchless_lz"],
    ),
    LiteratureCard(
        card_id="seed_codec_optimal_parsing",
        title="Backward DP Optimal Match Parsing with Hybrid Literal-Run & Repeat-Offset Coding",
        source_file="builtin:data_compression",
        domain="information_theory",
        mechanism=(
            "Compute bit-exact price-weighted shortest paths over the LZ suffix-array match graph "
            "using a 3-slot LRU repeat-offset cache while maintaining the Lean 4 verified decoder "
            "bitstream invariants unchanged."
        ),
        target_arenas=["codec_avx512"],
        tags=["backward_dp_parsing", "lru_repeat_offsets", "lean4_verified_format"],
    ),
    LiteratureCard(
        card_id="seed_frontier_palindromic_splitting",
        title="Palindromic Yoshida/Blanes-Moan Processed Symplectic Splitting",
        source_file="builtin:geometric_integration",
        domain="frontier_science",
        mechanism=(
            "Use a processed symmetric composition P o K o P^-1 where the kernel K minimizes "
            "effective error constants per force evaluation and processor P is applied only at "
            "output timestamps."
        ),
        target_arenas=["symplectic_integrator"],
        tags=["processed_symplectic", "palindromic_splitting"],
    ),
    LiteratureCard(
        card_id="seed_frontier_mirror_descent",
        title="Entropic Mirror Descent + Exact Rational Rounding for Autoconvolution Bounds",
        source_file="builtin:additive_combinatorics",
        domain="frontier_science",
        mechanism=(
            "Optimize non-negative step-function weights via FFT-accelerated exponentiated gradient "
            "against the smoothed L_inf autoconvolution norm, followed by exact rational projection "
            "for a zero-float-error certificate."
        ),
        target_arenas=["autocorrelation_ineq"],
        tags=["fft_mirror_descent", "exact_rational_certificate"],
    ),
]


class PromptSampler:
    """AlphaEvolve + ShinkaEvolve cross-domain mutation and crossover prompt generator."""

    def __init__(
        self,
        archive: EvolutionaryArchive,
        arena_root: str | Path,
        *,
        bandit: UCB1Bandit | None = None,
    ) -> None:
        self.archive = archive
        self.arena_root = Path(arena_root)
        self.research_dir = self.arena_root / "research"
        self.prompts_dir = self.arena_root / "prompts"
        self.bandit = bandit or UCB1Bandit()

    # ------------------------------------------------- Literature Card Loading
    def load_literature_cards(self, arena_id: str | None = None) -> list[LiteratureCard]:
        """Read `research/scout_*.md` (READ-ONLY) and merge with seed literature cards."""
        cards: list[LiteratureCard] = []

        if self.research_dir.exists() and self.research_dir.is_dir():
            for md_path in sorted(self.research_dir.glob("scout_*.md")):
                try:
                    text = md_path.read_text(encoding="utf-8", errors="ignore")
                except OSError:
                    continue
                cards.extend(self._parse_scout_markdown(md_path, text))

        cards.extend(SEED_LITERATURE_CARDS)

        if arena_id is not None:
            matched = [c for c in cards if (not c.target_arenas) or (arena_id in c.target_arenas)]
            return matched if matched else cards
        return cards

    @staticmethod
    def _parse_scout_markdown(md_path: Path, text: str) -> list[LiteratureCard]:
        """Extract mechanism cards from ## / ### sections of a scout_*.md report."""
        cards: list[LiteratureCard] = []
        sections = re.split(r"(?m)^#{2,3}\s+", text)
        file_lower = md_path.name.lower()

        inferred_arenas: list[str] = []
        if any(k in file_lower for k in ("codec", "compress", "avx", "simd", "lz", "rans")):
            inferred_arenas.append("codec_avx512")
        if any(k in file_lower for k in ("vqcc", "quantum", "qrom", "toffoli", "invsqrt")):
            inferred_arenas.append("vqcc_invsqrt")
        if any(k in file_lower for k in ("santa", "chain", "egraph", "calc", "comb")):
            inferred_arenas.append("santa_2026")

        for idx, block in enumerate(sections[1:], start=1):
            lines = [ln.strip() for ln in block.splitlines() if ln.strip()]
            if not lines:
                continue
            heading = lines[0].strip("#*` ")
            body = " ".join(lines[1:6])[:420].strip()
            if len(heading) < 4 or len(body) < 20:
                continue
            low = (heading + " " + body).lower()
            targets = list(inferred_arenas)
            if not targets:
                if any(w in low for w in ("quantum", "toffoli", "qrom", "qubit", "phase")):
                    targets.append("vqcc_invsqrt")
                if any(w in low for w in ("codec", "avx-512", "avx512", "rans", "tans", "lz77", "silesia")):
                    targets.append("codec_avx512")
                if any(w in low for w in ("addition chain", "santa", "peephole", "e-graph", "dag", "register")):
                    targets.append("santa_2026")
            slug = re.sub(r"[^a-z0-9]+", "_", heading.lower()).strip("_")[:40]
            cards.append(
                LiteratureCard(
                    card_id=f"scout:{md_path.stem}:{idx}",
                    title=heading,
                    source_file=str(md_path),
                    domain="cross_domain_scout",
                    mechanism=body,
                    target_arenas=targets,
                    tags=[slug] if slug else [],
                )
            )
        return cards

    # ------------------------------------------------------- Bottleneck Mining
    @staticmethod
    def _format_bottlenecks(arena: ArenaSpec, parent: CandidateRecord | None) -> list[str]:
        if parent is None:
            return ["No verified parent on this island yet — establish a clean Gen-K baseline first."]
        lines: list[str] = []
        m = parent.secondary_metrics
        if arena.arena_id == "vqcc_invsqrt":
            q = m.get("Q_peak")
            tof = m.get("N_Toffoli")
            rot = m.get("N_rot_nonclifford", m.get("N_rot"))
            err_ratio = m.get("worst_err_to_tol_ratio", m.get("max_err_over_tol"))
            lines.append(f"Current verified C_fusion = `{parent.fitness:,.2f}` (lower is better; Google Ref = `2,076,774`).")
            if q is not None and tof is not None:
                lines.append(f"Spacetime breakdown: `Q_peak={q}`, `N_Toffoli={tof}`, `N_rot={rot}` -> reducing either `Q_peak` by 10% or `N_Toffoli` by 10% cuts C_fusion directly.")
            if err_ratio is not None:
                lines.append(f"Error budget utilization: `max_err / tol = {float(err_ratio):.4f}` (headroom available if < 0.85; tight margin if > 0.90).")
        elif arena.arena_id == "santa_2026":
            lines.append(f"Current verified 200-puzzle total = `{parent.fitness:,.0f}` ops (Baseline = `197,022`).")
            fam_ops = m.get("family_ops")
            if isinstance(fam_ops, dict) and fam_ops:
                worst = sorted(fam_ops.items(), key=lambda kv: -kv[1])[:3]
                worst_str = ", ".join(f"`{k}`: {v:,} ops" for k, v in worst)
                lines.append(f"Top bottleneck families consuming the most ops: {worst_str}.")
        elif arena.arena_id == "codec_avx512":
            ratio = m.get("ratio", parent.descriptors.get("ratio"))
            dec = m.get("decode_MB_s", parent.descriptors.get("decode_mbps"))
            lines.append(f"Current Pareto score = `{parent.fitness:.3f}` (`ratio={ratio}`, `decode_MB/s={dec}`, stage=`{parent.verification_stage}`).")
            lines.append("Zen 5 target frontier to beat: `misa77 L3` (`2.35x @ 5,257 MB/s`), `misa77 L13` (`4.04x @ 1,582 MB/s`), `zstd L3` (`3.20x @ 594 MB/s`).")
        else:
            lines.append(f"Current verified `{arena.objective_name}` = `{parent.fitness}` ({arena.direction}).")
        return lines

    # ------------------------------------------------------- Main Gen-K Briefs
    def sample_generation_briefs(
        self,
        arena_id: str,
        generation: int,
        *,
        islands: Sequence[str] = ("island_opus", "island_astra", "island_neon"),
        write_files: bool = True,
        seed: int = 2026,
    ) -> list[SampledBrief]:
        arena = self.archive.get_arena(arena_id)
        if arena is None:
            raise ValueError(f"Unknown arena_id: {arena_id!r}")

        all_cands = self.archive.list_candidates(arena_id=arena_id, verified_only=True)
        primary_cands = [c for c in all_cands if not c.secondary_metrics.get("is_slice_record", False)]
        grid_pool = primary_cands if primary_cands else all_cands
        grid = build_grid_for_arena(arena_id, direction=arena.direction, candidates=grid_pool)
        global_champ = self.archive.get_arena_champion(arena_id, exclude_baselines=True)
        bandit_events = self.archive.list_bandit_events(arena_id=arena_id)
        lit_cards = self.load_literature_cards(arena_id=arena_id)

        rng = random.Random(seed + generation * 97)
        briefs: list[SampledBrief] = []

        if write_files:
            self.prompts_dir.mkdir(parents=True, exist_ok=True)

        for idx, island in enumerate(islands):
            model_id = ISLAND_TO_MODEL.get(island, island)
            parent = self.archive.get_arena_champion(arena_id, island=island, verified_only=True)
            migrant = grid.sample_migrant(exclude_island=island, rng=random.Random(seed + generation * 31 + idx))
            if migrant is None and global_champ is not None and global_champ.island != island:
                migrant = global_champ

            # Select 2 unexplored (or highest-UCB1) cross-domain literature mechanisms
            island_cands = [c for c in all_cands if c.island == island]
            used_tags = {
                t.lower()
                for c in island_cands
                for t in (c.strategy_tags + c.cross_domain_inspirations)
            }
            unexplored = [
                card for card in lit_cards
                if not any(t.lower() in used_tags for t in card.tags)
            ]
            pool = unexplored if len(unexplored) >= 2 else lit_cards
            # Score pool via UCB1 hypothesis bandit
            hyp_stats = {
                st.arm_name: st.ucb_score
                for st in self.bandit.evaluate(
                    bandit_events,
                    arm_type="hypothesis_family",
                    candidate_arms=[c.card_id for c in pool],
                )
            }
            # Break equal UCB1 scores pseudo-randomly (deterministic per seed/gen/island)
            # instead of alphabetically by card_id so every scout dossier gets fair sampling.
            tie_rng = random.Random(seed + generation * 131 + idx * 17)
            tie_keys = {c.card_id: tie_rng.random() for c in pool}
            ranked_cards = sorted(
                pool,
                key=lambda c: (
                    -hyp_stats.get(c.card_id, 1.0),
                    0 if c.source_file.startswith("D:") or "scout_" in c.source_file else 1,
                    tie_keys[c.card_id],
                ),
            )
            # Offset deterministically per island so sibling islands explore complementary mechanisms
            chosen: list[LiteratureCard] = []
            if ranked_cards:
                start = idx % len(ranked_cards)
                for offset in range(min(2, len(ranked_cards))):
                    chosen.append(ranked_cards[(start + offset) % len(ranked_cards)])

            md = self._render_brief_markdown(
                arena=arena,
                generation=generation,
                island=island,
                model_id=model_id,
                parent=parent,
                migrant=migrant,
                global_champ=global_champ,
                grid=grid,
                mechanisms=chosen,
            )

            out_path = self.prompts_dir / f"gen_{generation}_{arena_id}_{island}.md"
            if write_files:
                out_path.write_text(md, encoding="utf-8")

            briefs.append(
                SampledBrief(
                    arena_id=arena_id,
                    generation=generation,
                    island=island,
                    model_id=model_id,
                    output_path=out_path,
                    parent_champion_id=parent.candidate_id if parent else None,
                    migrant_champion_id=migrant.candidate_id if migrant else None,
                    injected_mechanisms=[c.title for c in chosen],
                    markdown=md,
                )
            )
        return briefs

    def _render_brief_markdown(
        self,
        *,
        arena: ArenaSpec,
        generation: int,
        island: str,
        model_id: str,
        parent: CandidateRecord | None,
        migrant: CandidateRecord | None,
        global_champ: CandidateRecord | None,
        grid: MAPElitesGrid,
        mechanisms: Sequence[LiteratureCard],
    ) -> str:
        bottlenecks = self._format_bottlenecks(arena, parent)
        anti_hack = arena.referee_spec.get("anti_hack", [])

        lines: list[str] = [
            f"# AlphaEvolve Gen-{generation} Mutation & Crossover Brief — `{arena.arena_id}` / `{island}`",
            "",
            f"- **Target Model / Island**: `{model_id}` (`{island}`)",
            f"- **Arena**: {arena.title} (`{arena.domain}`)",
            f"- **Objective**: `{arena.objective_name}` (**{arena.direction}**)",
            f"- **MAP-Elites Archive Status**: {grid.occupied_cells}/{grid.total_cells} cells ({grid.coverage*100:.1f}% coverage, QD-score={grid.qd_score:.2f})",
            f"- **Generated (UTC)**: `{utc_now_iso()}`",
            "",
            "---",
            "",
            "## 1. Your Island Parent Champion & Bottlenecks",
        ]
        if parent is not None:
            lines.extend([
                f"- **Candidate**: `{parent.name}` (id=`{parent.candidate_id}`, gen={parent.generation})",
                f"- **Verified Fitness**: `{parent.fitness:,.4f}` (`{parent.verification_stage}`)",
                f"- **Artifact Path**: `{parent.code_path or 'N/A'}`",
                f"- **SHA-256 Receipt**: `{parent.artifact_sha256[:16] + '...' if parent.artifact_sha256 else 'N/A'}`",
                f"- **Strategy Tags**: {', '.join(f'`{t}`' for t in parent.strategy_tags) or 'none'}",
                f"- **Summary**: {parent.diff_summary or 'Initial verified generation.'}",
            ])
        else:
            lines.append("- *No verified champion yet on this island. Build a verified Gen-K entry targeting an unoccupied MAP-Elites niche or beating the global champion.*")

        lines.append("")
        lines.append("### Diagnosed Bottlenecks")
        for b in bottlenecks:
            lines.append(f"- {b}")

        if global_champ is not None and (parent is None or global_champ.candidate_id != parent.candidate_id):
            lines.extend([
                "",
                f"> **Global Arena Champion to Beat**: `{global_champ.name}` by **{global_champ.model_id}** (`{global_champ.fitness:,.4f}`)",
            ])

        lines.extend([
            "",
            "---",
            "",
            "## 2. Rival Island Migrant Champion (Cross-Pollination)",
        ])
        if migrant is not None:
            lines.extend([
                f"- **Migrant Source**: `{migrant.name}` from **{migrant.model_id}** (`{migrant.island}`, gen={migrant.generation})",
                f"- **Verified Fitness**: `{migrant.fitness:,.4f}` | **Descriptors**: `{migrant.descriptors}`",
                f"- **Migrant Strategy Tags**: {', '.join(f'`{t}`' for t in migrant.strategy_tags) or 'none'}",
                f"- **Architectural Idea**: {migrant.diff_summary or 'Rival elite structure.'}",
                f"- **Crossover Directive**: Extract the strongest mechanism from `{migrant.name}` and hybridize it with your island's representation rather than cloning it verbatim (novelty score must exceed `0.08`).",
            ])
        else:
            lines.append("- *No rival island migrant available yet — focus on exploring an orthogonal region of the MAP-Elites descriptor grid.*")

        lines.extend([
            "",
            "---",
            "",
            "## 3. Unexplored Cross-Domain Literature Mechanisms (UCB1-Prioritized)",
        ])
        for i, card in enumerate(mechanisms, start=1):
            lines.extend([
                f"### Mechanism {i}: {card.title}",
                f"- **Origin**: `{card.domain}` (`{card.source_file}`)",
                f"- **Hypothesis**: {card.mechanism}",
                f"- **Tags**: {', '.join(f'`{t}`' for t in card.tags) or 'cross_domain'}",
                "",
            ])

        lines.extend([
            "---",
            "",
            "## 4. Strict Anti-Reward-Hacking & Read-Only Referee Contract",
            f"- **Official Referee**: `{arena.referee_spec.get('verifier') or arena.referee_spec.get('hardware_referee', 'Independent Arena Referee')}`",
            "- **Read-Only Isolation**: NEVER edit the referee harness, ground-truth test inputs, sealed holdout corpora, or rival islands' directories.",
            "- **Zero-Trust Verification**: Only outputs that pass independent cryptographic SHA-256 verification and replay are admitted to `arena_state.db`.",
            "- **Anti-Duplicate Novelty Gate**: Submissions are scored by `NoveltyFilter` (AST/structural cosine novelty); trivial parameter tweaks with novelty < `0.08` are flagged as duplicates.",
        ])
        for rule in anti_hack:
            lines.append(f"- **Arena Rule**: {rule}")

        lines.extend([
            "",
            "## 5. Deliverable Checklist",
            "1. Produce a clean diff/artifact inside your island workspace with explicit `parent_ids` provenance.",
            "2. Run the read-only verifier and save the JSON/CSV receipt.",
            f"3. Re-run `python arena_cli.py sync-all` to register Gen-{generation} into the MAP-Elites archive, recompute Bradley-Terry Elo, and refresh `dashboard/arena_dashboard.html`.",
            "",
        ])
        return "\n".join(lines)
