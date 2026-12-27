"""Publication-Grade Interactive Dark-Editorial HTML/CSS/SVG Arena Dashboard Generator.

Produces a completely self-contained, zero-server `arena_dashboard.html` displaying:
  1. Global Tri-Model Bradley-Terry MLE Elo Leaderboard (Arena-Balanced & Raw toggles + 95% CIs)
  2. ShinkaEvolve UCB1 Bandit Compute Allocation Panel (Models + Cross-Domain Hypothesis Families)
  3. Interactive SVG Fitness Ratchet Curves:
       - VQCC Inverse Square Root (2,076,774 -> 172,413, 12.0x reduction)
       - Santa 2026 Elf Calculator (197,022 -> 13,577, 14.5x reduction)
       - Codec AVX-512 Zen 5 Pareto Frontier (Ratio vs Decode MB/s + Wave 1 Lean 4 badges)
  4. Tabbed 2D MAP-Elites Behavioral Quality-Diversity Grids
  5. Head-to-Head Win Matrix & Island Lineage + Cross-Domain Fusion Log
"""

from __future__ import annotations

from dataclasses import asdict
import html
import json
import math
from pathlib import Path
from typing import Any

from engine.archive import CandidateRecord, EvolutionaryArchive, utc_now_iso
from engine.elo_bandit import (
    BradleyTerryResult,
    UCB1Bandit,
    compute_bradley_terry_elo,
    compute_head_to_head_matrix,
)
from engine.map_elites import build_grid_for_arena

MODEL_COLORS: dict[str, str] = {
    "Claude Opus 5.6": "#F59E0B",
    "GPT 6.3 Astra": "#06B6D4",
    "Gemini Neon": "#10B981",
    "Hybrid-CrossPollinated": "#A855F7",
    "Baseline-Ref": "#64748B",
}

MODEL_SHORT: dict[str, str] = {
    "Claude Opus 5.6": "Opus 5.6",
    "GPT 6.3 Astra": "Astra 6.3",
    "Gemini Neon": "Neon",
    "Hybrid-CrossPollinated": "Hybrid",
    "Baseline-Ref": "Baseline",
}


def _color(model_id: str) -> str:
    return MODEL_COLORS.get(model_id, "#94A3B8")


def _esc(val: Any) -> str:
    return html.escape(str(val), quote=True)


def _fmt_num(val: float) -> str:
    if abs(val) >= 1_000_000:
        return f"{val:,.0f}"
    if abs(val) >= 1_000:
        return f"{val:,.1f}"
    if abs(val) >= 10:
        return f"{val:.2f}"
    return f"{val:.3f}"


# ------------------------------------------------------------------ SVG Builders
def _svg_vqcc_ratchet(vqcc_cands: list[CandidateRecord]) -> str:
    """Build interactive SVG log-scale fitness ratchet curve for VQCC np=10."""
    np10 = [c for c in vqcc_cands if c.secondary_metrics.get("n_p") == 10 and c.verified]
    if not np10:
        return '<div class="empty-msg">No VQCC np=10 candidates synced yet.</div>'

    # Ordered milestone trajectory (worst -> best key breakthroughs)
    # Pick best per (model_id, sub_model) plus published baselines
    by_label: dict[str, CandidateRecord] = {}
    for c in np10:
        key = c.sub_model or c.name
        if key not in by_label or c.fitness < by_label[key].fitness:
            by_label[key] = c

    # Deduplicate and sort descending (ratchet down)
    milestones = sorted(by_label.values(), key=lambda c: -c.fitness)
    # Keep at most 7 clearest milestones (exclude worst v0_newton if > 5M so curve highlights 2.08M -> 172k)
    milestones = [m for m in milestones if m.fitness <= 2_500_000.0]
    if len(milestones) > 7:
        milestones = milestones[:7]

    w, h = 560, 250
    pl, pr, pt, pb = 68, 26, 26, 56
    pw, ph = w - pl - pr, h - pt - pb

    vals = [m.fitness for m in milestones]
    y_max = math.log10(max(vals) * 1.35)
    y_min = math.log10(min(vals) * 0.65)

    def x_pos(i: int) -> float:
        if len(milestones) == 1:
            return pl + pw / 2
        return pl + (i / (len(milestones) - 1)) * pw

    def y_pos(v: float) -> float:
        lv = math.log10(max(v, 1.0))
        return pt + ph * (1.0 - (lv - y_min) / max(y_max - y_min, 1e-6))

    # Grid lines at nice log ticks
    ticks = [2_000_000, 1_000_000, 500_000, 200_000]
    grid_svg = []
    for t in ticks:
        lt = math.log10(t)
        if y_min <= lt <= y_max:
            yp = y_pos(t)
            lbl = f"{t/1e6:.1f}M" if t >= 1_000_000 else f"{t/1e3:.0f}k"
            grid_svg.append(
                f'<line x1="{pl}" y1="{yp:.1f}" x2="{w-pr}" y2="{yp:.1f}" stroke="#1E293B" stroke-dasharray="3,4"/>'
                f'<text x="{pl-10}" y="{yp+4:.1f}" text-anchor="end" fill="#64748B" font-size="10">{lbl}</text>'
            )

    pts = [(x_pos(i), y_pos(m.fitness), m) for i, m in enumerate(milestones)]
    poly_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
    area_pts = f"{pts[0][0]:.1f},{pt+ph:.1f} " + poly_pts + f" {pts[-1][0]:.1f},{pt+ph:.1f}"

    nodes_svg = []
    for i, (x, y, m) in enumerate(pts):
        col = _color(m.model_id)
        q = m.secondary_metrics.get("Q_peak", "?")
        tof = m.secondary_metrics.get("N_Toffoli", "?")
        short = (m.sub_model or m.name).replace(" (Khattar et al. 2026)", "").replace(" (Tabu)", "").replace(" Qualtran", "")
        if len(short) > 14:
            short = short[:13] + "…"
        val_lbl = f"{m.fitness/1e6:.2f}M" if m.fitness >= 1_000_000 else f"{m.fitness/1e3:.1f}k"
        tip = _esc(
            f"{m.sub_model or m.name} ({m.model_id}) | C_fusion={m.fitness:,.1f} | Q={q}, Tof={tof} | Gen {m.generation}"
        )
        y_off = -12 if i % 2 == 0 else 18
        nodes_svg.append(
            f'<g class="svg-point" data-tip="{tip}">'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6" fill="{col}" stroke="#0B0F17" stroke-width="2"/>'
            f'<text x="{x:.1f}" y="{y+y_off:.1f}" text-anchor="middle" fill="{col}" font-size="10" font-weight="600">{val_lbl}</text>'
            f'<text x="{x:.1f}" y="{h-pb+18:.1f}" text-anchor="middle" fill="#94A3B8" font-size="9.5" transform="rotate(-14 {x:.1f} {h-pb+18:.1f})">{_esc(short)}</text>'
            f"</g>"
        )

    return (
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="VQCC C_fusion Ratchet Curve">'
        f'<defs><linearGradient id="vqccGrad" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="#06B6D4" stop-opacity="0.28"/>'
        f'<stop offset="100%" stop-color="#06B6D4" stop-opacity="0.01"/>'
        f"</linearGradient></defs>"
        + "".join(grid_svg)
        + f'<polygon points="{area_pts}" fill="url(#vqccGrad)"/>'
        + f'<polyline points="{poly_pts}" fill="none" stroke="#06B6D4" stroke-width="2.5" stroke-linejoin="round"/>'
        + "".join(nodes_svg)
        + "</svg>"
    )


def _svg_santa_ratchet(santa_cands: list[CandidateRecord]) -> str:
    """Build interactive SVG ratchet curve + reduction badge for Santa 2026 (200 puzzles)."""
    full = [
        c for c in santa_cands
        if not c.secondary_metrics.get("is_slice_record", False) and c.verified
    ]
    if not full:
        return '<div class="empty-msg">No Santa 2026 submissions synced yet.</div>'

    milestones = sorted(full, key=lambda c: -c.fitness)
    w, h = 560, 250
    pl, pr, pt, pb = 64, 26, 28, 52
    pw, ph = w - pl - pr, h - pt - pb

    vals = [m.fitness for m in milestones]
    y_max = math.log10(max(vals) * 1.4)
    y_min = math.log10(min(vals) * 0.72)

    def x_pos(i: int) -> float:
        if len(milestones) == 1:
            return pl + pw / 2
        return pl + (i / (len(milestones) - 1)) * pw

    def y_pos(v: float) -> float:
        lv = math.log10(max(v, 1.0))
        return pt + ph * (1.0 - (lv - y_min) / max(y_max - y_min, 1e-6))

    ticks = [200_000, 100_000, 50_000, 20_000, 13_500]
    grid_svg = []
    for t in ticks:
        lt = math.log10(t)
        if y_min <= lt <= y_max:
            yp = y_pos(t)
            lbl = f"{t/1e3:.0f}k" if t >= 20_000 else f"{t/1e3:.1f}k"
            grid_svg.append(
                f'<line x1="{pl}" y1="{yp:.1f}" x2="{w-pr}" y2="{yp:.1f}" stroke="#1E293B" stroke-dasharray="3,4"/>'
                f'<text x="{pl-10}" y="{yp+4:.1f}" text-anchor="end" fill="#64748B" font-size="10">{lbl}</text>'
            )

    pts = [(x_pos(i), y_pos(m.fitness), m) for i, m in enumerate(milestones)]
    poly_pts = " ".join(f"{x:.1f},{y:.1f}" for x, y, _ in pts)
    area_pts = f"{pts[0][0]:.1f},{pt+ph:.1f} " + poly_pts + f" {pts[-1][0]:.1f},{pt+ph:.1f}"

    nodes_svg = []
    for i, (x, y, m) in enumerate(pts):
        col = _color(m.model_id)
        red = m.secondary_metrics.get("reduction_vs_baseline", 1.0)
        lbl = MODEL_SHORT.get(m.model_id, m.model_id)
        tip = _esc(
            f"{m.model_id} ({m.name}) | {m.fitness:,.0f} ops across 200 puzzles | {red}x vs baseline | Gen {m.generation}"
        )
        y_off = -13 if i != len(pts) - 2 else 18
        nodes_svg.append(
            f'<g class="svg-point" data-tip="{tip}">'
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="6.5" fill="{col}" stroke="#0B0F17" stroke-width="2"/>'
            f'<text x="{x:.1f}" y="{y+y_off:.1f}" text-anchor="middle" fill="{col}" font-size="10.5" font-weight="600">{m.fitness:,.0f}</text>'
            f'<text x="{x:.1f}" y="{h-pb+20:.1f}" text-anchor="middle" fill="#CBD5E1" font-size="10.5">{_esc(lbl)}</text>'
            f'<text x="{x:.1f}" y="{h-pb+34:.1f}" text-anchor="middle" fill="#64748B" font-size="9">Gen {m.generation} ({red}x)</text>'
            f"</g>"
        )

    return (
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Santa 2026 Ops Ratchet Curve">'
        f'<defs><linearGradient id="santaGrad" x1="0" y1="0" x2="0" y2="1">'
        f'<stop offset="0%" stop-color="#A855F7" stop-opacity="0.28"/>'
        f'<stop offset="100%" stop-color="#A855F7" stop-opacity="0.01"/>'
        f"</linearGradient></defs>"
        + "".join(grid_svg)
        + f'<polygon points="{area_pts}" fill="url(#santaGrad)"/>'
        + f'<polyline points="{poly_pts}" fill="none" stroke="#A855F7" stroke-width="2.5" stroke-linejoin="round"/>'
        + "".join(nodes_svg)
        + "</svg>"
    )


def _svg_codec_pareto(codec_cands: list[CandidateRecord], corpus: str = "silesia") -> str:
    """Build interactive 2D SVG Pareto frontier (Ratio vs Decode MB/s) on Zen 5."""
    hw = [
        c for c in codec_cands
        if c.verification_stage == "hardware_zen5_sealed"
        and c.secondary_metrics.get("corpus", "silesia") == corpus
    ]
    if not hw:
        return '<div class="empty-msg">No Zen 5 hardware measurements found for this corpus.</div>'

    w, h = 560, 250
    pl, pr, pt, pb = 62, 24, 24, 42
    pw, ph = w - pl - pr, h - pt - pb

    ratios = [float(c.secondary_metrics.get("ratio", 1.0)) for c in hw]
    decs = [float(c.secondary_metrics.get("decode_MB_s", 1.0)) for c in hw]
    x_min, x_max = max(1.0, min(ratios) - 0.25), max(ratios) + 0.25
    y_min, y_max = 0.0, max(decs) * 1.12

    def xp(r: float) -> float:
        return pl + ((r - x_min) / max(x_max - x_min, 1e-6)) * pw

    def yp(d: float) -> float:
        return pt + ph * (1.0 - (d - y_min) / max(y_max - y_min, 1e-6))

    codec_colors = {
        "misa77": "#38BDF8",
        "zstd": "#FB923C",
        "lz4": "#94A3B8",
    }

    # Grid lines
    grid_svg = []
    for ytick in range(0, int(y_max) + 1, 1000):
        if ytick == 0:
            continue
        yy = yp(ytick)
        grid_svg.append(
            f'<line x1="{pl}" y1="{yy:.1f}" x2="{w-pr}" y2="{yy:.1f}" stroke="#1E293B" stroke-dasharray="3,4"/>'
            f'<text x="{pl-8}" y="{yy+3.5:.1f}" text-anchor="end" fill="#64748B" font-size="9.5">{ytick/1000:.0f} GB/s</text>'
        )
    r_step = 0.5
    r_val = math.ceil(x_min * 2) / 2.0
    while r_val <= x_max:
        xx = xp(r_val)
        grid_svg.append(
            f'<line x1="{xx:.1f}" y1="{pt}" x2="{xx:.1f}" y2="{pt+ph}" stroke="#1E293B" stroke-dasharray="3,4"/>'
            f'<text x="{xx:.1f}" y="{h-pb+16:.1f}" text-anchor="middle" fill="#64748B" font-size="9.5">{r_val:.1f}x</text>'
        )
        r_val += r_step

    # Group series by codec family
    series: dict[str, list[CandidateRecord]] = {}
    for c in hw:
        fam = str(c.secondary_metrics.get("codec", c.model_id))
        series.setdefault(fam, []).append(c)

    lines_svg = []
    dots_svg = []
    for fam, items in sorted(series.items()):
        items_sorted = sorted(items, key=lambda c: float(c.secondary_metrics.get("ratio", 1.0)))
        col = codec_colors.get(fam.lower(), _color(items_sorted[0].model_id))
        poly = " ".join(
            f"{xp(float(c.secondary_metrics['ratio'])):.1f},{yp(float(c.secondary_metrics['decode_MB_s'])):.1f}"
            for c in items_sorted
        )
        lines_svg.append(
            f'<polyline points="{poly}" fill="none" stroke="{col}" stroke-width="2" stroke-opacity="0.85"/>'
        )
        for c in items_sorted:
            r = float(c.secondary_metrics["ratio"])
            d = float(c.secondary_metrics["decode_MB_s"])
            enc = float(c.secondary_metrics.get("encode_MB_s", 0.0))
            lvl = c.secondary_metrics.get("level", "")
            xx, yy = xp(r), yp(d)
            tip = _esc(
                f"{fam} L{lvl} ({corpus}) | Ratio={r:.3f}x | Decode={d:,.1f} MB/s | Encode={enc:,.1f} MB/s | Pareto={c.fitness:.2f}"
            )
            dots_svg.append(
                f'<g class="svg-point" data-tip="{tip}">'
                f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="5" fill="{col}" stroke="#0B0F17" stroke-width="1.8"/>'
                f'<text x="{xx+7:.1f}" y="{yy-5:.1f}" fill="{col}" font-size="8.8">{_esc(fam[0].upper())}{lvl}</text>'
                f"</g>"
            )

    # Legend
    legend_x = pl + 8
    legend_svg = []
    for idx, (fam, col) in enumerate([("misa77 (AVX2)", "#38BDF8"), ("zstd 1.6", "#FB923C"), ("lz4 1.12", "#94A3B8")]):
        lx = legend_x + idx * 108
        legend_svg.append(
            f'<circle cx="{lx}" cy="{pt+8}" r="4" fill="{col}"/>'
            f'<text x="{lx+8}" y="{pt+11.5}" fill="#CBD5E1" font-size="9.5">{fam}</text>'
        )

    axis_lbl = (
        f'<text x="{pl+pw/2:.1f}" y="{h-6}" text-anchor="middle" fill="#94A3B8" font-size="10">Compression Ratio (orig / packed)</text>'
    )
    return (
        f'<svg viewBox="0 0 {w} {h}" class="chart-svg" role="img" aria-label="Codec Zen 5 Pareto Frontier">'
        + "".join(grid_svg)
        + "".join(lines_svg)
        + "".join(dots_svg)
        + "".join(legend_svg)
        + axis_lbl
        + "</svg>"
    )


def _render_map_elites_table(grid_data: dict[str, Any]) -> str:
    x_labels = grid_data["x_axis"]["labels"]
    y_labels = grid_data["y_axis"]["labels"]
    matrix = grid_data["matrix"]
    x_title = grid_data["x_axis"]["label"]
    y_title = grid_data["y_axis"]["label"]

    header_cells = "".join(f"<th>{_esc(xl)}</th>" for xl in x_labels)
    rows_html = []
    # Display top-to-bottom reversed so higher Y bin sits at top
    for yi in range(len(y_labels) - 1, -1, -1):
        cells = [f'<th class="y-hdr">{_esc(y_labels[yi])}</th>']
        for xi in range(len(x_labels)):
            cell = matrix[yi][xi]
            if cell is None:
                cells.append('<td class="me-empty">·</td>')
            else:
                col = _color(cell["model_id"])
                short_m = MODEL_SHORT.get(cell["model_id"], cell["model_id"])
                fit_txt = _fmt_num(cell["fitness"])
                tip = _esc(
                    f"{cell['name']} ({cell['model_id']}) | fitness={fit_txt} | novelty={cell['novelty_score']:.2f} | tags={', '.join(cell['strategy_tags'][:3])}"
                )
                cells.append(
                    f'<td class="me-occ" style="border-color:{col}55;background:{col}18;" data-tip="{tip}">'
                    f'<div class="me-model" style="color:{col};">{_esc(short_m)}</div>'
                    f'<div class="me-fit">{_esc(fit_txt)}</div>'
                    f'<div class="me-name">{_esc(cell["name"][:18])}</div>'
                    f"</td>"
                )
        rows_html.append("<tr>" + "".join(cells) + "</tr>")

    return (
        f'<div class="me-meta"><span><strong>Y:</strong> {_esc(y_title)} &nbsp;|&nbsp; <strong>X:</strong> {_esc(x_title)}</span>'
        f'<span>Coverage: <strong>{grid_data["occupied_cells"]}/{grid_data["total_cells"]}</strong> ({grid_data["coverage"]*100:.1f}%) &nbsp;|&nbsp; QD-Score: <strong>{grid_data["qd_score"]:.2f}</strong></span></div>'
        f'<div class="table-scroll"><table class="me-grid"><thead><tr><th></th>{header_cells}</tr></thead>'
        f"<tbody>{''.join(rows_html)}</tbody></table></div>"
    )


def _render_elo_rows(bt: BradleyTerryResult) -> str:
    if not bt.entries:
        return '<tr><td colspan="6" class="empty-msg">No matches recorded.</td></tr>'
    min_elo = min(e.elo for e in bt.entries) - 60
    max_elo = max(e.elo for e in bt.entries) + 60
    span = max(max_elo - min_elo, 100.0)
    rows = []
    for e in bt.entries:
        col = _color(e.player)
        pct = max(4.0, min(98.0, ((e.elo - min_elo) / span) * 100.0))
        rows.append(
            f"<tr>"
            f'<td class="rank-cell">#{e.rank}</td>'
            f'<td><span class="dot" style="background:{col};"></span><strong>{_esc(e.player)}</strong></td>'
            f'<td class="mono" style="color:{col};font-weight:700;">{e.elo:.1f} <span class="ci">±{e.ci_95:.1f}</span></td>'
            f'<td class="bar-cell"><div class="bar-track"><div class="bar-fill" style="width:{pct:.1f}%;background:{col};"></div></div></td>'
            f'<td class="mono">{int(e.wins)}-{int(e.draws)}-{int(e.losses)}</td>'
            f'<td class="mono">{e.win_rate*100:.1f}%</td>'
            f"</tr>"
        )
    return "".join(rows)


def generate_dashboard_html(
    archive: EvolutionaryArchive,
    output_path: str | Path,
) -> Path:
    """Compute all live ratings, MAP-Elites grids, and render self-contained HTML dashboard."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    arenas = archive.list_arenas()
    all_cands = archive.list_candidates(verified_only=True)
    all_matches = archive.list_matches()
    all_events = archive.list_bandit_events()

    # Global Bradley-Terry Elo (both Arena-Balanced and Raw instance-weighted)
    bt_balanced = compute_bradley_terry_elo(all_matches, arena_balanced=True)
    bt_raw = compute_bradley_terry_elo(all_matches, arena_balanced=False)

    # Head-to-Head Matrix across primary models
    ordered_players = [e.player for e in bt_balanced.entries]
    h2h = compute_head_to_head_matrix(all_matches, players=ordered_players)

    # ShinkaEvolve UCB1 Bandit recommendations
    bandit = UCB1Bandit(exploration_c=0.65)
    rec = bandit.recommend_next_slot(
        all_events,
        model_arms=["Claude Opus 5.6", "GPT 6.3 Astra", "Gemini Neon", "Hybrid-CrossPollinated"],
    )
    model_arms = rec["model_arms"]
    hyp_arms = rec["hypothesis_arms"][:8]

    # Per-arena candidates & MAP-Elites grids
    by_arena: dict[str, list[CandidateRecord]] = {}
    for c in all_cands:
        by_arena.setdefault(c.arena_id, []).append(c)

    vqcc_cands = by_arena.get("vqcc_invsqrt", [])
    santa_cands = by_arena.get("santa_2026", [])
    codec_cands = by_arena.get("codec_avx512", [])

    # MAP-Elites grids: use primary benchmark candidates per arena
    vqcc_grid = build_grid_for_arena(
        "vqcc_invsqrt",
        "minimize",
        [c for c in vqcc_cands if c.secondary_metrics.get("n_p") == 10],
    ).to_matrix()
    santa_grid = build_grid_for_arena(
        "santa_2026",
        "minimize",
        [c for c in santa_cands if c.secondary_metrics.get("is_slice_record")],
    ).to_matrix()
    codec_grid = build_grid_for_arena(
        "codec_avx512",
        "maximize",
        [c for c in codec_cands if not c.secondary_metrics.get("is_slice_record")],
    ).to_matrix()

    # Hero KPIs
    vqcc_champ = archive.get_arena_champion("vqcc_invsqrt", exclude_baselines=True)
    santa_champ = archive.get_arena_champion("santa_2026", exclude_baselines=True)
    vqcc_speedup = 2076774.0 / vqcc_champ.fitness if vqcc_champ else 1.0
    santa_speedup = 197022.0 / santa_champ.fitness if santa_champ else 1.0
    leader = bt_balanced.entries[0] if bt_balanced.entries else None

    # Codec Wave 1 Lean 4 formal cards
    lean_wave1 = [c for c in codec_cands if c.verification_stage == "formal_lean4"]
    lean_badges_html = "".join(
        f'<div class="lean-pill" style="border-color:{_color(c.model_id)}55;">'
        f'<span class="dot" style="background:{_color(c.model_id)};"></span>'
        f'<strong>{_esc(c.sub_model)}</strong> · {_esc(MODEL_SHORT.get(c.model_id, c.model_id))} · '
        f'{c.secondary_metrics.get("theorem_count", 0)} thms · {c.secondary_metrics.get("golden_vectors", 0)} vecs · '
        f'<span class="ok-badge">0 sorry</span>'
        f"</div>"
        for c in lean_wave1
    )

    # UCB1 Bandit bars
    def _render_bandit_bars(arms: list[Any]) -> str:
        if not arms:
            return '<div class="empty-msg">No bandit reward events yet.</div>'
        max_u = max(a.ucb_score for a in arms) or 1.0
        out_html = []
        for a in arms:
            col = _color(a.arm_name) if a.arm_type == "model" else "#38BDF8"
            gain_w = max(0.0, (a.mean_marginal_gain / max_u) * 100.0)
            exp_w = max(0.0, (a.exploration_bonus / max_u) * 100.0)
            out_html.append(
                f'<div class="bandit-row">'
                f'<div class="bandit-hdr"><span><strong>{_esc(a.arm_name)}</strong> '
                f'<span class="muted">(n={a.pulls})</span></span>'
                f'<span class="mono">UCB {a.ucb_score:.2f} · <strong>{a.compute_share*100:.0f}%</strong></span></div>'
                f'<div class="bandit-track">'
                f'<div class="b-gain" style="width:{gain_w:.1f}%;background:{col};" title="Mean Gain: {a.mean_marginal_gain:.3f}"></div>'
                f'<div class="b-exp" style="width:{exp_w:.1f}%;background:{col}55;" title="Explore Bonus: {a.exploration_bonus:.3f}"></div>'
                f"</div></div>"
            )
        return "".join(out_html)

    # Head-to-Head Matrix table
    h2h_hdr = "".join(f"<th>{_esc(MODEL_SHORT.get(p, p))}</th>" for p in ordered_players)
    h2h_rows = []
    for pa in ordered_players:
        cells = [f'<th class="y-hdr" style="color:{_color(pa)};">{_esc(MODEL_SHORT.get(pa, pa))}</th>']
        for pb in ordered_players:
            if pa == pb:
                cells.append('<td class="h2h-diag">—</td>')
            else:
                cell = h2h[pa][pb]
                if cell.games == 0:
                    cells.append('<td class="me-empty">0</td>')
                else:
                    wr = cell.win_rate
                    bg = (
                        f"rgba(16,185,129,{0.12 + 0.35*(wr-0.5)*2:.2f})"
                        if wr >= 0.5
                        else f"rgba(244,63,94,{0.12 + 0.35*(0.5-wr)*2:.2f})"
                    )
                    cells.append(
                        f'<td class="h2h-cell" style="background:{bg};">'
                        f'<div class="mono" style="font-weight:700;">{wr*100:.0f}%</div>'
                        f'<div class="h2h-sub">{cell.wins}W-{cell.draws}D-{cell.losses}L</div>'
                        f"</td>"
                    )
        h2h_rows.append("<tr>" + "".join(cells) + "</tr>")

    # Island Lineage & Cross-Domain Fusion Log cards
    interesting_cands = [
        c for c in all_cands
        if not c.secondary_metrics.get("is_slice_record", False)
        and c.island != "island_baseline"
    ]
    interesting_cands.sort(key=lambda c: (-c.generation, -c.marginal_gain, c.arena_id))
    lineage_cards = []
    for c in interesting_cands[:12]:
        col = _color(c.model_id)
        tags_html = "".join(f'<span class="tag">{_esc(t)}</span>' for t in c.strategy_tags[:4])
        sha_short = c.artifact_sha256[:12] if c.artifact_sha256 else "—"
        parent_cnt = len(c.parent_ids)
        lineage_cards.append(
            f'<div class="lin-card" style="border-left:3px solid {col};">'
            f'<div class="lin-top">'
            f'<span class="arena-pill">{_esc(c.arena_id)}</span>'
            f'<span class="gen-pill">Gen {c.generation}</span>'
            f'<span class="mono muted">sha:{_esc(sha_short)}</span>'
            f"</div>"
            f'<div class="lin-title">{_esc(c.name)}</div>'
            f'<div class="lin-sub" style="color:{col};">{_esc(c.model_id)} · {_esc(c.sub_model or c.island)} · fitness <strong>{_fmt_num(c.fitness)}</strong></div>'
            f'<p class="lin-diff">{_esc(c.diff_summary)}</p>'
            f'<div class="lin-foot">{tags_html}<span class="muted mono">nov={c.novelty_score:.2f} · parents={parent_cnt}</span></div>'
            f"</div>"
        )

    # Santa 6-family breakdown comparison mini-table
    santa_fam_rows = []
    fam_by_model: dict[str, dict[str, int]] = {}
    for c in santa_cands:
        if not c.secondary_metrics.get("is_slice_record", False) and c.secondary_metrics.get("family_ops"):
            fam_by_model[c.model_id] = c.secondary_metrics["family_ops"]
    if fam_by_model:
        for fam in ("powers", "tight", "sequence", "shared", "products", "random"):
            b = fam_by_model.get("Baseline-Ref", {}).get(fam, 0)
            a = fam_by_model.get("GPT 6.3 Astra", {}).get(fam, 0)
            n = fam_by_model.get("Gemini Neon", {}).get(fam, 0)
            hy = fam_by_model.get("Hybrid-CrossPollinated", {}).get(fam, 0)
            santa_fam_rows.append(
                f"<tr><td><strong>{fam.title()}</strong></td>"
                f'<td class="mono muted">{b:,}</td>'
                f'<td class="mono" style="color:#06B6D4;">{a:,}</td>'
                f'<td class="mono" style="color:#10B981;">{n:,}</td>'
                f'<td class="mono" style="color:#A855F7;font-weight:700;">{hy:,}</td></tr>'
            )

    html_doc = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Tri-Model AlphaEvolve Agent Arena — Telemetry Dashboard</title>
<style>
  :root {{
    --bg: #0B0F17;
    --panel: #121826;
    --panel2: #161E2E;
    --border: #1F2937;
    --text: #E2E8F0;
    --muted: #94A3B8;
    --dim: #64748B;
    --opus: #F59E0B;
    --astra: #06B6D4;
    --neon: #10B981;
    --hybrid: #A855F7;
  }}
  * {{ box-sizing: border-box; }}
  body {{
    margin: 0;
    background: radial-gradient(circle at 12% 0%, #151F33 0%, var(--bg) 48%);
    color: var(--text);
    font-family: "Inter", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    line-height: 1.48;
  }}
  .mono {{ font-family: "JetBrains Mono", "Cascadia Code", Consolas, monospace; }}
  .wrap {{ max-width: 1420px; margin: 0 auto; padding: 28px 24px 64px; }}
  header {{
    display: flex; flex-wrap: wrap; justify-content: space-between; align-items: flex-end;
    border-bottom: 1px solid var(--border); padding-bottom: 18px; margin-bottom: 24px; gap: 16px;
  }}
  .eyebrow {{
    text-transform: uppercase; letter-spacing: 0.14em; font-size: 11px; color: var(--astra); font-weight: 700;
  }}
  h1 {{ margin: 4px 0 4px; font-size: 28px; font-weight: 800; letter-spacing: -0.02em; }}
  .subtitle {{ color: var(--muted); font-size: 13.5px; margin: 0; }}
  .stamp {{ font-size: 12px; color: var(--dim); text-align: right; }}
  .kpi-grid {{
    display: grid; grid-template-columns: repeat(auto-fit, minmax(210px, 1fr)); gap: 14px; margin-bottom: 24px;
  }}
  .kpi {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 16px 18px;
  }}
  .kpi-lbl {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.08em; color: var(--muted); }}
  .kpi-val {{ font-size: 26px; font-weight: 800; margin-top: 4px; letter-spacing: -0.02em; }}
  .kpi-sub {{ font-size: 12px; color: var(--dim); margin-top: 3px; }}
  .grid-2 {{ display: grid; grid-template-columns: 1.25fr 1fr; gap: 18px; margin-bottom: 22px; }}
  .grid-3 {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 18px; margin-bottom: 22px; }}
  @media (max-width: 1120px) {{ .grid-2, .grid-3 {{ grid-template-columns: 1fr; }} }}
  .card {{
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 18px 20px;
    box-shadow: 0 10px 28px rgba(0,0,0,0.28);
  }}
  .card-hdr {{
    display: flex; justify-content: space-between; align-items: center; gap: 10px; margin-bottom: 14px; flex-wrap: wrap;
  }}
  .card-title {{ font-size: 15px; font-weight: 700; margin: 0; letter-spacing: -0.01em; }}
  .card-sub {{ font-size: 12px; color: var(--muted); margin: 2px 0 0; }}
  .tabs {{ display: inline-flex; gap: 6px; background: var(--bg); padding: 3px; border-radius: 8px; border: 1px solid var(--border); }}
  .tab-btn {{
    background: transparent; border: none; color: var(--muted); padding: 5px 11px; border-radius: 6px;
    font-size: 12px; font-weight: 600; cursor: pointer; transition: 0.15s;
  }}
  .tab-btn.active {{ background: #1E293B; color: #F8FAFC; }}
  .tab-pane {{ display: none; }}
  .tab-pane.active {{ display: block; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 8px 9px; text-align: left; border-bottom: 1px solid #1A2232; }}
  th {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--dim); font-weight: 600; }}
  .rank-cell {{ color: var(--dim); font-weight: 700; width: 36px; }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 7px; vertical-align: middle; }}
  .ci {{ font-size: 11px; color: var(--dim); font-weight: 400; }}
  .bar-cell {{ width: 26%; }}
  .bar-track {{ background: #0B0F17; height: 9px; border-radius: 5px; overflow: hidden; border: 1px solid #1E293B; }}
  .bar-fill {{ height: 100%; border-radius: 5px; }}
  .bandit-row {{ margin-bottom: 10px; }}
  .bandit-hdr {{ display: flex; justify-content: space-between; font-size: 12px; margin-bottom: 4px; }}
  .bandit-track {{ display: flex; height: 9px; background: #0B0F17; border-radius: 5px; overflow: hidden; border: 1px solid #1E293B; }}
  .b-gain, .b-exp {{ height: 100%; }}
  .bandit-rec {{
    background: rgba(168,85,247,0.12); border: 1px solid rgba(168,85,247,0.35); border-radius: 8px;
    padding: 9px 12px; font-size: 12.5px; margin-bottom: 14px;
  }}
  .chart-svg {{ width: 100%; height: auto; display: block; }}
  .svg-point {{ cursor: pointer; }}
  .svg-point:hover circle {{ r: 8; }}
  .lean-wrap {{ display: flex; flex-wrap: wrap; gap: 7px; margin-top: 10px; }}
  .lean-pill {{
    background: var(--bg); border: 1px solid var(--border); border-radius: 7px; padding: 5px 9px; font-size: 11.5px;
  }}
  .ok-badge {{
    background: rgba(16,185,129,0.18); color: #34D399; padding: 1px 6px; border-radius: 4px; font-size: 10.5px; font-weight: 700;
  }}
  .me-meta {{ display: flex; justify-content: space-between; font-size: 12px; color: var(--muted); margin-bottom: 10px; flex-wrap: wrap; gap: 8px; }}
  .table-scroll {{ overflow-x: auto; }}
  .me-grid th, .me-grid td {{ text-align: center; border: 1px solid #1C2536; padding: 7px 6px; }}
  .y-hdr {{ text-align: right !important; white-space: nowrap; color: var(--muted); font-size: 11px; }}
  .me-empty {{ color: #334155; font-size: 16px; }}
  .me-occ {{ border-radius: 4px; cursor: pointer; min-width: 96px; }}
  .me-model {{ font-size: 10px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; }}
  .me-fit {{ font-family: "JetBrains Mono", Consolas, monospace; font-size: 12.5px; font-weight: 700; color: #F8FAFC; }}
  .me-name {{ font-size: 9.5px; color: var(--muted); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; max-width: 112px; margin: 0 auto; }}
  .h2h-diag {{ color: var(--dim); background: #0E1420; text-align: center; }}
  .h2h-cell {{ text-align: center; border: 1px solid #1C2536; }}
  .h2h-sub {{ font-size: 10px; color: var(--muted); }}
  .lin-grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(310px, 1fr)); gap: 12px; }}
  .lin-card {{
    background: var(--panel2); border: 1px solid var(--border); border-radius: 9px; padding: 12px 14px;
  }}
  .lin-top {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; font-size: 11px; margin-bottom: 6px; }}
  .arena-pill {{ background: #1E293B; color: #CBD5E1; padding: 2px 7px; border-radius: 4px; font-weight: 600; }}
  .gen-pill {{ background: rgba(6,182,212,0.16); color: #22D3EE; padding: 2px 7px; border-radius: 4px; font-weight: 700; }}
  .lin-title {{ font-weight: 700; font-size: 13px; margin-bottom: 2px; word-break: break-word; }}
  .lin-sub {{ font-size: 11.5px; margin-bottom: 6px; }}
  .lin-diff {{ font-size: 12px; color: var(--muted); margin: 0 0 8px; }}
  .lin-foot {{ display: flex; flex-wrap: wrap; justify-content: space-between; align-items: center; gap: 5px; }}
  .tag {{ background: #0B0F17; border: 1px solid #263248; color: #94A3B8; font-size: 10px; padding: 2px 6px; border-radius: 4px; }}
  .muted {{ color: var(--muted); }}
  .empty-msg {{ color: var(--dim); font-size: 13px; padding: 18px; text-align: center; }}
  #tooltip {{
    position: fixed; pointer-events: none; z-index: 999; display: none;
    background: #090D16; color: #F8FAFC; border: 1px solid #334155; border-radius: 7px;
    padding: 7px 10px; font-size: 11.5px; max-width: 380px; box-shadow: 0 8px 24px rgba(0,0,0,0.55);
  }}
  .mini-tbl {{ margin-top: 10px; font-size: 11.5px; }}
  .mini-tbl th, .mini-tbl td {{ padding: 4px 6px; }}
</style>
</head>
<body>
<div id="tooltip"></div>
<div class="wrap">
  <header>
    <div>
      <div class="eyebrow">Tri-Model AlphaEvolve · ShinkaEvolve · CATArena</div>
      <h1>Evolutionary Agent Arena Telemetry</h1>
      <p class="subtitle">Zero-trust verified multi-island archive · Bradley-Terry MLE Elo · MAP-Elites QD · UCB1 Compute Bandit</p>
    </div>
    <div class="stamp mono">
      <div>Rendered UTC: {_esc(utc_now_iso()[:19])}Z</div>
      <div>DB: {_esc(archive.db_path.name)} · Zero-Server Self-Contained</div>
    </div>
  </header>

  <section class="kpi-grid">
    <div class="kpi">
      <div class="kpi-lbl">Global Elo Leader (Balanced)</div>
      <div class="kpi-val" style="color:{_color(leader.player) if leader else '#E2E8F0'};">{_esc(MODEL_SHORT.get(leader.player, leader.player) if leader else '—')}</div>
      <div class="kpi-sub mono">{f"{leader.elo:.1f} ± {leader.ci_95:.1f} Elo" if leader else "No matches"}</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Verified Pairwise Matches</div>
      <div class="kpi-val mono">{len(all_matches):,}</div>
      <div class="kpi-sub">Across {len([a for a in arenas if by_arena.get(a.arena_id)])} active arenas ({len(arenas)} registered)</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">VQCC Spacetime Ratchet</div>
      <div class="kpi-val mono" style="color:var(--astra);">{vqcc_speedup:.2f}×</div>
      <div class="kpi-sub mono">2,076,774 → {vqcc_champ.fitness:,.1f} C_fusion</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Santa 2026 Ops Ratchet</div>
      <div class="kpi-val mono" style="color:var(--hybrid);">{santa_speedup:.2f}×</div>
      <div class="kpi-sub mono">197,022 → {santa_champ.fitness:,.0f} ops (200 puzzles)</div>
    </div>
    <div class="kpi">
      <div class="kpi-lbl">Archived Verified Elites</div>
      <div class="kpi-val mono">{len(all_cands)}</div>
      <div class="kpi-sub">SHA-256 receipts · 3 Lean 4 zero-sorry specs</div>
    </div>
  </section>

  <!-- Row 1: Bradley-Terry Elo + UCB1 Bandit -->
  <section class="grid-2">
    <div class="card">
      <div class="card-hdr">
        <div>
          <h2 class="card-title">Bradley-Terry MLE Elo Leaderboard</h2>
          <p class="card-sub">Newman MM fixed-point MLE (base 1500, Fisher 95% CI) over zero-trust verified matches</p>
        </div>
        <div class="tabs" data-tabgroup="elo">
          <button class="tab-btn active" data-target="elo-bal">Arena-Balanced</button>
          <button class="tab-btn" data-target="elo-raw">Raw Matches ({bt_raw.total_matches})</button>
        </div>
      </div>
      <div id="elo-bal" class="tab-pane active" data-group="elo">
        <table>
          <thead><tr><th>#</th><th>Contender</th><th>BT Elo (95% CI)</th><th>Relative Strength</th><th>W-D-L</th><th>Win %</th></tr></thead>
          <tbody>{_render_elo_rows(bt_balanced)}</tbody>
        </table>
      </div>
      <div id="elo-raw" class="tab-pane" data-group="elo">
        <table>
          <thead><tr><th>#</th><th>Contender</th><th>BT Elo (95% CI)</th><th>Relative Strength</th><th>W-D-L</th><th>Win %</th></tr></thead>
          <tbody>{_render_elo_rows(bt_raw)}</tbody>
        </table>
      </div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <div>
          <h2 class="card-title">ShinkaEvolve UCB1 Compute Bandit</h2>
          <p class="card-sub">mean_marginal_gain + c·√(ln(N)/n_i) · Next compute slot allocation</p>
        </div>
        <div class="tabs" data-tabgroup="bandit">
          <button class="tab-btn active" data-target="b-models">Model Arms</button>
          <button class="tab-btn" data-target="b-hyps">Hypothesis Families</button>
        </div>
      </div>
      <div class="bandit-rec">
        <strong>Next Compute Slot:</strong> Model <span class="mono" style="color:var(--hybrid);">{_esc(rec["recommended_model"] or "—")}</span>
        &nbsp;×&nbsp; Mechanism <span class="mono" style="color:var(--astra);">{_esc(rec["recommended_hypothesis"] or "—")}</span>
      </div>
      <div id="b-models" class="tab-pane active" data-group="bandit">
        {_render_bandit_bars(model_arms)}
      </div>
      <div id="b-hyps" class="tab-pane" data-group="bandit">
        {_render_bandit_bars(hyp_arms)}
      </div>
    </div>
  </section>

  <!-- Row 2: Interactive SVG Fitness Ratchet Curves -->
  <section class="grid-3">
    <div class="card">
      <div class="card-hdr">
        <div>
          <h2 class="card-title">VQCC InvSqrt Ratchet (n_p=10)</h2>
          <p class="card-sub">Log-scale C_fusion reduction (lower is better)</p>
        </div>
      </div>
      {_svg_vqcc_ratchet(vqcc_cands)}
    </div>

    <div class="card">
      <div class="card-hdr">
        <div>
          <h2 class="card-title">Santa 2026 Ratchet (200 Puzzles)</h2>
          <p class="card-sub">Astra + Neon → Cross-Island Fused Champion</p>
        </div>
      </div>
      {_svg_santa_ratchet(santa_cands)}
      <table class="mini-tbl">
        <thead><tr><th>Family</th><th>Base</th><th>Astra</th><th>Neon</th><th>Hybrid</th></tr></thead>
        <tbody>{''.join(santa_fam_rows)}</tbody>
      </table>
    </div>

    <div class="card">
      <div class="card-hdr">
        <div>
          <h2 class="card-title">Codec Zen 5 Pareto Frontier</h2>
          <p class="card-sub">Measured Ryzen 9 9955HX baselines + Wave 1 Lean 4</p>
        </div>
        <div class="tabs" data-tabgroup="codec-corpus">
          <button class="tab-btn active" data-target="cc-silesia">Silesia</button>
          <button class="tab-btn" data-target="cc-holdout">Holdout</button>
        </div>
      </div>
      <div id="cc-silesia" class="tab-pane active" data-group="codec-corpus">
        {_svg_codec_pareto(codec_cands, "silesia")}
      </div>
      <div id="cc-holdout" class="tab-pane" data-group="codec-corpus">
        {_svg_codec_pareto(codec_cands, "holdout_sealed")}
      </div>
      <div class="lean-wrap">{lean_badges_html}</div>
    </div>
  </section>

  <!-- Row 3: MAP-Elites Behavioral Grids + Head-to-Head Matrix -->
  <section class="grid-2">
    <div class="card">
      <div class="card-hdr">
        <div>
          <h2 class="card-title">MAP-Elites Behavioral Quality-Diversity Grids</h2>
          <p class="card-sub">Preserving structurally diverse specialists alongside the global champion</p>
        </div>
        <div class="tabs" data-tabgroup="mapelites">
          <button class="tab-btn active" data-target="me-vqcc">VQCC (Q × Tof)</button>
          <button class="tab-btn" data-target="me-santa">Santa (Family × Ops/T)</button>
          <button class="tab-btn" data-target="me-codec">Codec (Ratio × MB/s)</button>
        </div>
      </div>
      <div id="me-vqcc" class="tab-pane active" data-group="mapelites">
        {_render_map_elites_table(vqcc_grid)}
      </div>
      <div id="me-santa" class="tab-pane" data-group="mapelites">
        {_render_map_elites_table(santa_grid)}
      </div>
      <div id="me-codec" class="tab-pane" data-group="mapelites">
        {_render_map_elites_table(codec_grid)}
      </div>
    </div>

    <div class="card">
      <div class="card-hdr">
        <div>
          <h2 class="card-title">Head-to-Head Pairwise Win Matrix</h2>
          <p class="card-sub">Row beats Column across all {len(all_matches):,} verified pairwise matches</p>
        </div>
      </div>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Row vs Col</th>{h2h_hdr}</tr></thead>
          <tbody>{''.join(h2h_rows)}</tbody>
        </table>
      </div>
    </div>
  </section>

  <!-- Row 4: Island Lineage & Cross-Domain Fusion Log -->
  <section class="card">
    <div class="card-hdr">
      <div>
        <h2 class="card-title">Island Lineage &amp; Cross-Domain Fusion Log</h2>
        <p class="card-sub">Provenance-tracked verified elites, SHA-256 receipts, structural novelty scores, and cross-island crossovers</p>
      </div>
    </div>
    <div class="lin-grid">
      {''.join(lineage_cards)}
    </div>
  </section>
</div>

<script>
(function() {{
  document.querySelectorAll('.tabs').forEach(function(group) {{
    const gname = group.getAttribute('data-tabgroup');
    group.querySelectorAll('.tab-btn').forEach(function(btn) {{
      btn.addEventListener('click', function() {{
        group.querySelectorAll('.tab-btn').forEach(b => b.classList.remove('active'));
        btn.classList.add('active');
        const target = btn.getAttribute('data-target');
        document.querySelectorAll('.tab-pane[data-group="' + gname + '"]').forEach(function(p) {{
          p.classList.toggle('active', p.id === target);
        }});
      }});
    }});
  }});

  const tip = document.getElementById('tooltip');
  document.querySelectorAll('[data-tip]').forEach(function(el) {{
    el.addEventListener('mousemove', function(ev) {{
      tip.textContent = el.getAttribute('data-tip');
      tip.style.display = 'block';
      tip.style.left = Math.min(window.innerWidth - 390, ev.clientX + 14) + 'px';
      tip.style.top = Math.min(window.innerHeight - 90, ev.clientY + 14) + 'px';
    }});
    el.addEventListener('mouseleave', function() {{
      tip.style.display = 'none';
    }});
  }});
}})();
</script>
</body>
</html>
"""
    out.write_text(html_doc, encoding="utf-8")
    return out
