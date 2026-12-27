"""Renders the audit as one self-contained HTML file.

Charts are inline SVG and HTML tables placed in percentages, so they stretch to the page
without scaling their text. The only script runs the tooltips. Every value they show is also
in a table.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from html import escape
from itertools import pairwise
import json
import math
from typing import TYPE_CHECKING

from arena_io import BASELINE_ISLAND, HYBRID_ISLAND, ArenaState, CodecSession, short_name
from extended_bt import CrossingRecord, Estimate
from migration_planner import metric_change, named
from pareto_hv import (
    CodecFrontier,
    Frontier,
    Gap,
    hypervolume_by_generation,
    missing_references,
    pareto_front,
    proven_gain,
)

if TYPE_CHECKING:
    from run_meta_audit import Audit

# ---------------------------------------------------------------------- Formatting


def esc(value: object) -> str:
    return escape(str(value), quote=True)


def signed(value: float, digits: int = 0) -> str:
    text = f"{abs(value):,.{digits}f}"
    if float(text.replace(",", "")) == 0:
        return text
    return f"{'+' if value > 0 else '−'}{text}"


def percent(fraction: float, digits: int = 1) -> str:
    return f"{signed(100 * fraction, digits)}%"


def compact(value: float) -> str:
    """Three significant digits or so: 0.35, 2.44, 971,000 -> 971K."""
    if abs(value) >= 1e6:
        return f"{value / 1e6:,.2f}M"
    if abs(value) >= 1e5:
        return f"{value / 1e3:,.0f}K"
    if abs(value) >= 100 or value == int(value):
        return f"{value:,.0f}"
    return f"{value:.2f}"


def ticks(low: float, high: float, count: int = 5) -> list[float]:
    """Round tick values (steps of 1, 2 or 5) inside [low, high]."""
    raw = (high - low) / count
    power = 10.0 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1, 2, 5, 10) if m * power >= raw)
    first = math.ceil(low / step - 1e-9)
    return [round(i * step, 10) for i in range(first, math.floor(high / step + 1e-9) + 1)]


@dataclass(frozen=True)
class Scale:
    low: float
    high: float

    def at(self, value: float) -> float:
        """Position in [0, 1], pinned to the ends."""
        return min(1.0, max(0.0, (value - self.low) / (self.high - self.low)))

    def pct(self, value: float) -> str:
        return f"{100 * self.at(value):.2f}%"


def table(caption: str, head: Sequence[str], rows: Iterable[str], css: str = "") -> str:
    """A table that scrolls inside its own region. `head` and `rows` are ready-made HTML."""
    return (
        f'<div class="scroll" role="region" tabindex="0" aria-label="{esc(caption)}">'
        f'<table class="{css}"><thead><tr>{"".join(head)}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def th(text: str, css: str = "") -> str:
    return f'<th scope="col" class="{css}">{esc(text)}</th>'


def tip(title: str, rows: Sequence[tuple[str, str]]) -> str:
    """Tooltip payload: (value, what it is) pairs under a title."""
    return esc(json.dumps({"title": title, "rows": rows}))


# ------------------------------------------------------------------------- Scatter

PLOT_HEIGHT = 280
LABEL_WIDTH = 6.3  # rough pixels per character at the label size
SPOTS = (
    ("start", 10, 4), ("end", -10, 4), ("start", 8, -9), ("start", 8, 17),
    ("end", -8, -9), ("end", -8, 17), ("middle", 0, -12), ("middle", 0, 22),
)  # fmt: skip


@dataclass(frozen=True)
class Mark:
    label: str
    values: tuple[float, float]
    color: str
    on_front: bool
    details: tuple[tuple[str, str], ...]


def _place_labels(
    spots: Sequence[tuple[float, float]],
    marks: Sequence[Mark],
    lines: Sequence[tuple[float, float, float, float]],
    width: float,
) -> dict[int, tuple[str, int, int]]:
    """Greedy label positions that stay clear at the narrowest chart width.

    Stretching the chart only moves points apart, so what fits at this width fits wider.
    A label crosses a frontier line only if it has no other place. One that never fits is
    left to the tooltip and the table.
    """

    def hits(box: tuple[float, ...], others: Iterable[tuple[float, ...]]) -> bool:
        return any(
            box[0] < o[2] and o[0] < box[2] and box[1] < o[3] and o[1] < box[3] for o in others
        )

    taken = [(x - 7, y - 7, x + 7, y + 7) for x, y in spots]
    placed: dict[int, tuple[str, int, int]] = {}
    for i in sorted(range(len(marks)), key=lambda i: not marks[i].on_front):
        x, y = spots[i]
        length = LABEL_WIDTH * len(marks[i].label)
        fits = []
        for anchor, dx, dy in SPOTS:
            left = x + dx - {"start": 0, "middle": length / 2, "end": length}[anchor]
            box = (left, y + dy - 11, left + length, y + dy + 3)
            inside = box[0] >= 0 and box[2] <= width + 16 and box[1] >= 0 and box[3] <= PLOT_HEIGHT
            if inside and not hits(box, (t for k, t in enumerate(taken) if k != i)):
                fits.append((hits(box, lines), len(fits), box, (anchor, dx, dy)))
        if fits:
            _, _, box, placed[i] = min(fits)
            taken.append(box)
    return placed


def _outline(gains: Sequence[Sequence[float]]) -> list[tuple[float, float]]:
    """Upper edge of the dominated region in gain space, left to right."""
    front = sorted({tuple(gains[i]) for i in pareto_front(gains) if min(gains[i]) > 0})
    if not front:
        return []
    edge = [(0.0, front[0][1])]
    for (x, y), after in zip(front, [*front[1:], None]):
        edge += [(x, y), (x, after[1] if after else 0.0)]
    return edge


def scatter(
    frontier: Frontier,
    marks: Sequence[Mark],
    x: Scale,
    y: Scale,
    before: Sequence[int],
    added_color: str,
    title: str,
    gap: Gap | None = None,
    min_width: float = 300,
    label_all: bool = True,
) -> str:
    """Points, the region they dominate, and what was added to the region in `before`."""
    ox, oy = frontier.objectives

    def on_screen(gains: Sequence[Sequence[float]]) -> list[tuple[float, float]]:
        return [(x.at(ox.value(a)), 1 - y.at(oy.value(b))) for a, b in _outline(gains)]

    def d(gains: Sequence[Sequence[float]], close: bool) -> str:
        edge = on_screen(gains)
        if edge and close:
            edge.append((x.at(ox.reference), 1 - y.at(oy.reference)))
        at = "L".join(f"{a:.5f} {b:.5f}" for a, b in edge)
        return f"M{at}{'Z' if close else ''}" if edge else ""

    gains = frontier.gains
    earlier = [gains[i] for i in before]
    parts = []
    for value in ticks(y.low, y.high):
        at = f"{100 - 100 * y.at(value):.2f}%"
        parts.append(f'<line class="grid" x1="0" x2="100%" y1="{at}" y2="{at}"/>')
        parts.append(f'<text class="tick" x="-8" y="{at}" dy="4" text-anchor="end">{value:,.10g}</text>')
    for value in ticks(x.low, x.high, 4):
        parts.append(
            f'<text class="tick" x="{x.pct(value)}" y="100%" dy="18" text-anchor="middle">{value:,.10g}</text>'
        )
    parts.append(
        '<svg viewBox="0 0 1 1" preserveAspectRatio="none" width="100%" height="100%">'
        f'<path class="covered" d="{d(earlier, True)}"/>'
        f'<path class="added" fill-rule="evenodd" style="fill:var({added_color})" d="{d(gains, True)}{d(earlier, True)}"/>'
        f'<path class="edge" d="{d(earlier, False)}"/>'
        + (f'<path class="edge new" style="stroke:var({added_color})" d="{d(gains, False)}"/>' if len(earlier) < len(gains) else "")
        + "</svg>"
        '<line class="axis" x1="0" x2="100%" y1="100%" y2="100%"/>'
    )  # fmt: skip
    if gap:
        at = f'cx="{x.pct(gap.target[0])}" cy="{100 - 100 * y.at(gap.target[1]):.2f}%"'
        parts.append(f'<circle class="open" {at} r="6"/>')

    visible = [m for m in marks if x.low <= m.values[0] <= x.high and y.low <= m.values[1] <= y.high]
    visible.sort(key=lambda m: m.on_front)  # frontier points on top
    pixels = [(x.at(m.values[0]) * min_width, (1 - y.at(m.values[1])) * PLOT_HEIGHT) for m in visible]
    lines = [
        (min(a, c) * min_width - 1, min(b, e) * PLOT_HEIGHT - 1, max(a, c) * min_width + 1, max(b, e) * PLOT_HEIGHT + 1)
        for edge in (on_screen(earlier), on_screen(gains))
        for (a, b), (c, e) in pairwise(edge)
    ]  # fmt: skip
    labels = _place_labels(pixels, visible, lines, min_width)
    for i, mark in enumerate(visible):
        cx, cy = x.pct(mark.values[0]), f"{100 - 100 * y.at(mark.values[1]):.2f}%"
        spoken = f"{mark.label}: " + ", ".join(f"{value} {what}".strip() for value, what in mark.details)
        parts.append(
            f'<g class="mark" role="img" tabindex="{0 if i == 0 else -1}" aria-label="{esc(spoken)}" '
            f'data-tip="{tip(mark.label, mark.details)}"><circle class="hit" cx="{cx}" cy="{cy}" r="14"/>'
            f'<circle class="dot" cx="{cx}" cy="{cy}" r="5" style="fill:var({mark.color})"/></g>'
        )
        if i in labels and (label_all or mark.on_front):
            anchor, dx, dy = labels[i]
            parts.append(
                f'<text class="name{" front" if mark.on_front else ""}" x="{cx}" y="{cy}" '
                f'dx="{dx}" dy="{dy}" text-anchor="{anchor}">{esc(mark.label)}</text>'
            )
    hidden = len(marks) - len(visible)
    note = f'<p class="note">{hidden} candidates beyond the axes are not drawn.</p>' if hidden else ""
    return (
        f'<div class="plot-frame"><p class="axis-title">{esc(oy.label)}</p>'
        f'<svg class="plot" height="{PLOT_HEIGHT}" role="group" data-chart aria-label="{esc(title)}">'
        f"{''.join(parts)}</svg>"
        f'<p class="axis-title x">{esc(ox.label)}</p></div>{note}'
    )


# ------------------------------------------------------------------- Codec frontiers


def _bar(value: float, longest: float, color: str) -> str:
    width = 100 * value / longest if longest > 0 else 0
    return (
        f'<td class="bar"><span class="track"><i style="width:{width:.2f}%;background:var({color})"></i></span>'
        f"<b>{value:,.0f}</b></td>"
    )


def codec_figure(result: CodecFrontier, color: str, show_gap: bool) -> str:
    """Scatter plus the marginal hypervolume of every codec, for one corpus."""
    frontier = result.frontier
    x_max = max(p.values[0] for p in frontier.points)
    y_max = max(p.values[1] for p in frontier.points)
    colors = [color if p.evolved else "--reference" for p in frontier.points]
    marks = [
        Mark(
            label=p.label,
            values=p.values,
            color=c,
            on_front=i in frontier.front,
            details=(
                (f"{p.values[0]:.3f}x", "ratio"),
                (f"{p.values[1]:,.0f} MB/s", "decode"),
                (f"{result.front_probability[p.label]:.0%}", "of resamples on the frontier"),
                (f"{frontier.exclusive[i]:,.0f}", "exclusive hypervolume"),
                (f"{frontier.shapley[i]:,.0f}", "Shapley share"),
            ),
        )
        for i, (p, c) in enumerate(zip(frontier.points, colors))
    ]
    gap = frontier.gaps[0] if show_gap and frontier.gaps else None
    published = [i for i, p in enumerate(frontier.points) if not p.evolved]
    if result.gain_ci:
        base = frontier.reference_hypervolume
        low, high = (v / base for v in result.gain_ci)
        headline = (
            f"<b>{percent(frontier.evolved_gain_fraction)}</b> hypervolume over the {len(published)} raced, "
            f"{base:,.0f} to {frontier.hypervolume:,.0f} "
            f"(95% interval {percent(low, 0)} to {percent(high, 0)})"
        )
    elif gap:
        headline = (
            f"Hypervolume {frontier.hypervolume:,.0f}. A codec at {gap.target[0]:.2f}x and "
            f"{gap.target[1]:,.0f} MB/s, the open circle, would add "
            f"<b>{percent(gap.target_gain / frontier.hypervolume)}</b>."
        )
    else:
        headline = f"Hypervolume {frontier.hypervolume:,.0f}."

    longest = max(frontier.shapley)
    rows = []
    for i in sorted(range(len(marks)), key=lambda i: -frontier.shapley[i]):
        point = frontier.points[i]
        rows.append(
            f'<tr><th scope="row"><i class="key" style="background:var({colors[i]})"></i>{esc(point.label)}</th>'
            f"<td>{point.values[0]:.3f}</td><td>{point.values[1]:,.0f}</td>"
            f"<td>{result.front_probability[point.label]:.0%}</td>"
            f"{_bar(frontier.exclusive[i], longest, colors[i])}{_bar(frontier.shapley[i], longest, colors[i])}</tr>"
        )
    title = f"{result.corpus}, {result.session.title}"
    return (
        f"<figure><figcaption><h4>{esc(result.corpus)}</h4><p>{headline}</p></figcaption>"
        + scatter(frontier, marks, Scale(1.0, x_max * 1.06), Scale(0.0, y_max * 1.08), published, color, title, gap)
        + table(
            f"Hypervolume by codec, {title}",
            [
                th("Codec"), th("Ratio"), th("MB/s"), th("On frontier"),
                th("Exclusive", "wide"), th("Shapley", "wide"),
            ],
            rows,
            "data",
        )
        + "</figure>"
    )  # fmt: skip


def codec_section(audit: Audit, colors: dict[str, str]) -> str:
    drift = ""
    if audit.drift:
        (codec, corpus), times = max(audit.drift.items(), key=lambda item: item[1])
        drift = (
            f": the same {esc(codec)} binary ran {times:.1f}x faster on {esc(corpus)} in one session than "
            "in another"
        )
    parts = [
        "<section><h2>Codec frontiers</h2>"
        "<p>Hypervolume is the area a frontier covers: ratio above 1x, times decode MB/s. "
        "Exclusive is what would be lost without that codec. Shapley splits shared area evenly "
        f"among the codecs that cover it. Speeds compare only within one session{drift}.</p>"
    ]
    for session in sorted(audit.sessions, key=lambda s: (s.key == "direct", not s.raced)):
        results = [r for r in audit.codec if r.session is session]
        evolved = sorted({r.family for r in session.evolved})
        if not evolved and session.key != "direct":
            continue
        if evolved and not session.raced:
            parts.append(_timed_alone(session, named(evolved)))
            continue
        color = next((c for island, c in colors.items() if session.key.startswith(island)), "--blue")
        if evolved:
            heading = f"{named(evolved)} against references timed in the same session"
            legend = _legend([(color, named(evolved)), ("--reference", "Published codecs")])
        else:
            heading = "Every published reference"
            legend = ""
        caution = ""
        if evolved and (missing := missing_references(session, audit.direct, session.raced[0])):
            total = len(audit.direct.on(session.raced[0]))
            bounds = [b for r in results if (b := audit.conservative.get((session.key, r.corpus)))]
            if any(b.gain for b in bounds):
                left = named(f"{percent(b.gain_fraction)} on {esc(b.corpus)}" for b in bounds)
                effect = f"Granting them their faster direct-call speeds leaves {left}."
            elif bounds:
                effect = "At their faster direct-call speeds they would erase the whole gain."
            else:
                effect = "What they would leave of the gain is unknown."
            caution = (
                f"<p>{len(missing)} of the {total} published references never raced in this session. {effect}</p>"
            )
        parts.append(
            f'<h3>{esc(heading)}</h3><p class="note">{esc(session.protocol)}</p>{legend}{caution}'
            f'<div class="pair">{"".join(codec_figure(r, color, not evolved) for r in results)}</div>'
        )
    return "".join(parts) + "</section>"


def _timed_alone(session: CodecSession, family: str) -> str:
    rows = [
        f'<tr><th scope="row">{esc(r.name)}</th><td class="text">{esc(r.corpus)}</td>'
        f"<td>{r.ratio:.3f}</td><td>{r.decode_mbps:,.0f}</td></tr>"
        for r in session.runs
    ]
    return (
        f'<h3>{esc(family)}, timed alone</h3><p class="note">{esc(session.protocol)}</p>'
        "<p>No reference codec was timed in this session, so there is no gain to report yet.</p>"
        + table(
            f"Runs of {family}",
            [th("Codec"), th("Corpus", "text"), th("Ratio"), th("MB/s")],
            rows,
            "data narrow",
        )
    )


def _legend(items: Iterable[tuple[str, str]]) -> str:
    keys = "".join(
        f'<li><i class="key" style="background:var({color})"></i>{esc(name)}</li>' for color, name in items
    )
    return f'<ul class="legend">{keys}</ul>'


# ------------------------------------------------------------------- Arena frontiers


def arena_section(audit: Audit, arena_id: str, strata: dict[str, Frontier], colors: dict[str, str]) -> str:
    """Small multiples on shared axes, then who holds the hypervolume."""
    frontiers = list(strata.values())
    ranged = [f for f in frontiers if f.reference_hypervolume or f.reference_rule != "worst observed"]
    ranged = ranged or frontiers

    def shared_scale(k: int) -> Scale:
        objective = frontiers[0].objectives[k]
        best = [f.points[i].values[k] for f in frontiers for i in f.front]
        references = [f.objectives[k].reference for f in ranged]
        if objective.maximize:
            return Scale(min(references), max(best) * 1.08)
        high = max([*references, *best]) * 1.03
        low = min(best) * 0.75
        return Scale(0.0 if low < 0.2 * high else low, high)

    x, y = shared_scale(0), shared_scale(1)
    latest = max(p.generation for f in frontiers for p in f.points)
    figures, rows, everyone, islands = [], [], [], set()
    for stratum, frontier in strata.items():
        steps = hypervolume_by_generation(frontier)
        before = [i for i, p in enumerate(frontier.points) if p.generation < latest or not p.evolved]
        was = next((hv for g, hv in reversed(steps) if g < latest), 0.0)
        grew = frontier.hypervolume - was
        newest = {frontier.points[i].group for i in frontier.front if i not in before}
        marks = [
            Mark(
                label=short_name(p.label, stratum),
                values=p.values,
                color=colors.get(p.group, "--reference"),
                on_front=i in frontier.front,
                details=(
                    *((f"{v:,.0f}", o.label) for v, o in zip(p.values, frontier.objectives)),
                    (p.group, ""),
                    (compact(frontier.exclusive[i]), "exclusive hypervolume"),
                    (compact(frontier.shapley[i]), "Shapley share"),
                ),
            )
            for i, p in enumerate(frontier.points)
        ]
        change = f"<b>{percent(grew / was)}</b> in generation {latest}" if was and grew else f"no change in generation {latest}"
        figures.append(
            f"<figure><figcaption><h4>{esc(stratum)}</h4><p>{change if latest else ''}</p></figcaption>"
            + scatter(
                frontier, marks, x, y, before, colors.get(min(newest, default=""), "--blue"),
                f"{arena_id}, {stratum}", min_width=136, label_all=False,
            )
            + "</figure>"
        )  # fmt: skip
        shares = {k: v / frontier.hypervolume for k, v in frontier.by_group(frontier.shapley).items() if v > 0}
        islands |= shares.keys()
        segments = "".join(
            f'<i style="flex:{share:.4f};background:var({colors.get(k, "--reference")})"></i>'
            for k, share in sorted(shares.items())
        )
        words = ", ".join(f"{k} {share:.0%}" for k, share in sorted(shares.items()) if share >= 0.005)
        rows.append(
            f'<tr><th scope="row">{esc(stratum)}</th><td>{compact(was)}</td><td>{compact(frontier.hypervolume)}</td>'
            f"<td>{compact(frontier.evolved_gain) if frontier.evolved_gain is not None else 'no baseline'}</td>"
            f'<td class="wide"><span class="segments" role="img" aria-label="{esc(words)}">{segments}</span></td>'
            f'<td class="text">{esc(words)}</td></tr>'
        )
        for i in sorted(range(len(marks)), key=lambda i: (i not in frontier.front, -frontier.shapley[i])):
            p = frontier.points[i]
            everyone.append(
                f'<tr><td class="text">{esc(stratum)}</td><th scope="row"><i class="key" style="background:'
                f'var({marks[i].color})"></i>{esc(marks[i].label)}</th><td>{p.generation}</td>'
                + "".join(f"<td>{v:,.0f}</td>" for v in p.values)
                + f"<td>{'yes' if i in frontier.front else ''}</td><td>{compact(frontier.exclusive[i])}</td>"
                f"<td>{compact(frontier.shapley[i])}</td></tr>"
            )
    objectives = frontiers[0].objectives
    better = {(False, False): "Lower left", (True, True): "Upper right"}.get(
        (objectives[0].maximize, objectives[1].maximize), "One axis up, the other down"
    )
    unanchored = [s for s, f in strata.items() if f.evolved_gain is None]
    caveat = (
        f" {named(map(esc, unanchored))} has no baseline, so its hypervolume is measured from the "
        "worst candidate and does not compare with the others."
        if unanchored
        else ""
    )
    return (
        f"<section><h2>{esc(arena_id)}</h2><p>{better} is better. Shading is the area dominated, up to the "
        f"worst baseline. The colored part is what generation {latest} added.{caveat}</p>"
        + _legend((colors.get(k, "--reference"), k) for k in sorted(islands))
        + f'<div class="multiples">{"".join(figures)}</div>'
        + table(
            f"Hypervolume by sub-benchmark, {arena_id}",
            [
                th("Sub-benchmark"), th("Before"), th("Now"), th("Over baselines"),
                th("Shapley share by island", "wide"), th("", "text"),
            ],
            rows,
            "data",
        )
        + f"<details><summary>All {len(everyone)} candidates</summary>"
        + table(
            f"Candidates in {arena_id}",
            [
                th("Sub-benchmark", "text"), th("Candidate", "text"), th("Generation"),
                *(th(o.label) for o in objectives), th("On frontier"), th("Exclusive"), th("Shapley"),
            ],
            everyone,
            "data",
        )
        + "</details></section>"
    )  # fmt: skip


# ----------------------------------------------------------------------- Elo forest


def _forest_row(e: Estimate, label: str, scale: Scale, strong: bool = False) -> str:
    left, right = scale.at(e.low), scale.at(e.high)
    kind = "settled" if e.identified else "loose" if not (e.bounded_below or e.bounded_above) else "half"
    open_left = kind == "half" and not e.bounded_below
    open_right = kind == "half" and not e.bounded_above
    arrows = ""
    if e.low < scale.low or open_left:
        left = 0.0
        arrows += '<path class="arrow" d="M7 5L0 10L7 15"/>'
    if e.high > scale.high or open_right:
        right = 1.0
        arrows += '<svg x="100%" overflow="visible"><path class="arrow" d="M-7 5L0 10L-7 15"/></svg>'
    low = "open" if open_left else signed(e.low, 1)
    high = "open" if open_right else signed(e.high, 1)
    support = {
        "settled": "Settled by the matches",
        "half": "Bounded by the matches on one side only",
        "loose": "Not settled by the matches: the prior sets its size",
    }[kind]
    details = [
        (f"{signed(e.elo, 1)} Elo", "estimate"),
        (f"{low} to {high}", "95% interval"),
        (f"{e.p_value:.3f}", "two-sided bootstrap p"),
        (support, ""),
    ]
    return (
        f'<tr class="{kind}{" strong" if strong else ""}" data-tip="{tip(label, details)}">'
        f'<th scope="row">{esc(label)}</th>'
        f'<td class="lane"><svg width="100%" height="20" aria-hidden="true">'
        f'<line class="zero" x1="{scale.pct(0)}" x2="{scale.pct(0)}" y1="0" y2="20"/>'
        f'<line class="span" x1="{100 * left:.2f}%" x2="{100 * right:.2f}%" y1="10" y2="10"/>{arrows}'
        f'<circle cx="{scale.pct(e.elo)}" cy="10" r="5"/></svg></td>'
        f"<td><b>{signed(e.elo, 1)}</b></td><td>{low} to {high}</td></tr>"
    )


def elo_section(audit: Audit) -> str:
    a = audit.attribution
    groups: list[tuple[str, list[tuple[Estimate, str, bool]]]] = []
    text = "<p>No crossed candidate has been matched against its parents yet.</p>"
    if a.uplift:
        arenas = sorted({c.arena_id for c in a.crossings})
        groups.append(
            (
                f"Crossed candidate, {named(arenas)}",
                [
                    (a.uplift, "Over its average parent", True),
                    *((e, f"Over {e.name.removeprefix('vs ')}", False) for e in a.uplift_over),
                    (a.copying, "Part from copying the better parent", False),
                    (a.beyond_copying, "Part beyond copying", False),
                    (a.hybrid_coefficient, "Hybrid coefficient beside strategy tags", False),
                ],
            )
        )
        text = (
            f"<p>The crossed candidate is {a.uplift.elo:,.1f} Elo above the average of its parents, an "
            f"expected score of {1 / (1 + 10 ** (-a.uplift.elo / 400)):.0%}. "
            f"{a.copying.elo:,.1f} of that comes from keeping the better parent's answer on each "
            f"instance, which cannot lose. The other {a.beyond_copying.elo:,.1f} comes from answers "
            "better than both parents.</p>"
        )
    groups.append(("Models over all arenas", [(e, e.name, False) for e in a.models if e.name != "hybrid"]))
    clusters = a.table.clusters_by_arena()
    for arena, estimates in a.domains.items():
        groups.append((f"{arena}, {clusters[arena]} independent units", [(e, e.name, False) for e in estimates]))

    everything = [e for _, rows in groups for e, _, _ in rows]
    low = min(min(e.elo for e in everything) - 60, -100)
    high = max(max(e.high for e in everything if e.bounded_above) + 20, 100)
    scale = Scale(low, high)
    axis = "".join(
        f'<text class="tick" x="{scale.pct(t)}" y="14" text-anchor="middle">{signed(t)}</text>'
        for t in ticks(low, high, 6)
    )
    body = []
    for name, rows in groups:
        body.append(f'<tr class="group"><th scope="colgroup" colspan="4">{esc(name)}</th></tr>')
        body += [_forest_row(e, label, scale, strong) for e, label, strong in rows]
    head = [
        th("Quantity"), f'<th scope="col" class="lane"><svg width="100%" height="18" overflow="visible">{axis}</svg></th>',
        th("Elo"), th("95% interval"),
    ]  # fmt: skip
    legend = (
        '<ul class="legend forest-key"><li><svg width="26" height="14"><line class="span" x1="0" x2="26" y1="7" y2="7"/>'
        '<circle cx="13" cy="7" r="5"/></svg>Settled by the matches</li>'
        '<li class="half"><svg width="26" height="14"><line class="span" x1="0" x2="26" y1="7" y2="7"/>'
        '<path class="arrow" d="M7 2L0 7L7 12"/><circle cx="15" cy="7" r="5"/></svg>Bounded on one side, or off the axis</li>'
        '<li class="loose"><svg width="26" height="14"><line class="span" x1="0" x2="26" y1="7" y2="7"/>'
        '<circle cx="13" cy="7" r="5"/></svg>Not settled: the prior sets its size</li></ul>'
    )
    strategies = table(
        "Strategy tag estimates",
        [th("Tags that always appear together"), th("Elo"), th("95% interval")],
        [
            f'<tr><th scope="row">{esc(e.name)}</th><td>{signed(e.elo, 1)}</td><td>{signed(e.low, 1)} to {signed(e.high, 1)}</td></tr>'
            for e in sorted(a.strategies, key=lambda e: -e.elo)
        ],
        "data",
    )
    unsettled = sum(not e.identified for e in a.strategies)
    return (
        f"<section><h2>What crossing is worth</h2>{text}"
        "<p>Models and arenas are measured against the mean of the individual models. 100 Elo is an "
        f"expected score of 64%.</p>{legend}"
        f'<div data-chart>{table("Elo estimates with 95% intervals", head, body, "forest")}</div>'
        + "".join(families_figure(c) for c in a.crossings)
        + f"<details><summary>Strategy tags: {unsettled} of {len(a.strategies)} cannot be told apart from "
        f"the candidates that carry them</summary>{strategies}</details></section>"
    )


def families_figure(cross: CrossingRecord) -> str:
    rows = []
    families = cross.improved_by_family.items()
    for name, (improved, seen, _) in sorted(families, key=lambda f: -f[1][0] / f[1][1]):
        rows.append(
            f'<tr><th scope="row">{esc(name)}</th><td class="bar"><span class="track">'
            f'<i style="width:{100 * improved / seen:.1f}%;background:var(--blue)"></i></span>'
            f"<b>{improved / seen:.0%}</b></td><td>{improved} of {seen}</td></tr>"
        )
    return (
        f"<h3>Where the cross beat both parents</h3><p>{cross.better} of {cross.instances} instances in "
        f"{esc(cross.arena_id)}. It tied the better parent on the other {cross.equal}.</p>"
        if cross.cannot_lose
        else f"<h3>Where the cross beat both parents</h3><p>{cross.better} of {cross.instances} instances in "
        f"{esc(cross.arena_id)}, with {cross.worse} losses to the better parent.</p>"
    ) + table(
        "Share of instances where the cross beat both parents",
        [th("Family"), th("Share improved", "wide"), th("Instances")],
        rows,
        "data narrow",
    )


# ----------------------------------------------------------------- Plan and islands


def plan_section(audit: Audit) -> str:
    rows = [
        f'<tr><td>{r.rank}</td><td class="text"><b>{esc(r.what)}</b><br><span class="note">{esc(r.arena_id)}</span></td>'
        f'<td class="text">{esc(r.why)}</td>'
        + (
            f'<td>{percent(metric_change(r, audit.state))}<br><span class="note">{esc(r.gain_of)}</span></td>'
            if r.gain is not None
            else "<td>–</td>"
        )
        + f'<td class="text">{esc(r.basis)}</td></tr>'
        for r in audit.plan.recommendations
    ]
    return (
        "<section><h2>What to do next</h2><p>Measured gains already exist and only need copying. "
        "Projected ones carry over a ratio from another sub-benchmark. Open ones are room on the "
        "frontier that nobody has shown can be reached.</p>"
        + table(
            "Ranked recommendations",
            [th("#"), th("Do this", "text"), th("Why", "text"), th("Gain"), th("Basis", "text")],
            rows,
            "data plan",
        )
        + "</section>"
    )


STATUS_COLORS = {"leading": "--good", "trailing": "--reference", "stagnant": "--warning"}


def islands_section(audit: Audit) -> str:
    rows = []
    for review in audit.plan.arenas:
        if not any(i.candidates for i in review.islands):
            continue
        for i in review.islands:
            leads = [s + (" (alone)" if s in i.leads_uncontested else "") for s in i.leads]
            rows.append(
                f'<tr><td class="text">{esc(review.arena_id)}</td><th scope="row">{esc(i.island)}</th>'
                f'<td class="text"><i class="key" style="background:var({STATUS_COLORS.get(i.status, "--border")})"></i>'
                f'{i.status}</td><td>{"–" if i.last_generation is None else i.last_generation}</td>'
                f'<td class="text">{esc(", ".join(leads)) or "–"}</td>'
                f"<td>{f'{i.behind_best:.2f}x' if i.behind_best else '–'}</td><td>{i.cells_held or '–'}</td></tr>"
            )
    return (
        "<section><h2>Islands</h2><p>Stagnant means nothing new in the arena's latest generation. "
        "Alone means no other island has tried that sub-benchmark. Behind best is how many times "
        "worse the island's objective is where another island leads.</p>"
        + table(
            "Island status by arena",
            [
                th("Arena", "text"), th("Island", "text"), th("Status", "text"), th("Last generation"),
                th("Leads on", "text"), th("Behind best"), th("Cells held"),
            ],
            rows,
            "data",
        )
        + "</section>"
    )  # fmt: skip


# ----------------------------------------------------------------------------- Page

STYLE = """
:root {
  color-scheme: light dark;
  --page: light-dark(#f9f9f9, #0b0b0b);
  --surface: light-dark(#ffffff, #191919);
  --ink: light-dark(#191919, #efefef);
  --muted: light-dark(#666666, #9c9c9c);
  --grid: light-dark(#e7e7e7, #303030);
  --rule: light-dark(#c2c2c2, #474747);
  --border: light-dark(#e2e2e2, #2f2f2f);
  --reference: light-dark(#858585, #8a8a8a);
  --blue: light-dark(#257de0, #338ced);
  --orange: light-dark(#f47230, #e76624);
  --aqua: light-dark(#00b894, #00a888);
  --violet: light-dark(#6a4ce2, #9887ef);
  --good: #0aac23;
  --warning: #fbb315;
}
* { box-sizing: border-box; }
body {
  margin: 0; background: var(--page); color: var(--ink);
  font: 15px/1.5 system-ui, -apple-system, "Segoe UI", sans-serif;
}
main { max-width: 1160px; margin: 0 auto; padding: 32px 20px 64px; }
h1 { font-size: 26px; line-height: 1.2; margin: 0 0 6px; }
h2 { font-size: 20px; line-height: 1.3; margin: 0 0 8px; }
h3 { font-size: 16px; margin: 28px 0 4px; }
h4 { font-size: 14px; margin: 0; }
p { margin: 0 0 12px; }
p, li { max-width: 74ch; text-wrap: pretty; }
section { margin-top: 48px; }
.note, .axis-title, summary { color: var(--muted); font-size: 13px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(240px, 1fr)); gap: 16px; margin-top: 24px; }
.tile, figure { background: var(--surface); border: 1px solid var(--border); border-radius: 10px; padding: 16px; margin: 0; }
.tile p { margin: 0; color: var(--muted); font-size: 13px; }
.tile .value { color: var(--ink); font-size: 30px; font-weight: 600; line-height: 1.25; }
.pair { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 460px), 1fr)); gap: 16px; }
.multiples { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 210px), 1fr)); gap: 12px; margin-bottom: 16px; }
.multiples figure { padding: 12px; }
figcaption p { margin: 0 0 8px; font-size: 13.5px; }
.legend { display: flex; flex-wrap: wrap; gap: 4px 18px; list-style: none; padding: 0; margin: 0 0 12px; font-size: 13px; color: var(--muted); }
.legend li { display: flex; align-items: center; gap: 7px; }
.key { display: inline-block; flex: none; width: 10px; height: 10px; border-radius: 50%; margin-right: 7px; }
.legend .key { margin: 0; }

.plot-frame { padding: 0 6px 26px 44px; }
.axis-title { margin: 0 0 8px -44px; }
.axis-title.x { margin: 22px 0 0; text-align: right; }
.plot { display: block; width: 100%; overflow: visible; }
.multiples .plot-frame { padding-bottom: 18px; }
.tick { fill: var(--muted); font-size: 11.5px; font-variant-numeric: tabular-nums; }
.grid { stroke: var(--grid); }
.axis { stroke: var(--rule); }
.covered { fill: var(--reference); opacity: .13; }
.added { opacity: .2; }
.edge { fill: none; stroke: var(--reference); stroke-width: 1.5; vector-effect: non-scaling-stroke; }
.edge.new { stroke-width: 2; }
.dot { stroke: var(--surface); stroke-width: 2; paint-order: stroke; }
.hit { fill: transparent; }
.open { fill: var(--surface); stroke: var(--ink); stroke-width: 2; }
.name { fill: var(--muted); font-size: 11.5px; pointer-events: none; paint-order: stroke; stroke: var(--surface); stroke-width: 3; }
.name.front { fill: var(--ink); font-weight: 600; }
.mark:hover .dot, .mark:focus-visible .dot { stroke: var(--ink); }
.mark:focus { outline: none; }

.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-size: 13px; font-variant-numeric: tabular-nums; }
th, td { padding: 5px 10px 5px 0; text-align: right; vertical-align: middle; border-bottom: 1px solid var(--grid); }
thead th { color: var(--muted); font-weight: 500; white-space: nowrap; }
tbody th { font-weight: 500; text-align: left; white-space: nowrap; }
thead th:first-child, .text { text-align: left; }
.wide { width: 24%; text-align: left; }
.bar { text-align: left; min-width: 110px; white-space: nowrap; }
.narrow .bar { width: 50%; }
.track { display: inline-block; width: calc(100% - 52px); height: 10px; vertical-align: middle; }
.track i { display: block; height: 100%; border-radius: 0 4px 4px 0; }
.bar b { display: inline-block; width: 48px; text-align: right; font-weight: 500; }
.segments { display: flex; gap: 2px; height: 8px; min-width: 120px; }
.segments i { border-radius: 2px; min-width: 2px; }
.narrow { max-width: 520px; }
.plan td { vertical-align: top; padding-block: 9px; }
.plan td.text { min-width: 210px; max-width: 46ch; }
.plan td:last-child { min-width: 0; }

.forest { min-width: 640px; }
.forest td, .forest th { border: 0; padding-block: 2px; white-space: nowrap; }
.forest .lane { width: 58%; padding-inline: 4px 16px; }
.forest svg { display: block; }
.forest .group th { padding-top: 16px; font-weight: 600; }
.zero { stroke: var(--rule); }
.span { stroke: var(--ink); stroke-width: 2; }
.arrow { fill: none; stroke: var(--ink); stroke-width: 2; }
.forest circle, .forest-key circle { fill: var(--ink); stroke: var(--surface); stroke-width: 2; paint-order: stroke; }
.strong .span, .strong .arrow { stroke: var(--blue); stroke-width: 3; }
.strong circle { fill: var(--blue); }
.strong th { font-weight: 700; }
.loose .span, .loose .arrow { stroke: var(--rule); }
.loose circle, .forest-key .loose circle { fill: var(--surface); stroke: var(--reference); }
.loose td { color: var(--muted); }
.forest tr:hover:not(.group) { background: color-mix(in srgb, var(--ink) 5%, transparent); }
details { margin-top: 20px; }
summary { cursor: pointer; }
:focus-visible { outline: 2px solid var(--blue); outline-offset: 2px; }

#tip {
  position: fixed; inset: 0 auto auto 0; z-index: 1; max-width: 280px; padding: 8px 11px;
  background: var(--surface); border: 1px solid var(--rule); border-radius: 8px; font-size: 13px;
  box-shadow: 0 4px 14px rgb(0 0 0 / .16);
}
#tip p { margin: 0; color: var(--muted); }
#tip b { color: var(--ink); }
"""

SCRIPT = """
const tip = document.getElementById('tip');
let closing;
const hide = () => { tip.hidden = true; };
const later = () => { clearTimeout(closing); closing = setTimeout(hide, 150); };
function line(strong, rest) {
  const p = document.createElement('p'), b = document.createElement('b');
  b.textContent = strong;
  p.append(b, rest ? ' ' + rest : '');
  return p;
}
function show(mark) {
  clearTimeout(closing);
  const { title, rows } = JSON.parse(mark.dataset.tip);
  tip.replaceChildren(line(title, ''), ...rows.map(([value, what]) => what ? line(value, what) : line('', value)));
  tip.hidden = false;
  const at = (mark.querySelector('.dot, .lane circle') ?? mark).getBoundingClientRect();
  const left = at.left + at.width / 2 - tip.offsetWidth / 2;
  const above = at.top - tip.offsetHeight - 8;
  tip.style.translate =
    `${Math.max(8, Math.min(left, innerWidth - tip.offsetWidth - 8))}px ${above > 8 ? above : at.bottom + 8}px`;
}
document.addEventListener('pointerover', event => {
  if (tip.contains(event.target)) return clearTimeout(closing);
  const mark = event.target.closest('[data-tip]');
  mark ? show(mark) : later();
});
document.addEventListener('focusin', event => event.target.matches('[data-tip]') ? show(event.target) : hide());
document.addEventListener('scroll', hide, { passive: true, capture: true });
document.addEventListener('keydown', event => {
  if (event.key === 'Escape') return hide();
  const step = { ArrowRight: 1, ArrowDown: 1, ArrowLeft: -1, ArrowUp: -1 }[event.key];
  const mark = event.target.closest('.mark');
  if (!step || !mark) return;
  event.preventDefault();
  const marks = [...mark.closest('[data-chart]').querySelectorAll('.mark')];
  const next = marks[(marks.indexOf(mark) + step + marks.length) % marks.length];
  mark.tabIndex = -1;
  next.tabIndex = 0;
  next.focus();
});
"""


def island_colors(state: ArenaState) -> dict[str, str]:
    """A fixed hue per island. Three solver hues stay distinct under color blindness."""
    islands = {c.island for c in state.candidates.values()} - {BASELINE_ISLAND, HYBRID_ISLAND}
    return dict(zip(sorted(islands), ("--blue", "--aqua", "--orange"))) | {HYBRID_ISLAND: "--violet"}


def _tile(label: str, value: str, note: str) -> str:
    return f'<div class="tile"><p>{esc(label)}</p><p class="value">{esc(value)}</p><p>{esc(note)}</p></div>'


def _tiles(audit: Audit) -> str:
    tiles = []
    uplift = audit.attribution.uplift
    if uplift:
        tiles.append(
            _tile(
                "Crossed candidate over its average parent",
                f"{signed(uplift.elo, 1)} Elo",
                f"95% interval {signed(uplift.low, 1)} to {signed(uplift.high, 1)}",
            )
        )
    for session in audit.sessions:
        results = [r for r in audit.codec if r.session is session and r.gain_ci]
        proven = [proven_gain(session, audit.direct, r.corpus) for r in results]
        if any(proven):
            family = named(sorted({r.family for r in session.evolved}))
            total = len(audit.direct.on(results[0].corpus))
            raced = total - len(missing_references(session, audit.direct, results[0].corpus))
            label = f"Hypervolume gain of {family}"
            note = f"over the {total} published codecs on {' / '.join(r.corpus for r in results)}"
            if raced < total:
                label += ", at least"
                beside = " / ".join(percent(r.frontier.evolved_gain_fraction, 0) for r in results)
                note += f". Over the {raced} raced: {beside}"
            value = " / ".join("unknown" if v is None else percent(v, 0) for v in proven)
            tiles.append(_tile(label, value, note))
    grown = []
    for review in audit.plan.arenas:
        for stratum, frontier in review.frontiers.strata.items():
            steps = hypervolume_by_generation(frontier)
            if len(steps) > 1 and steps[-2][1] > 0:
                grown.append((steps[-1][1] / steps[-2][1] - 1, review.arena_id, stratum, steps[-1][0]))
    if grown:
        gain, arena_id, stratum, generation = max(grown)
        tiles.append(
            _tile(
                f"Largest hypervolume gain in generation {generation}",
                percent(gain, 0),
                f"{arena_id}, {stratum}",
            )
        )
    return f'<div class="tiles">{"".join(tiles)}</div>'


def render_dashboard(audit: Audit) -> str:
    colors = island_colors(audit.state)
    arenas = "".join(
        arena_section(audit, review.arena_id, review.frontiers.strata, colors)
        for review in audit.plan.arenas
        if review.frontiers.strata
        and [o.name for o in next(iter(review.frontiers.strata.values())).objectives] != ["ratio", "decode_mbps"]
    )
    limits = "".join(f"<li>{esc(limit)}</li>" for limit in audit.limits)
    a = audit.attribution
    return (
        '<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<meta name="color-scheme" content="light dark"><title>Meta-evolution audit</title>'
        f"<style>{STYLE}</style></head><body><main>"
        "<h1>Meta-evolution audit</h1>"
        f"<p>{len(audit.state.candidates)} candidates and {len(a.table.matches)} verified matches from the arena archive.</p>"
        f"{_tiles(audit)}{codec_section(audit, colors)}{arenas}{elo_section(audit)}"
        f"{plan_section(audit)}{islands_section(audit)}"
        f"<section><h2>Limits</h2><ul>{limits}</ul>"
        f'<p class="note">Archive sha256 {audit.state.sha256[:16]}. {a.n_boot:,} bootstrap resamples, seed {a.seed}.</p>'
        f'</section></main><div id="tip" role="tooltip" hidden></div><script>{SCRIPT}</script></body></html>\n'
    )
