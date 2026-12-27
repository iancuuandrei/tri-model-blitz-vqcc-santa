"""Audits the arena archive and writes the report, plan, dashboard and raw numbers.

    python run_meta_audit.py [--db PATH] [--codecs DIR] [--out DIR] [--resamples 1000] [--seed 20261225]

Inputs are only read. The same inputs, resamples and seed give identical files.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import sys
from typing import Any

from arena_io import (
    CODEC_ROOT,
    DEFAULT_DB,
    PLUGIN_ROOT,
    ArenaState,
    CodecSession,
    load_arena_state,
    load_codec_sessions,
    timed_alone,
)
from extended_bt import Attribution, Estimate, attribute
from migration_planner import Plan, build_plan, named, render_report
from pareto_hv import (
    CodecFrontier,
    ConservativeGain,
    codec_frontier,
    codec_frontier_3d,
    conservative_gain,
    hypervolume_by_generation,
    pooled_gain,
    proven_gain,
    session_drift,
)
from pareto_viz import render_dashboard

FEW_UNITS = 10  # below this many independent units, bootstrap intervals are rough


@dataclass
class Audit:
    state: ArenaState
    sessions: list[CodecSession]
    refused_reports: list[str]
    codec: list[CodecFrontier]
    conservative: dict[tuple[str, str], ConservativeGain]  # by session key and corpus
    drift: dict[tuple[str, str], float]  # by codec and corpus
    attribution: Attribution
    plan: Plan
    limits: list[str] = field(default_factory=list)

    @property
    def direct(self) -> CodecSession:
        return next(s for s in self.sessions if s.key == "direct")


def _limits(audit: Audit) -> list[str]:
    """What the numbers cannot show, stated from the data itself."""
    limits = []
    crossings = audit.attribution.crossings
    if len(crossings) == 1:
        cross = crossings[0]
        text = f"All evidence on crossing comes from one candidate, {cross.label} in {cross.arena_id}."
        if cross.cannot_lose:
            text += (
                " It matches or beats its better parent on every instance, so some uplift was certain."
                " Only the size is informative."
            )
        limits.append(text)
    if alone := timed_alone(audit.sessions):
        limits.append(
            f"The gain of {named(alone)} is unknown, because no reference codec was timed in the same session."
        )
    proven = {
        run.family
        for session in audit.sessions
        if any(proven_gain(session, audit.direct, corpus) for corpus in session.raced)
        for run in session.evolved
    }
    for session in audit.sessions:
        unproven = sorted({r.family for r in session.evolved} - proven)
        if session.raced and unproven:
            raced = len({r.name for r in session.runs if not r.evolved})
            total = len({r.name for r in audit.direct.runs})
            limits.append(
                f"{named(unproven)} raced only {raced} of the {total} published references. Over all of them "
                "the gain may be zero."
            )
    timed_once = {r.family for s in audit.sessions if s.raced for r in s.evolved if len(r.decode_rounds) == 1}
    if timed_once:
        limits.append(
            f"Decode intervals for {named(sorted(timed_once))} rest on one timed run per level. They cover "
            "noise inside that run, not drift between runs."
        )
    if audit.drift:
        limits.append(
            f"One binary ran up to {max(audit.drift.values()):.1f}x faster in one timing session than in "
            "another, so codec gains are only computed inside one session."
        )
    clusters = audit.attribution.table.clusters_by_arena()
    few = [arena for arena, n in sorted(clusters.items()) if n < FEW_UNITS]
    if few:
        limits.append(
            f"{named([f'{a} ({clusters[a]})' for a in few])} have very few independent units, so their "
            "Elo intervals are rough."
        )
    for review in audit.plan.arenas:
        islands = [i for i in review.islands if i.candidates]
        metrics = sorted(
            {
                str(m.metadata["metric"])
                for m in audit.attribution.table.matches
                if m.arena_id == review.arena_id and "metric" in m.metadata
            }
        )
        if islands and metrics and all(i.status == "unmeasured" for i in islands):
            limits.append(
                f"{review.arena_id} matches compare {named(metrics)}, not measured performance. Its Elo "
                "says nothing about speed."
            )
        if islands and review.frontiers.skipped:
            limits.append(f"{review.arena_id} has no Pareto frontier: {review.frontiers.skipped}.")
    if audit.refused_reports:
        limits.append(f"Referee reports not used: {'; '.join(audit.refused_reports)}.")
    return limits


def run_audit(
    db_path: Path = DEFAULT_DB,
    codec_root: Path = CODEC_ROOT,
    n_boot: int = 1000,
    seed: int = 20261225,
) -> Audit:
    state = load_arena_state(db_path)
    sessions, refused = load_codec_sessions(codec_root)
    direct = next(s for s in sessions if s.key == "direct")
    attribution = attribute(state, n_boot, seed)
    audit = Audit(
        state=state,
        sessions=sessions,
        refused_reports=refused,
        codec=[codec_frontier(s, corpus, seed=seed) for s in sessions for corpus in s.corpora],
        conservative={
            (s.key, corpus): bound
            for s in sessions
            for corpus in s.corpora
            if (bound := conservative_gain(s, direct, corpus))
        },
        drift=session_drift(sessions),
        attribution=attribution,
        plan=build_plan(state, sessions, attribution.crossings),
    )
    audit.limits = _limits(audit)
    return audit


# --------------------------------------------------------------------------- Output


def _estimate(e: Estimate | None) -> dict[str, Any] | None:
    if e is None:
        return None
    return {
        "name": e.name,
        "elo": e.elo,
        "ci95": [e.low, e.high],
        "p_value": e.p_value,
        "bounded_by_matches": {"below": e.bounded_below, "above": e.bounded_above},
        "significant": e.significant,
    }


def _codec_json(audit: Audit, result: CodecFrontier) -> dict[str, Any]:
    frontier, session, corpus = result.frontier, result.session, result.corpus
    bound = audit.conservative.get((session.key, corpus))
    with_encode = codec_frontier_3d(session, corpus)
    return {
        "hypervolume": frontier.hypervolume,
        "published_hypervolume": frontier.reference_hypervolume,
        "evolved_gain": frontier.evolved_gain,
        "evolved_gain_fraction": frontier.evolved_gain_fraction,
        "evolved_gain_ci95": result.gain_ci,
        "conservative_gain": asdict(bound) if bound else None,
        "proven_gain_fraction": (
            proven_gain(session, audit.direct, corpus) if corpus in session.raced else None
        ),
        "gain_if_scored_against_direct_timings": (
            pooled_gain(session, audit.direct, corpus) if session.evolved else None
        ),
        "codecs": [
            {
                "name": p.label,
                "evolved": p.evolved,
                "ratio": p.values[0],
                "decode_mbps": p.values[1],
                "on_front": i in frontier.front,
                "front_probability": result.front_probability[p.label],
                "exclusive": frontier.exclusive[i],
                "shapley": frontier.shapley[i],
            }
            for i, p in enumerate(frontier.points)
        ],
        "gaps": [asdict(g) for g in frontier.gaps],
        "with_encode_speed": (
            {
                "hypervolume": with_encode.hypervolume,
                "front": [with_encode.points[i].label for i in with_encode.front],
            }
            if with_encode
            else None
        ),
    }


def audit_json(audit: Audit) -> dict[str, Any]:
    a = audit.attribution
    return {
        "archive": {
            "path": audit.state.source,
            "sha256": audit.state.sha256,
            "candidates": len(audit.state.candidates),
            "matches": len(audit.state.matches),
        },
        "codec_sessions": {
            s.key: {
                "protocol": s.protocol,
                "corpora": {r.corpus: _codec_json(audit, r) for r in audit.codec if r.session is s},
            }
            for s in audit.sessions
        },
        "drift_between_sessions": {f"{c} on {k}": v for (c, k), v in audit.drift.items()},
        "attribution": {
            "matches_used": len(a.table.matches),
            "excluded_unverified": a.table.excluded_unverified,
            "independent_units": a.table.clusters_by_arena(),
            "resamples": a.n_boot,
            "seed": a.seed,
            "prior_sd_elo": asdict(a.priors),
            "uplift": _estimate(a.uplift),
            "uplift_over_each_parent": [_estimate(e) for e in a.uplift_over],
            "uplift_from_copying_better_parent": _estimate(a.copying),
            "uplift_beyond_copying": _estimate(a.beyond_copying),
            "uplift_ci95_if_matches_were_independent": a.match_level_interval,
            "hybrid_coefficient_beside_strategy_tags": _estimate(a.hybrid_coefficient),
            "models": [_estimate(e) for e in a.models],
            "domains": {arena: [_estimate(e) for e in v] for arena, v in a.domains.items()},
            "strategies": [_estimate(e) for e in a.strategies],
            "specifications": [asdict(s) for s in a.specifications],
            "strategy_prior_sensitivity": [
                {"strategy_prior_sd": sd, "hybrid_coefficient": c, "uplift": u}
                for sd, c, u in a.strategy_prior_sensitivity
            ],
            "tags_only_on_crosses": a.absorbed_tags,
            "tags_shared_by_every_opponent": a.inert_tags,
            "crossings": [asdict(c) for c in a.crossings],
            "head_to_head": [asdict(h) for h in a.head_to_head],
            "newton_iterations": a.newton_iterations,
            "largest_newton_vs_lbfgs_gap_elo": a.optimizer_gap_elo,
            "outcomes_disagreeing_with_scores": a.outcomes_disagreeing_with_scores,
        },
        "limits": audit.limits,
    }


def _json(value: dict[str, Any]) -> str:
    return json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n"


def write_outputs(audit: Audit, out_dir: Path) -> list[Path]:
    plan = {"archive_sha256": audit.state.sha256, **audit.plan.to_json()}
    contents = {
        "META_REPORT.md": render_report(audit),
        "pareto_frontier_dashboard.html": render_dashboard(audit),
        "migration_plan.json": _json(plan),
        "meta_audit.json": _json(audit_json(audit)),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, text in contents.items():
        (out_dir / name).write_text(text, encoding="utf-8", newline="\n")
    return [out_dir / name for name in contents]


def _print_summary(audit: Audit) -> None:
    a = audit.attribution
    print(f"archive   sha256 {audit.state.sha256[:16]}, {len(a.table.matches)} verified matches")
    for result in audit.codec:
        f = result.frontier
        if result.gain_ci:
            low, high = result.gain_ci
            proven = proven_gain(result.session, audit.direct, result.corpus)
            raced, total = sum(not p.evolved for p in f.points), len(audit.direct.on(result.corpus))
            print(
                f"codec     {result.session.key} {result.corpus}: hypervolume "
                f"{f.reference_hypervolume:,.1f} -> {f.hypervolume:,.1f} "
                f"({f.evolved_gain_fraction:+.1%}, 95% CI {low:+,.0f} to {high:+,.0f}) "
                f"over {raced} of {total} references, "
                + ("unknown" if proven is None else f"at least {proven:+.1%}")
                + " over all"
            )
    for review in audit.plan.arenas:
        for stratum, f in review.frontiers.strata.items():
            if len(steps := hypervolume_by_generation(f)) > 1:
                (_, before), (generation, now) = steps[-2:]
                print(
                    f"arena     {review.arena_id} {stratum}: hypervolume {before:,.0f} -> {now:,.0f} "
                    f"in generation {generation}"
                )
    for e in [a.uplift, a.copying, a.beyond_copying, *a.uplift_over]:
        if e:
            print(f"elo       {e.name}: {e.elo:+.1f}, 95% CI {e.low:+.1f} to {e.high:+.1f}")
    for r in audit.plan.recommendations[:3]:
        print(f"next      {r.rank}. {r.what} ({r.arena_id}, {r.basis})")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit the arena archive.")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB, help="arena database to read")
    parser.add_argument("--codecs", type=Path, default=CODEC_ROOT, help="codec project to read")
    parser.add_argument("--out", type=Path, default=PLUGIN_ROOT, help="directory for the outputs")
    parser.add_argument("--resamples", type=int, default=1000, help="bootstrap resamples")
    parser.add_argument("--seed", type=int, default=20261225)
    args = parser.parse_args(argv)
    if args.resamples < 100:
        parser.error("--resamples must be at least 100 for a 95% interval")
    audit = run_audit(args.db, args.codecs, args.resamples, args.seed)
    written = write_outputs(audit, args.out)
    _print_summary(audit)
    for path in written:
        print(f"wrote     {path}")
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    raise SystemExit(main())
