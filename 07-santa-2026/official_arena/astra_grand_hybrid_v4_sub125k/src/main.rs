mod bank;
mod beam;
mod build;
mod dag;
mod data;
mod egraph;
mod factor;
mod lns;
mod order;
mod pivot;
mod pool;
mod repair;
mod theorem;

use data::*;
use rayon::prelude::*;
use std::io::Write;
use std::time::Instant;
const PUZZLES: &str = "../../data/official/puzzles.csv";
const WARM: &str = "inputs/sub_official_superfusion_v6.csv";
const DONORS: [&str; 5] = [
    "inputs/submission_theorem_b_rust.csv",
    "inputs/submission_official_1000_v7_144702.csv",
    "inputs/submission_neon_bank_mitm.csv",
    "inputs/submission_moonshot_lattice_div.csv",
    "inputs/submission_championship_v3.csv",
];
fn score(v: &[Prog]) -> usize {
    v.iter().map(Vec::len).sum()
}
fn safe(s: &str) -> bool {
    !s.is_empty() && s.bytes().all(|c| c.is_ascii_alphanumeric() || c == b'_')
}
// The local snapshots are inputs to the search. Pin them separately from
// the independent, on-disk verification of every published submission.
fn check_sources() {
    use sha2::{Digest, Sha256};
    let files = [
        (
            PUZZLES,
            "b0c70d849eca078a0e1cf9a4f7b47fd40b7435663f6f84de6725f84724500428",
        ),
        (
            WARM,
            "7ff81eb7caad40eb94bc3e1a22d5aac541f4a487c4e1ff8d4e51a1968bdb8fd6",
        ),
        (
            DONORS[0],
            "a725a497e7d4eb4089053046c9ee1fc98a17b67013077a3a036331aa5122e30c",
        ),
        (
            DONORS[1],
            "cac1bceb25220d0c4be1adeea48cbf09917056ab6875d0413563dc1c467fbea7",
        ),
        (
            DONORS[2],
            "b8048d737207d07ef5a134a600157c93f2a1c45847e13a73aa6199de97f21023",
        ),
        (
            DONORS[3],
            "b1890f09896fd6ac6baffe2e55d59ba0d83a984f41b32ee852183ec065f790b8",
        ),
        (
            DONORS[4],
            "1a581b8ace8c5917298aa6445465508cd995a6a64f0803246045c321d17dbf41",
        ),
    ];
    for (path, expected) in files {
        let bytes = std::fs::read(path).unwrap();
        assert_eq!(
            format!("{:x}", Sha256::digest(bytes)),
            expected,
            "changed input {path}"
        );
    }
}
fn main() {
    let a: Vec<_> = std::env::args().skip(1).collect();
    let get = |key: &str, otherwise: &str| {
        a.windows(2)
            .find(|x| x[0] == key)
            .map_or(otherwise.to_string(), |w| w[1].clone())
    };
    let name = get("--name", "candidate");
    let from = get("--from", "");
    let mode = get("--mode", "all");
    let rounds: usize = get("--rounds", "3").parse().unwrap();
    let seed: V = get("--seed", "20261225").parse().unwrap();
    let width: usize = get("--width", "5").parse().unwrap();
    let only = get("--only", "");
    order::ENABLED.store(
        a.iter().any(|a| a == "--order-dp"),
        std::sync::atomic::Ordering::Relaxed,
    );
    assert!(safe(&name) && (from.is_empty() || safe(&from)));
    assert!(
        name != from && !name.starts_with("submission_") && name != "per_puzzle",
        "choose a new checkpoint name"
    );
    let clock = Instant::now();
    rayon::ThreadPoolBuilder::new()
        .num_threads(get("--threads", "8").parse::<usize>().unwrap().clamp(1, 8))
        .build_global()
        .unwrap();
    check_sources();
    let ps = puzzles(PUZZLES);
    assert_eq!(ps.len(), 1000);
    let warm = read_prog(WARM, &ps);
    assert_eq!(score(&warm), 144701);
    let mut donors = vec![warm.clone()];
    let mut inc = warm.clone();
    for file in DONORS {
        let v = read_prog(file, &ps);
        for (c, b) in v.iter().zip(&mut inc) {
            if c.len() < b.len() {
                *b = c.clone()
            }
        }
        eprintln!("{file}: {}, fused={}", score(&v), score(&inc));
        donors.push(v)
    }
    if !from.is_empty() {
        let v = read_prog(&format!("{from}.csv"), &ps);
        for (c, b) in v.iter().zip(&mut inc) {
            if c.len() < b.len() {
                *b = c.clone()
            }
        }
    }
    let mut queue: Vec<_> = (0..ps.len())
        .filter(|&i| {
            only.is_empty()
                || only
                    .split(',')
                    .any(|k| ps[i].id.ends_with(k) || ps[i].family == k)
        })
        .collect();
    assert!(!queue.is_empty(), "no matching puzzle");
    queue.sort_by_key(|&i| std::cmp::Reverse((1000 * inc[i].len() / ps[i].t.len(), inc[i].len())));
    if mode == "pivot" || mode == "bank" || get("--top", "") != "" {
        queue.sort_by_key(|&i| std::cmp::Reverse(inc[i].len()));
    }
    let top: usize = get("--top", "1000").parse().unwrap();
    queue.truncate(top);
    let exclude = get("--exclude", "");
    if !exclude.is_empty() {
        assert!(safe(&exclude));
        let txt = std::fs::read_to_string(format!("{exclude}.tsv")).unwrap();
        let ex: std::collections::BTreeSet<_> = txt
            .lines()
            .skip(1)
            .map(|row| row.split('\t').next().unwrap())
            .collect();
        queue.retain(|&i| !ex.contains(ps[i].id.as_str()));
        assert!(!queue.is_empty());
    }
    let mut results = inc.clone();
    let mut f = std::fs::File::create(format!("{name}.tsv")).unwrap();
    writeln!(f,"id\tfamily\twarm\tin\tcandidate\tout\tbasis\tcovered\thubs\tbank\tshifts\thits\tcuts\taccepted\tbank_before\tbank_after\tbucket_hits\tgauss_hits\tms").unwrap();
    eprintln!(
        "{} search jobs mode={mode} initial={}",
        queue.len(),
        score(&inc)
    );
    let out = format!("{name}.csv");
    for (batch, jobs) in queue.chunks(100).enumerate() {
        let work: Vec<_> = jobs
            .par_iter()
            .map(|&i| {
                let p = &ps[i];
                let start = Instant::now();
                let original = &inc[i];
                let mut best = original.clone();
                let mut stats = lns::Counts::default();
                let mut candidate = 0;
                if matches!(mode.as_str(), "theorem" | "all" | "scan") {
                    if let Some(q) = build::solve(p, &best, &mut stats, seed, width, rounds, &mode)
                    {
                        candidate = q.len();
                        if q.len() < best.len() {
                            best = q
                        }
                    }
                }
                if matches!(mode.as_str(), "hybrid" | "all") {
                    let new = build::replace(p, &best, &mut stats, seed, width, rounds);
                    if new.len() < best.len() {
                        best = new
                    }
                }
                if matches!(mode.as_str(), "small" | "all") {
                    let new = build::small_repair(p, &best, &mut stats, seed, width, rounds);
                    if new.len() < best.len() {
                        best = new
                    }
                }
                if matches!(mode.as_str(), "wide" | "all") {
                    best = bank::wide::run(p, &best, &mut stats, seed, width, rounds);
                }
                if matches!(mode.as_str(), "bank" | "all") {
                    best = bank::run(p, &best, &mut stats, seed, width, rounds);
                }
                if matches!(mode.as_str(), "deep" | "all") {
                    let ds: Vec<_> = donors.iter().map(|d| decode(p, &d[i]).unwrap()).collect();
                    best = bank::deep::run(p, &best, &ds, &mut stats, seed, width, rounds);
                }
                if matches!(mode.as_str(), "pivot" | "all") {
                    let ds: Vec<_> = donors.iter().map(|d| decode(p, &d[i]).unwrap()).collect();
                    best = pivot::improve(p, &best, &ds, &mut stats, seed, width, rounds);
                }
                if matches!(mode.as_str(), "paid" | "all") {
                    best = repair::paid::run(p, &best, &mut stats, seed, width, rounds);
                }
                if matches!(mode.as_str(), "beam" | "all") {
                    best = lns::optimize(p, &best, &mut stats, seed, width, rounds);
                }
                if matches!(mode.as_str(), "fusion" | "walk" | "all") {
                    if best.len() > p.required() {
                        if mode != "walk" {
                            let others: Vec<_> = donors
                                .iter()
                                .filter(|v| v[i] != best)
                                .map(|d| decode(p, &d[i]).unwrap())
                                .collect();
                            let (v, s) = egraph::run(p, &best, &others, 1, seed);
                            stats.calls += s.calls;
                            stats.changes += s.changes;
                            if v.len() < best.len() {
                                best = v
                            }
                        }
                        let (v, s) = repair::walk::explore(p, &best, rounds, width, seed, true);
                        stats.calls += s.calls;
                        stats.changes += s.changes;
                        if v.len() < best.len() {
                            best = v
                        }
                    }
                }
                if matches!(mode.as_str(), "compact" | "all") && best.len() > p.required() {
                    best = repair::shorten(p, &best, rounds, 2);
                    best = egraph::compress(p, &best, 2);
                }
                assert!(matches!(
                    mode.as_str(),
                    "pivot"
                        | "bank"
                        | "wide"
                        | "deep"
                        | "compact"
                        | "paid"
                        | "hybrid"
                        | "small"
                        | "fuse"
                        | "fusion"
                        | "theorem"
                        | "all"
                        | "scan"
                        | "beam"
                        | "walk"
                ));
                assert!(best.len() <= original.len() && decode(p, &best).is_some());
                (i, best, stats, candidate, start.elapsed().as_millis())
            })
            .collect();
        for (i, best, s, raw, ms) in work {
            let p = &ps[i];
            writeln!(
                f,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{ms}",
                p.id,
                p.family,
                warm[i].len(),
                inc[i].len(),
                raw,
                best.len(),
                s.basis,
                s.covered,
                s.hubs,
                s.bank,
                s.shifts,
                s.hits,
                s.calls,
                s.changes,
                s.bank_before,
                s.bank_after,
                s.bucket,
                s.gauss
            )
            .unwrap();
            results[i] = best;
        }
        let done = ((batch + 1) * 100).min(queue.len());
        if done == queue.len() || batch % 2 == 0 {
            output(&out, &ps, &results);
        }
        eprintln!(
            "{done}/{} verified internally score={} delta=-{} elapsed={:.2}s",
            queue.len(),
            score(&results),
            score(&inc) - score(&results),
            clock.elapsed().as_secs_f32()
        );
    }
    assert_eq!(results, read_prog(&out, &ps));
}
#[cfg(test)]
mod tests;
