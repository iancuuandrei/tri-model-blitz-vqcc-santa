mod beam;
mod build;
mod dag;
mod data;
mod egraph;
mod factor;
mod lns;
mod pool;
mod repair;
mod theorem;

use data::*;
use rayon::prelude::*;
use std::io::Write;
use std::time::Instant;
const PUZZLES: &str = "../../data/official/puzzles.csv";
const WARM: &str = "../../competitors/neon_gen2_mitm_lll/submission_official_1000_v4_151889.csv";
const DONORS: [&str; 3] = [
    "submission_championship_v3.csv",
    "submission_acd_lattice_v3.csv",
    "submission_official_1000.csv",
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
            "09ef2f13114a70ebb01de4a9b401ebb4648e3a139c69a14fb73bed55ea124610",
        ),
        (
            DONORS[0],
            "1a581b8ace8c5917298aa6445465508cd995a6a64f0803246045c321d17dbf41",
        ),
        (
            DONORS[1],
            "902bf0da773eeb3c54f34ec24ae84bbcececf61280f8f1e73d7bbc5a270ebe35",
        ),
        (
            DONORS[2],
            "81d5a0f4b6a2cbf008bba3933a7805afe41415b21ec544b0a284886ed9049e40",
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
    assert!(safe(&name) && (from.is_empty() || safe(&from)));
    assert!(
        name != from && !name.starts_with("submission_"),
        "choose a new checkpoint name"
    );
    let clock = Instant::now();
    rayon::ThreadPoolBuilder::new()
        .num_threads(12)
        .build_global()
        .unwrap();
    check_sources();
    let ps = puzzles(PUZZLES);
    assert_eq!(ps.len(), 1000);
    let warm = read_prog(WARM, &ps);
    assert_eq!(score(&warm), 151889);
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
    let mut results = inc.clone();
    let mut f = std::fs::File::create(format!("{name}.tsv")).unwrap();
    writeln!(f,"id\tfamily\twarm\tin\tcandidate\tout\tbasis\tcovered\thubs\tbank\tshifts\thits\tcuts\taccepted\tms").unwrap();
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
                assert!(matches!(
                    mode.as_str(),
                    "paid"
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
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{ms}",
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
                s.changes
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
