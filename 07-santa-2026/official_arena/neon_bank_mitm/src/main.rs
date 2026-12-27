mod bank_v2;
mod dag;
mod engine;
mod grandmaster_v4;

use anyhow::Result;
use clap::Parser;
use rayon::prelude::*;
use referee::{
    Coverage, Program, Submission, file_sha256, read_puzzles, read_submission, write_submission,
};
use serde::Serialize;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

#[derive(Parser, Debug)]
struct Cli {
    #[arg(long)]
    input: PathBuf,
    #[arg(long)]
    output: Option<PathBuf>,
    #[arg(long)]
    report_json: Option<PathBuf>,
    #[arg(long)]
    warm_start: Vec<PathBuf>,
    #[arg(long)]
    donor: Vec<PathBuf>,
    #[arg(long, default_value_t = 6)]
    threads: usize,
    #[arg(long, default_value_t = 1)]
    intensity: usize,
    #[arg(long, default_value_t = 40)]
    lns_rounds: usize,
    #[arg(long)]
    limit_puzzles: Option<usize>,
    #[arg(long, default_value_t = 20261225)]
    seed: u64,
}

#[derive(Serialize)]
struct BitBucket {
    puzzles: usize,
    targets: usize,
    old_ops: usize,
    new_ops: usize,
    ops_per_target: f64,
}

#[derive(Serialize)]
struct ReportJson {
    total_puzzles: usize,
    total_targets: usize,
    lower_bound: usize,
    warm_start_score: usize,
    verified_score: usize,
    saved_vs_warm_start: isize,
    improved_puzzles: usize,
    ops_per_target: f64,
    runtime_secs: f64,
    threads: usize,
    intensity: usize,
    lns_rounds: usize,
    submission_sha256: Option<String>,
    bit_width_breakdown: BTreeMap<String, BitBucket>,
    family_breakdown: BTreeMap<String, BitBucket>,
    per_strategy_wins: BTreeMap<String, usize>,
}

fn bit_label(bits: u32) -> &'static str {
    match bits {
        0..=10 => "bits_01_10",
        11..=20 => "bits_11_20",
        21..=30 => "bits_21_30",
        31..=40 => "bits_31_40",
        41..=50 => "bits_41_50",
        _ => "bits_51_60",
    }
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    rayon::ThreadPoolBuilder::new()
        .num_threads(cli.threads)
        .build_global()?;

    let raw_in = fs::read(&cli.input)?;
    let mut puzzles = read_puzzles(&raw_in)?;
    let total_all = puzzles.len();

    let mut incumbents: BTreeMap<String, Program> = BTreeMap::new();
    let mut donor_pools: BTreeMap<String, Vec<Program>> = BTreeMap::new();
    for ws in cli.warm_start.iter().chain(cli.donor.iter()) {
        if !ws.exists() {
            eprintln!("Skipping missing warm-start/donor {:?}", ws);
            continue;
        }
        let data = fs::read(ws)?;
        let (sub, sc) = read_submission(&data, &puzzles, Coverage::InitialAndWrites)?;
        eprintln!("Loaded verified submission {:?}: score = {}", ws, sc);
        for (id, prog) in sub {
            let take = incumbents
                .get(&id)
                .is_none_or(|old| prog.len() < old.len());
            if take {
                incumbents.insert(id.clone(), prog.clone());
            }
            let pool = donor_pools.entry(id).or_default();
            if !pool.contains(&prog) {
                pool.push(prog);
            }
        }
    }
    if !incumbents.is_empty() {
        let fused_ws: usize = incumbents.values().map(|v| v.len()).sum();
        eprintln!("Fused warm-start baseline across {} puzzles: {}", incumbents.len(), fused_ws);
    }

    if let Some(n) = cli.limit_puzzles {
        puzzles.truncate(n.min(total_all));
    }

    let t0 = Instant::now();
    let done_cnt = AtomicUsize::new(0);
    let total_run = puzzles.len();

    let results: Vec<(String, usize, usize, Option<Program>, &'static str, f64)> = puzzles
        .par_iter()
        .enumerate()
        .map(|(i, p)| {
            let ps = Instant::now();
            let inc = incumbents.get(&p.id);
            let old_len = inc.map(|v| v.len()).unwrap_or(usize::MAX);
            let donor_refs: Vec<&Program> = donor_pools
                .get(&p.id)
                .map(|v| v.iter().collect())
                .unwrap_or_default();
            let (best_prog, winner) = grandmaster_v4::solve_puzzle_v4(
                p,
                inc,
                &donor_refs,
                cli.intensity,
                cli.lns_rounds,
                cli.seed ^ ((i as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15)),
            );
            let new_len = best_prog.as_ref().map(|v| v.len()).unwrap_or(usize::MAX);
            let c = done_cnt.fetch_add(1, Ordering::Relaxed) + 1;
            if total_run >= 100 && (c % 50 == 0 || c == total_run) {
                eprintln!(
                    "Progress: {}/{} puzzles ({:.1}s elapsed)",
                    c,
                    total_run,
                    t0.elapsed().as_secs_f64()
                );
            }
            (p.id.clone(), old_len, new_len, best_prog, winner, ps.elapsed().as_secs_f64())
        })
        .collect();

    let mut old_tot = 0usize;
    let mut new_tot = 0usize;
    let mut total_targets = 0usize;
    let mut lower_bound = 0usize;
    let mut improved = 0usize;
    let mut out_sub: Submission = BTreeMap::new();
    let mut bit_buckets: BTreeMap<String, BitBucket> = BTreeMap::new();
    let mut fam_buckets: BTreeMap<String, BitBucket> = BTreeMap::new();
    let mut wins: BTreeMap<String, usize> = BTreeMap::new();

    for (idx, (id, old_len, new_len, prog_opt, winner, secs)) in results.into_iter().enumerate() {
        let p = &puzzles[idx];
        let nt = p.targets.len();
        total_targets += nt;
        lower_bound += p.lower_bound(Coverage::InitialAndWrites);
        let max_bits = p.targets.iter().copied().max().unwrap_or(1).ilog2() + 1;
        let cls_name = format!("{:?}", grandmaster_v4::classify_puzzle_v4(p));

        if old_len < usize::MAX {
            old_tot += old_len;
        }
        if new_len < usize::MAX {
            new_tot += new_len;
        }
        if new_len < old_len {
            improved += 1;
        }
        *wins.entry(winner.to_string()).or_default() += 1;

        let bl = bit_label(max_bits).to_string();
        let bb = bit_buckets.entry(bl).or_insert(BitBucket {
            puzzles: 0,
            targets: 0,
            old_ops: 0,
            new_ops: 0,
            ops_per_target: 0.0,
        });
        bb.puzzles += 1;
        bb.targets += nt;
        if old_len < usize::MAX {
            bb.old_ops += old_len;
        }
        if new_len < usize::MAX {
            bb.new_ops += new_len;
        }

        let fb = fam_buckets.entry(cls_name.clone()).or_insert(BitBucket {
            puzzles: 0,
            targets: 0,
            old_ops: 0,
            new_ops: 0,
            ops_per_target: 0.0,
        });
        fb.puzzles += 1;
        fb.targets += nt;
        if old_len < usize::MAX {
            fb.old_ops += old_len;
        }
        if new_len < usize::MAX {
            fb.new_ops += new_len;
        }

        if puzzles.len() <= 50 {
            eprintln!(
                "  {} [{:11}] (nt={:2}, b={:2}): old={:4} -> new={:4} ({:.2}/tgt) delta={:+4} via {:18} [{:.2}s]",
                id,
                cls_name,
                nt,
                max_bits,
                if old_len == usize::MAX { 0 } else { old_len },
                new_len,
                new_len as f64 / nt.max(1) as f64,
                if old_len == usize::MAX {
                    0
                } else {
                    new_len as isize - old_len as isize
                },
                winner,
                secs
            );
        }
        if let Some(prog) = prog_opt {
            out_sub.insert(id, prog);
        }
    }

    for bb in bit_buckets.values_mut() {
        bb.ops_per_target = bb.new_ops as f64 / bb.targets.max(1) as f64;
    }
    for fb in fam_buckets.values_mut() {
        fb.ops_per_target = fb.new_ops as f64 / fb.targets.max(1) as f64;
    }

    let elapsed = t0.elapsed().as_secs_f64();
    eprintln!(
        "\nDONE {} puzzles in {:.2}s: warm={} -> new={} (saved {}, improved {}/{}, {:.3} ops/tgt)",
        puzzles.len(),
        elapsed,
        old_tot,
        new_tot,
        old_tot as isize - new_tot as isize,
        improved,
        puzzles.len(),
        new_tot as f64 / total_targets.max(1) as f64
    );
    eprintln!("Family breakdown:");
    for (k, v) in &fam_buckets {
        eprintln!(
            "  {:12}: n={:4}, tgts={:5}, old={:6} -> new={:6} ({:.2}/tgt, saved {:+6})",
            k,
            v.puzzles,
            v.targets,
            v.old_ops,
            v.new_ops,
            v.ops_per_target,
            v.old_ops as isize - v.new_ops as isize
        );
    }
    eprintln!("Bit-width breakdown:");
    for (k, v) in &bit_buckets {
        eprintln!(
            "  {:12}: n={:4}, tgts={:5}, old={:6} -> new={:6} ({:.2}/tgt, saved {:+6})",
            k,
            v.puzzles,
            v.targets,
            v.old_ops,
            v.new_ops,
            v.ops_per_target,
            v.old_ops as isize - v.new_ops as isize
        );
    }
    eprintln!("Strategy wins: {:?}", wins);

    let mut sub_sha = None;
    let mut final_verified = new_tot;
    if let Some(out_path) = cli.output {
        if out_sub.len() == total_all {
            let all_puzzles = read_puzzles(&raw_in)?;
            let mut buf = Vec::new();
            final_verified =
                write_submission(&mut buf, &all_puzzles, &out_sub, Coverage::InitialAndWrites)?;
            fs::write(&out_path, &buf)?;
            let sha = file_sha256(&out_path)?;
            eprintln!(
                "WROTE verified submission {:?}: score={} sha256={}",
                out_path, final_verified, sha
            );
            sub_sha = Some(sha);
        }
    }

    if let Some(rep_path) = cli.report_json {
        let rep = ReportJson {
            total_puzzles: puzzles.len(),
            total_targets,
            lower_bound,
            warm_start_score: old_tot,
            verified_score: final_verified,
            saved_vs_warm_start: old_tot as isize - final_verified as isize,
            improved_puzzles: improved,
            ops_per_target: final_verified as f64 / total_targets.max(1) as f64,
            runtime_secs: elapsed,
            threads: cli.threads,
            intensity: cli.intensity,
            lns_rounds: cli.lns_rounds,
            submission_sha256: sub_sha,
            bit_width_breakdown: bit_buckets,
            family_breakdown: fam_buckets,
            per_strategy_wins: wins,
        };
        fs::write(&rep_path, serde_json::to_string_pretty(&rep)?)?;
        eprintln!("Wrote report JSON {:?}", rep_path);
    }

    Ok(())
}
