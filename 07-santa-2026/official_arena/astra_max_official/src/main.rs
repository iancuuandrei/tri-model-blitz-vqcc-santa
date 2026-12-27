use anyhow::{Context, Result, ensure};
use neon_gen2_evolve::{
    dag::Dag,
    ir::{Op, Op::*, Program, Puzzle, Rng, verify_program_fast},
};
use rayon::prelude::*;
use std::{
    env, fs,
    sync::atomic::{AtomicUsize, Ordering},
    time::{Duration, Instant},
};
mod beam;
mod exchange;
mod lns;
mod structure;
#[cfg(test)]
mod tests;
mod tiny;

fn convert(p: &referee::Puzzle) -> Puzzle {
    Puzzle {
        id: p.id.clone(),
        starting_values: p.starting_values.clone(),
        targets: p.targets.clone(),
        value_limit: p.value_limit,
        registers: 48,
        family: p.family.clone().unwrap_or_default(),
    }
}
fn to_ref(v: &Program) -> referee::Program {
    v.iter()
        .map(|i| {
            referee::Inst(
                match i.op {
                    Add => referee::Op::Add,
                    Sub => referee::Op::Sub,
                    Mul => referee::Op::Mul,
                    Div => referee::Op::Div,
                },
                i.src1,
                i.src2,
                i.dst,
            )
        })
        .collect()
}
fn from_ref(v: &referee::Program) -> Program {
    v.iter()
        .map(|&referee::Inst(op, a, b, c)| {
            neon_gen2_evolve::ir::Instr::new(
                match op {
                    referee::Op::Add => Add,
                    referee::Op::Sub => Sub,
                    referee::Op::Mul => Mul,
                    referee::Op::Div => Div,
                },
                a,
                b,
                c,
            )
        })
        .collect()
}
fn main() -> Result<()> {
    let args: Vec<_> = env::args().skip(1).collect();
    let opt = |k: &str, default: &str| {
        args.windows(2)
            .find(|a| a[0] == k)
            .map(|a| a[1].clone())
            .unwrap_or_else(|| default.into())
    };
    let num = |k: &str, n: usize| opt(k, &n.to_string()).parse::<usize>().unwrap();
    let input = opt("--input", "../../data/official/puzzles.csv");
    let out = opt("--output", "submission_official_astra.csv");
    let threads = num("--threads", 16);
    let rounds = num("--rounds", 1);
    let width = num("--width", 6);
    let start = num("--start", 0);
    let take = num("--take", usize::MAX);
    ensure!(
        threads > 0 && width > 0 && take > 0 && num("--cap", 86) >= 8,
        "Invalid work pool, beam width, subset, or basis cap"
    );
    let began = Instant::now();
    let raw = fs::read(&input)?;
    let puzzles = referee::read_puzzles(&raw)?;
    let cov = referee::Coverage::default();
    let mut warm = vec![];
    for a in args
        .windows(2)
        .filter(|a| a[0] == "--warm" || a[0] == "--verify")
    {
        let (w, s) = referee::read_submission(&fs::read(&a[1])?, &puzzles, cov)?;
        println!("replayed {} rows {} instructions {}", w.len(), s, a[1]);
        warm.push(w);
    }
    let verify = args.iter().any(|a| a == "--verify");
    if verify {
        ensure!(warm.len() == 1);
        for p in &puzzles {
            ensure!(verify_program_fast(&convert(p), &from_ref(&warm[0][&p.id])))
        }
        if puzzles.len() == 1000 {
            let sample = opt("--sample", "../../data/official/sample_submission.csv");
            let mut reader = csv::Reader::from_path(sample)?;
            ensure!(reader.headers()?.iter().eq(["id", "program"]));
            let mut ids = std::collections::BTreeSet::new();
            for record in reader.records() {
                let rec = record?;
                ensure!(ids.insert(rec[0].to_owned()), "Duplicate sample ID");
            }
            ensure!(
                ids.len() == 1000 && ids.iter().eq(warm[0].keys()),
                "Sample ID mismatch"
            );
            println!("Confirmed the exact 1000 unique sample IDs");
        }
        println!("Internal replay passed all {} rows", puzzles.len());
        return Ok(());
    }
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .stack_size(8 << 20)
        .build_global()?;
    let count = AtomicUsize::new(0);
    let sum = AtomicUsize::new(0);
    let winner: Vec<_> = puzzles[..take.min(puzzles.len())]
        .par_iter()
        .map(|r| {
            let p = convert(r);
            let mut rng = Rng::from_str_seed(&format!("astra:{}:{}", p.id, start));
            let mut cand: Vec<(String, Program)> = warm
                .iter()
                .enumerate()
                .map(|(i, w)| (format!("import{i}"), from_ref(&w[&p.id])))
                .collect();
            if let Some(v) = tiny::exact(&p) {
                cand.insert(0, ("bfs".into(), v));
            } else {
                for j in start..start + rounds {
                    if let Some(v) = beam::build(&p, j, width, &mut rng) {
                        if verify_program_fast(&p, &v) {
                            cand.push((format!("beam{j}"), v));
                        }
                    }
                }
            }
            if cand.is_empty() {
                let mut g = Dag::new(&p.starting_values, p.value_limit);
                g.ensure_one();
                for &t in &p.targets {
                    beam::binary(&mut g, t).unwrap();
                }
                cand.push(("binary".into(), g.compile(&p).expect("binary prefixes")));
            }
            for r in 0..num("--families", 0) {
                let inc = cand.iter().min_by_key(|(_, q)| q.len()).unwrap().1.clone();
                for q in structure::portfolio(&p, &inc, width, start + r, &mut rng) {
                    if verify_program_fast(&p, &q) && q.len() <= inc.len() + 15 {
                        cand.push((format!("specialist_{:?}", structure::family(&p)), q));
                    }
                }
            }
            let lns = num("--lns", 0);
            let close = num("--closure", 0);
            if close > 0 && p.targets.len() > 4 {
                let parents: Vec<_> = cand.iter().map(|(_, v)| v.clone()).collect();
                if let Some(v) = neon_gen2_evolve::closure::portfolio_closure_optimize(
                    &p,
                    &parents,
                    close,
                    rng.next_u64(),
                    Instant::now() + Duration::from_secs(30),
                ) {
                    if verify_program_fast(&p, &v) {
                        cand.push(("closure".into(), v));
                    }
                }
            }
            let (mut method, mut v) = cand
                .into_iter()
                .min_by_key(|e| e.1.len())
                .unwrap_or_else(|| panic!("no solution {}", p.id));
            if lns > 0 && p.targets.len() > 4 {
                let q = lns::improve(&p, &v, lns, width, num("--cap", 86), &mut rng);
                if q.len() < v.len() {
                    method.push_str("+lns");
                    v = q;
                }
            }
            if num("--exchange", 0) > 0 && p.targets.len() > 4 {
                let q = exchange::improve(&p, &v, num("--exchange", 0));
                if q.len() < v.len() {
                    method.push_str("+exchange");
                    v = q;
                }
            }
            assert!(verify_program_fast(&p, &v));
            let score = sum.fetch_add(v.len(), Ordering::Relaxed) + v.len();
            let n = count.fetch_add(1, Ordering::Relaxed) + 1;
            if n % 25 == 0 || n <= 5 {
                eprintln!(
                    "{n:4} {:.2}s cumulative {score} {} {} {method}",
                    began.elapsed().as_secs_f64(),
                    p.id,
                    v.len()
                );
            }
            (p.id, method, to_ref(&v))
        })
        .collect();
    let selected = &puzzles[..winner.len()];
    let programs = winner
        .iter()
        .map(|(id, _, v)| (id.clone(), v.clone()))
        .collect();
    let mut data = vec![];
    let score = referee::write_submission(&mut data, selected, &programs, cov)?;
    let (_, s) = referee::read_submission(&data, selected, cov)?;
    ensure!(s == score);
    fs::write(&out, data).context("writing submission")?;
    let mut w = csv::Writer::from_path(format!("{out}.trace.csv"))?;
    w.write_record(["id", "method", "ops"])?;
    for (id, m, v) in &winner {
        w.write_record([id, m, &v.len().to_string()])?;
    }
    w.flush()?;
    println!(
        "{} rows, score {}, {:.2}s, {} workers, input SHA256 {}, output SHA256 {}",
        winner.len(),
        score,
        began.elapsed().as_secs_f64(),
        threads,
        referee::sha256(&raw),
        referee::file_sha256(std::path::Path::new(&out))?
    );
    Ok(())
}
