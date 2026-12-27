mod bank;
mod cover;
mod exact;
mod factors;
mod machine;
mod opt;
mod radix;
mod search;
mod solve;
use bank::Bank;
use machine::*;
use solve::solve;
use std::{
    collections::BTreeMap,
    env, fs,
    io::{BufWriter, Write},
    sync::{
        atomic::{AtomicUsize, Ordering},
        mpsc,
    },
    thread,
    time::Instant,
};
fn main() {
    let args = env::args().skip(1).collect::<Vec<_>>();
    let arg = |k: &str, def: &str| {
        args.windows(2)
            .find(|a| a[0] == k)
            .map(|a| a[1].clone())
            .unwrap_or_else(|| def.to_string())
    };
    let num = |k: &str, def: usize| arg(k, &def.to_string()).parse::<usize>().unwrap();
    let input = arg("--input", "../../data/official/puzzles.csv");
    let output = arg("--out", "submission_official_astra_b.csv");
    let mut puzzles = load(&input);
    let filter = arg("--filter", "");
    puzzles.retain(|p| filter.is_empty() || p.id.contains(&filter) || p.family == filter);
    let start = num("--start", 1);
    puzzles = puzzles
        .into_iter()
        .skip(start - 1)
        .take(num("--count", usize::MAX))
        .collect();
    assert!(!puzzles.is_empty());
    let warm = arg("--warm", "");
    let seed = if warm.is_empty() {
        Default::default()
    } else {
        read_programs(&warm, &puzzles)
    };
    let threads = num("--threads", 16).min(puzzles.len());
    let rounds = num("--rounds", 1);
    let first = num("--first", 0);
    let passes = num("--opt", 0);
    let alt = arg("--other", "");
    let donor = if alt.is_empty() {
        Default::default()
    } else {
        read_programs(&alt, &puzzles)
    };
    let width = num("--width", 2);
    let base = num("--seed", 1234) as u64;
    let cap = num("--cap", 44);
    let now = Instant::now();
    let cursor = AtomicUsize::new(0);
    let (send, recv) = mpsc::channel();
    let mut answers = (0..puzzles.len()).map(|_| None).collect::<Vec<_>>();
    thread::scope(|scope| {
        for _ in 0..threads {
            let tx = send.clone();
            let ps = &puzzles;
            let warm = &seed;
            let donor = &donor;
            let index = &cursor;
            thread::Builder::new()
                .stack_size(8 << 20)
                .spawn_scoped(scope, move || {
                    let mut b = Bank::new();
                    loop {
                        let i = index.fetch_add(1, Ordering::Relaxed);
                        if i >= ps.len() {
                            break;
                        }
                        let p = &ps[i];
                        let start = Instant::now();
                        let mut a =
                            solve(p, &mut b, warm.get(&p.id), rounds, width, base, cap, first);
                        let mut rand = Rng((1 + i as u64).wrapping_mul(12345671) ^ base);
                        let reference = donor
                            .get(&p.id)
                            .or_else(|| warm.get(&p.id))
                            .map_or(&[][..], |g| &g[..]);
                        opt::improve(p, &mut b, &mut rand, &mut a, reference, passes, width, cap);
                        tx.send((i, a, start.elapsed())).unwrap();
                    }
                })
                .unwrap();
        }
        drop(send);
        let mut total = 0;
        let mut improv = 0;
        let mut wins = 0;
        for (j, (i, a, elapsed)) in recv.into_iter().enumerate() {
            let p = &puzzles[i];
            let len = a.code.prog.len();
            total += len;
            if let Some(old) = seed.get(&p.id) {
                improv += old.len() as i64 - len as i64;
                wins += (len < old.len()) as usize;
            }
            if puzzles.len() <= 40 || args.iter().any(|x| x == "--verbose") {
                eprintln!(
                    "{} {} {} {} peak={} trials={} {:.3}s",
                    p.id,
                    p.family,
                    len,
                    a.tag,
                    a.code.peak,
                    a.tried,
                    elapsed.as_secs_f32()
                );
            }
            if (j + 1) % 25 == 0 || j + 1 == puzzles.len() {
                eprintln!(
                    "{}/{} score={} delta={} wins={} {:.2}s",
                    j + 1,
                    puzzles.len(),
                    total,
                    improv,
                    wins,
                    now.elapsed().as_secs_f32()
                );
            }
            answers[i] = Some(a);
        }
    });
    let mut out = BufWriter::with_capacity(8 << 20, fs::File::create(&output).unwrap());
    let mut scores = BufWriter::new(fs::File::create(format!("{output}.scores.csv")).unwrap());
    writeln!(out, "id,program").unwrap();
    writeln!(scores, "id,family,score,lb,peak,method,proven,valid_trials").unwrap();
    let mut groups = BTreeMap::new();
    let mut total = 0;
    for (p, a) in puzzles.iter().zip(answers.into_iter()) {
        let a = a.unwrap();
        let len = a.code.prog.len();
        assert!(full(p, &a.code.prog));
        writeln!(out, "{},\"{}\"", p.id, a.code.text).unwrap();
        writeln!(
            scores,
            "{},{},{},{},{},{},{},{}",
            p.id,
            p.family,
            len,
            p.lb(),
            a.code.peak,
            a.tag,
            a.exact,
            a.tried
        )
        .unwrap();
        let v = groups.entry(&p.family).or_insert((0, 0, 0));
        v.0 += 1;
        v.1 += len;
        v.2 += p.lb();
        total += len;
    }
    out.flush().unwrap();
    scores.flush().unwrap();
    for (f, (n, s, l)) in groups {
        println!("family={f} puzzles={n} score={s} lower_bound={l}")
    }
    println!("total={} time={:.2}s", total, now.elapsed().as_secs_f32());
}
