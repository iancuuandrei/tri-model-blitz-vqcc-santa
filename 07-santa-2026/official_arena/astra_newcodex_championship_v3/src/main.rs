mod beam;
#[cfg(test)]
mod checks;
mod dag;
mod data;
mod dict;
mod egraph;
mod hyper;
mod learn;
mod lns;
mod radix;
mod repair;
#[cfg(test)]
mod tests;
use crate::data::*;
use crate::learn::*;
use std::io::Write;
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};
use std::time::Instant;
const INPUT: &str = "../../data/official/puzzles.csv";
const WARM: &str = "../../results/official/sub_official_superfusion_v2.csv";
const DONORS: [&str; 5] = ["astra_a", "astra_b", "alien", "mitm_live", "radix"];
fn score(ps: &[Prog]) -> usize {
    ps.iter().map(Vec::len).sum()
}
fn jobs<T: Send>(
    n: usize,
    threads: usize,
    f: impl Fn(usize) -> T + Sync,
    mut done: impl FnMut(usize, T) + Send,
) {
    let queue = AtomicUsize::new(0);
    let done = Mutex::new(&mut done);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                loop {
                    let i = queue.fetch_add(1, Ordering::Relaxed);
                    if i >= n {
                        break;
                    }
                    let out = f(i);
                    done.lock().unwrap()(i, out);
                }
            });
        }
    })
}
fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let opt = |k: &str, default: &str| {
        args.windows(2)
            .find(|a| a[0] == k)
            .map_or(default.to_string(), |a| a[1].clone())
    };
    let num = |k: &str, d: usize| opt(k, &d.to_string()).parse::<usize>().unwrap();
    let threads = num("--threads", 6);
    assert_eq!(threads, 6);
    let time = Instant::now();
    let mut ps = puzzles(INPUT);
    let queue = std::fs::read_to_string("queue.txt")
        .unwrap()
        .lines()
        .map(|line| {
            let mut it = line.split_whitespace();
            let id = it.next().unwrap();
            let i = id[7..].parse::<usize>().unwrap() - 1;
            assert_eq!(id, ps[i].id);
            let gap = it.next().unwrap().parse::<usize>().unwrap();
            ps[i].family = it.next().unwrap().to_string();
            (i, gap)
        })
        .collect::<Vec<_>>();
    assert_eq!(ps.len(), 1000);
    let file = opt("--start", WARM);
    let warm = read_prog(WARM, &ps);
    let mut incumbent = read_prog(&file, &ps);
    assert!(incumbent.iter().zip(&warm).all(|(a, b)| a.len() <= b.len()));
    let default_name = format!(
        "candidate_{}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_millis()
    );
    let name = opt("--name", &default_name);
    assert!(!name.is_empty() && name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_'));
    let mode = opt("--mode", "search");
    let cap = num("--bank", 70);
    assert!(
        matches!(
            mode.as_str(),
            "fit"
                | "merge"
                | "search"
                | "repair"
                | "egraph"
                | "compress"
                | "radix"
                | "bridge"
                | "walk"
                | "triples"
        ),
        "unknown mode"
    );
    assert!(
        (15..=254).contains(&cap),
        "expected a bank size from 15 through 254"
    );
    assert!(num("--width", 5) > 0, "width must be positive");
    let ext = if mode == "fit" { "txt" } else { "csv" };
    let destination = format!("{name}.{ext}");
    assert!(
        !std::path::Path::new(&destination).exists(),
        "output {destination} already exists. Use --start to resume into a fresh --name"
    );
    if mode == "fit" {
        let mut fitted: Vec<Option<Fit>> = (0..ps.len()).map(|_| None).collect();
        let mut n = 0;
        jobs(
            ps.len(),
            threads,
            |i| Fit::train(&ps[i], &incumbent[i], cap),
            |i, model| {
                fitted[i] = Some(model);
                n += 1;
                if n % 100 == 0 {
                    println!("fit {n}/1000 {:.2}s", time.elapsed().as_secs_f64());
                }
            },
        );
        Fit::fit(
            fitted.into_iter().map(Option::unwrap).collect(),
            &format!("{name}.txt"),
        );
        return;
    }
    let mut donors = DONORS
        .iter()
        .map(|d| read_prog(&format!("donors/{d}.csv"), &ps))
        .collect::<Vec<_>>();
    for pair in args.windows(2) {
        if pair[0] == "--donor" {
            donors.push(read_prog(&pair[1], &ps))
        }
    }
    for d in &donors {
        for (x, y) in incumbent.iter_mut().zip(d) {
            if y.len() < x.len() {
                *x = y.clone()
            }
        }
    }
    let mut result = incumbent.clone();
    let dest = format!("{name}.csv");
    output(&dest, &ps, &result);
    println!(
        "Start {file} after donor minimum {} mode {mode} threads {threads}",
        score(&incumbent)
    );
    if mode == "merge" {
        return;
    }
    let mut order = queue
        .into_iter()
        .filter(|(i, g)| *g > 0 && ps[*i].family != "tiny")
        .map(|(i, _)| i)
        .collect::<Vec<_>>();
    order.truncate(num("--count", order.len()));
    let model = opt("--model", "");
    let cfg = lns::Settings {
        lookahead: true,
        bank: cap,
        width: num("--width", 5),
        rounds: num("--rounds", 1),
        scan: num("--scan", 8),
        seed: num("--seed", 20261225) as V,
        alpha: 0.154,
        multi: true,
        memory: true,
        model: (!model.is_empty()).then(|| Model::load(&model)),
        limit: num("--goals", 18),
        wide: true,
    };
    let mut f = std::fs::File::create(format!("{name}.tsv")).unwrap();
    writeln!(
        f,
        "id\tstart\tfinish\tmillis\tcalls\tjumps\thubs\tf2_peak\tfeatures"
    )
    .unwrap();
    let mut wins = 0;
    let mut n = 0;
    let mut last = Instant::now();
    jobs(
        order.len(),
        threads,
        |j| {
            let i = order[j];
            let p = &ps[i];
            let start = &incumbent[i];
            let t = Instant::now();
            let (prog, counts) = match mode.as_str() {
                "search" => lns::optimize(
                    p,
                    start,
                    &cfg,
                    &donors
                        .iter()
                        .map(|d| decode(p, &d[i]).unwrap())
                        .collect::<Vec<_>>(),
                ),
                "repair" => (
                    repair::shorten(p, start, cfg.rounds, num("--depth", 0)),
                    lns::Counts::default(),
                ),
                "egraph" => egraph::run(
                    p,
                    start,
                    &donors
                        .iter()
                        .map(|d| decode(p, &d[i]).unwrap())
                        .collect::<Vec<_>>(),
                    cfg.rounds,
                    cfg.seed,
                ),
                "compress" => (egraph::compress(p, start, 4), lns::Counts::default()),
                "radix" => radix::run(p, start, cfg.width, cfg.rounds),
                "bridge" => egraph::bridge::improve(p, start, cfg.rounds, cfg.width, cfg.seed),
                "walk" => repair::walk::run(p, start, cfg.rounds, cfg.width, cfg.seed),
                "triples" => repair::walk::explore(p, start, cfg.rounds, cfg.width, cfg.seed, true),
                _ => panic!("unknown mode"),
            };
            assert!(prog.len() <= start.len() && decode(p, &prog).is_some());
            (prog, counts, t.elapsed().as_millis())
        },
        |j, (prog, c, ms)| {
            n += 1;
            let i = order[j];
            writeln!(
                f,
                "{}\t{}\t{}\t{ms}\t{}\t{}\t{}\t{}\t{}",
                ps[i].id,
                result[i].len(),
                prog.len(),
                c.calls,
                c.jumps,
                c.accepted_hubs,
                c.peak,
                c.feature_calls
            )
            .unwrap();
            if prog.len() < result[i].len() {
                result[i] = prog;
                wins += 1;
            }
            if n % 50 == 0 || n == order.len() || last.elapsed().as_secs() >= 25 {
                output(&dest, &ps, &result);
                println!(
                    "{name} {n}/{} score {} wins {wins} elapsed {:.2}s",
                    order.len(),
                    score(&result),
                    time.elapsed().as_secs_f64()
                );
                last = Instant::now();
            }
        },
    );
    let x = read_prog(&dest, &ps);
    assert_eq!(x, result);
}
