#![allow(dead_code)]
mod beam;
mod dag;
mod data;
mod dict;
mod hyper;
mod learn;
mod lns;
mod repair;
mod report;
#[cfg(test)]
mod tests;
use data::*;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::Instant;
const PUZZLES: &str = "../../data/official/puzzles.csv";
const PRACTICE: &str = "../../data/official/practice_puzzles.csv";
const BASE: &str = "../../competitors/neon_gen2_mitm_lll/submission_official_1000_p1_184315.csv";
fn arg(name: &str, d: &str) -> String {
    let mut it = std::env::args();
    if it.any(|x| x == name) {
        it.next().expect("missing argument")
    } else {
        d.to_string()
    }
}
fn count(name: &str, d: usize) -> usize {
    arg(name, &d.to_string()).parse().unwrap()
}
fn parallel<R: Send, F: Fn(usize) -> R + Sync>(n: usize, f: F) -> Vec<R> {
    let tasks = count("--threads", 6).clamp(1, 6);
    let tick = Instant::now();
    let next = AtomicUsize::new(0);
    let done = AtomicUsize::new(0);
    let mut res = Vec::with_capacity(n);
    std::thread::scope(|s| {
        let mut handles = vec![];
        for _ in 0..tasks {
            handles.push(
                std::thread::Builder::new()
                    .stack_size(8 << 20)
                    .spawn_scoped(s, || {
                        let mut out = vec![];
                        loop {
                            let i = next.fetch_add(1, Relaxed);
                            if i >= n {
                                break;
                            }
                            out.push((i, f(i)));
                            let k = done.fetch_add(1, Relaxed) + 1;
                            if k % 100 == 0 || k == n {
                                eprintln!("{k}/{n} {:.3}s", tick.elapsed().as_secs_f64());
                            }
                        }
                        out
                    })
                    .unwrap(),
            );
        }
        for h in handles {
            res.extend(h.join().unwrap())
        }
    });
    res.sort_unstable_by_key(|x| x.0);
    res.into_iter().map(|x| x.1).collect()
}
fn main() {
    let mode = std::env::args().nth(1).unwrap_or_default();
    let ps = puzzles(&arg("--input", PUZZLES));
    let progs = read_prog(&arg("--base", BASE), &ps);
    if mode == "report" {
        report::report(&ps, &progs);
        return;
    }
    if mode == "stats" {
        stats(&ps, &progs);
        return;
    }
    if mode == "merge" {
        let mut ans = progs;
        for file in arg("--files", "").split(',').filter(|x| !x.is_empty()) {
            let extra = read_prog(file, &ps);
            let mut wins = 0;
            let mut reduce = 0;
            for (p, q) in ans.iter_mut().zip(extra) {
                if q.len() < p.len() {
                    reduce += p.len() - q.len();
                    *p = q;
                    wins += 1
                }
            }
            println!("{file} wins={wins} marginal={reduce}");
        }
        let out = arg("--out", "merged.csv");
        output(&out, &ps, &ans);
        stats(&ps, &ans);
        return;
    }
    if mode == "bench" {
        use std::hint::black_box;
        let p = &ps[0];
        let g = dag::Graph::compact(p, &decode(p, &progs[0]).unwrap());
        let b = dict::select(&g, &Map::default(), count("--bank", 64), 1);
        let d = dict::Dict::build(b, p.l, &Map::default());
        let mut seed = 123u64;
        let r = (0..20000)
            .map(|_| 1 + rnd(&mut seed) % p.l)
            .collect::<Vec<_>>();
        let mut samples = vec![];
        for _ in 0..11 {
            let t = Instant::now();
            for &x in &r {
                black_box(learn::features(black_box(x), black_box(&d), black_box(0)));
            }
            samples.push(t.elapsed().as_nanos() as f64 / r.len() as f64);
        }
        samples.sort_by(|x, y| x.total_cmp(y));
        let cache = learn::FeatureCache::new();
        let mut hot = vec![];
        let mut seen = Set::default();
        let repeat = r
            .iter()
            .copied()
            .filter(|&x| seen.insert(mix(x) & 2047))
            .take(256)
            .collect::<Vec<_>>();
        for &x in &repeat {
            cache.get(x, &d, 0);
        }
        for _ in 0..11 {
            let t = Instant::now();
            for i in 0..r.len() {
                black_box(cache.get(
                    black_box(repeat[i % 256]),
                    black_box(&d),
                    black_box((i % 5) as u32),
                ));
            }
            hot.push(t.elapsed().as_nanos() as f64 / r.len() as f64);
        }
        hot.sort_by(|x, y| x.total_cmp(y));
        println!(
            "{{\"puzzle\":\"{}\",\"bank\":{},\"f1\":{},\"f2\":{},\"samples\":{},\"uncached_median_ns\":{:.2},\"uncached_best_ns\":{:.2},\"prewarmed_256_median_ns\":{:.2},\"prewarmed_256_best_ns\":{:.2}}}",
            p.id,
            d.b.len(),
            d.one.e.len(),
            d.two.e.len(),
            r.len() * samples.len(),
            samples[5],
            samples[0],
            hot[5],
            hot[0]
        );
        return;
    }
    if mode == "catalog" {
        let mut s = String::from("id,group,tiny,targets,lower_bound,reference,ops\n");
        let refp = read_prog(BASE, &ps);
        for ((p, a), b) in ps.iter().zip(&refp).zip(&progs) {
            s.push_str(&format!(
                "{},{},{},{},{},{},{}\n",
                p.id,
                GROUPS[p.group()],
                u8::from(p.l <= 512),
                p.t.len(),
                p.required(),
                a.len(),
                b.len()
            ));
        }
        std::fs::write(arg("--out", "catalog.csv"), s).unwrap();
        return;
    }
    if mode == "train" {
        let train = puzzles(PRACTICE);
        let prev = arg("--prior", "");
        let prior = if !prev.is_empty() {
            Some(learn::Model::load(&prev))
        } else {
            None
        };
        let cap = count("--bank", 35);
        let pfile = arg("--practice", "");
        let practice = if pfile.is_empty() {
            train.iter().map(learn::practice).collect::<Vec<_>>()
        } else {
            read_prog(&pfile, &train)
        };
        if pfile.is_empty() {
            output("practice_seed.csv", &train, &practice)
        }
        let hold = count("--holdout", 0);
        let keep = (0..ps.len())
            .filter(|&i| hold == 0 || i % hold != 0)
            .collect::<Vec<_>>();
        let rows = parallel(train.len() + keep.len(), |i| {
            if i < train.len() {
                learn::Fit::train(&train[i], &practice[i], prior.as_ref(), cap)
            } else {
                let j = keep[i - train.len()];
                learn::Fit::train(&ps[j], &progs[j], prior.as_ref(), cap)
            }
        });
        learn::Fit::fit(rows, &arg("--out", "model.txt"));
        return;
    }
    let start = Instant::now();
    let rounds = count("--rounds", 2);
    let level = count("--level", 1);
    let n = ps.len().min(count("--limit", ps.len()));
    if mode == "solve" {
        let m = arg("--model", "model1.txt");
        let cfg = lns::Settings {
            lookahead: count("--lookahead", 0) != 0,
            bank: count("--bank", 64),
            width: count("--width", 5),
            rounds,
            scan: count("--scan", 3),
            seed: count("--seed", 173) as V,
            alpha: arg("--alpha", "0.154").parse().unwrap(),
            multi: count("--multi", 1) != 0,
            memory: count("--memory", 1) != 0,
            wide: count("--wide", 1) != 0,
            model: if m == "log" {
                None
            } else {
                Some(learn::Model::load(&m))
            },
            limit: count("--goals", 64),
        };
        let stride = count("--stride", 1);
        let ids = (0..ps.len()).step_by(stride).take(n).collect::<Vec<_>>();
        let data = parallel(ids.len(), |i| {
            lns::optimize(&ps[ids[i]], &progs[ids[i]], &cfg)
        });
        let mut ans = progs.clone();
        let out = arg("--out", "out.csv");
        let mut r = String::from(
            "id,group,before,after,calls,changes,jumps,injected,accepted_hubs,hubs,f1_sum,f2_sum,banks,f2_peak,feature_hits,feature_calls\n",
        );
        let (mut before, mut after, mut wins) = (0, 0, 0);
        for (&i, (v, s)) in ids.iter().zip(data) {
            r.push_str(&format!(
                "{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}\n",
                ps[i].id,
                GROUPS[ps[i].group()],
                progs[i].len(),
                v.len(),
                s.calls,
                s.changes,
                s.jumps,
                s.injected,
                s.accepted_hubs,
                s.hubs,
                s.f1,
                s.f2,
                s.banks,
                s.peak,
                s.feature_hits,
                s.feature_calls
            ));
            before += progs[i].len();
            after += v.len();
            if v.len() < progs[i].len() {
                wins += 1
            }
            ans[i] = v;
        }
        std::fs::write(format!("{out}.metrics.csv"), r).unwrap();
        output(&out, &ps, &ans);
        stats(&ps, &ans);
        println!(
            "{} fixtures {} before {} after {} wins {} elapsed {:.3}s",
            out,
            ids.len(),
            before,
            after,
            wins,
            start.elapsed().as_secs_f64()
        );
        return;
    }
    let mut ans = parallel(n, |i| repair::shorten(&ps[i], &progs[i], rounds, level));
    ans.extend_from_slice(&progs[n..]);
    let changed = ans
        .iter()
        .zip(&progs)
        .filter(|(x, y)| x.len() < y.len())
        .count();
    let out = arg("--out", "out.csv");
    output(&out, &ps, &ans);
    stats(&ps, &ans);
    println!(
        "{} changed {} elapsed {:.3}s",
        out,
        changed,
        start.elapsed().as_secs_f64()
    );
}
