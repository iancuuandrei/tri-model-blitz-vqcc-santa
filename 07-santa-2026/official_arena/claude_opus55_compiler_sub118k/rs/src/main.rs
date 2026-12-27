mod driver;
mod lns;
mod search;
mod table;

use driver::*;
use rayon::prelude::*;
use std::collections::HashMap;
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

pub struct Puzzle {
    pub id: String,
    pub start: Vec<u64>,
    pub targets: Vec<u64>,
    pub lim: u64,
}

fn read_puzzles(path: &str) -> Vec<Puzzle> {
    let mut rdr = csv::Reader::from_path(path).expect("open puzzles");
    let mut out = vec![];
    for r in rdr.records() {
        let r = r.unwrap();
        out.push(Puzzle {
            id: r[0].to_string(),
            start: serde_json::from_str(&r[1]).unwrap(),
            targets: serde_json::from_str(&r[2]).unwrap(),
            lim: r[3].parse().unwrap(),
        });
    }
    out
}

fn op_code(s: &str) -> u8 {
    match s {
        "+" => 0,
        "-" => 1,
        "*" => 2,
        "/" => 3,
        _ => panic!("bad op"),
    }
}
const OPS: [&str; 4] = ["+", "-", "*", "/"];

fn read_sub(path: &str) -> HashMap<String, Vec<[u8; 4]>> {
    let mut rdr = csv::Reader::from_path(path).expect("open sub");
    let mut out = HashMap::new();
    for r in rdr.records() {
        let r = r.unwrap();
        let v: Vec<(String, u8, u8, u8)> = serde_json::from_str(&r[1]).unwrap();
        out.insert(r[0].to_string(), v.into_iter().map(|(o, a, b, c)| [op_code(&o), a, b, c]).collect());
    }
    out
}

fn prog_json(p: &[[u8; 4]]) -> String {
    let mut s = String::from("[");
    for (i, &[o, a, b, c]) in p.iter().enumerate() {
        if i > 0 {
            s.push(',');
        }
        s.push_str(&format!("[\"{}\",{},{},{}]", OPS[o as usize], a, b, c));
    }
    s.push(']');
    s
}

fn write_sub(path: &str, puzzles: &[Puzzle], progs: &HashMap<String, Vec<[u8; 4]>>) {
    let tmp = format!("{}.tmp", path);
    {
        let mut w = csv::WriterBuilder::new().terminator(csv::Terminator::Any(b'\n')).from_path(&tmp).unwrap();
        w.write_record(["id", "program"]).unwrap();
        for p in puzzles {
            w.write_record([p.id.as_str(), &prog_json(&progs[&p.id])]).unwrap();
        }
        w.flush().unwrap();
    }
    std::fs::rename(&tmp, path).unwrap();
}

pub struct Hint {
    pub u: Vec<u64>,
    pub h1: Vec<u64>,
    pub h2: Vec<u64>,
    pub cov: Vec<u64>,
    pub consts: Vec<u64>,
    pub acd: Vec<u64>,
}

impl Hint {
    pub fn vec(&self, mode: u8) -> Vec<u64> {
        let c = |a: &[&Vec<u64>]| -> Vec<u64> {
            let mut v: Vec<u64> = vec![];
            for x in a {
                for &y in x.iter() {
                    if !v.contains(&y) {
                        v.push(y);
                    }
                }
            }
            v
        };
        match mode {
            1 => c(&[&self.u, &self.h1]),
            2 => c(&[&self.u]),
            3 => c(&[&self.u, &self.h2]),
            4 => c(&[&self.consts, &self.u, &self.h2]),
            5 => c(&[&self.consts, &self.u]),
            6 => c(&[&self.acd]),
            7 => c(&[&self.u, &self.h2, &self.acd]),
            _ => vec![],
        }
    }
}

fn load_hints(path: &str) -> HashMap<String, Hint> {
    let mut out = HashMap::new();
    if path.is_empty() {
        return out;
    }
    let txt = std::fs::read_to_string(path).expect("hints");
    let v: serde_json::Value = serde_json::from_str(&txt).unwrap();
    let arr = |x: &serde_json::Value| -> Vec<u64> { x.as_array().map(|a| a.iter().filter_map(|y| y.as_u64()).collect()).unwrap_or_default() };
    for (k, e) in v.as_object().unwrap() {
        let mut u = arr(&e["U"]);
        u.sort();
        let mut hubs: Vec<(u64, u64)> = e["hubs"]
            .as_array()
            .map(|a| a.iter().map(|h| (h[0].as_u64().unwrap(), h[1].as_u64().unwrap())).collect())
            .unwrap_or_default();
        hubs.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
        let h1: Vec<u64> = hubs.iter().filter(|h| h.1 >= 1).map(|h| h.0).collect();
        let h2: Vec<u64> = hubs.iter().filter(|h| h.1 >= 2).map(|h| h.0).collect();
        let cov: Vec<u64> = e["assign"].as_object().map(|m| m.keys().map(|k| k.parse::<u64>().unwrap()).collect()).unwrap_or_default();
        let consts = arr(&e["consts"]);
        let acd: Vec<u64> = e["acd"]
            .as_array()
            .map(|a| a.iter().filter(|h| h[1].as_u64().unwrap_or(0) >= 2).map(|h| h[0].as_u64().unwrap()).collect())
            .unwrap_or_default();
        out.insert(k.clone(), Hint { u, h1, h2, cov, consts, acd });
    }
    out
}

fn arg(args: &[String], name: &str, def: &str) -> String {
    for i in 0..args.len() {
        if args[i] == name && i + 1 < args.len() {
            return args[i + 1].clone();
        }
    }
    def.to_string()
}

fn variants(spec: &str, has_hints: bool) -> Vec<Params> {
    let mut v = vec![];
    let base = Params::default();
    match spec {
        "quick" => {
            v.push(Params { ..base.clone() });
            if has_hints {
                v.push(Params { hint_mode: 1, ..base.clone() });
                v.push(Params { hint_mode: 2, ..base.clone() });
                v.push(Params { hint_mode: 3, ..base.clone() });
            }
        }
        "q8" => {
            v.push(Params { ..base.clone() });
            if has_hints {
                for hm in [1u8, 2, 3, 4, 5, 6, 7] {
                    v.push(Params { hint_mode: hm, ..base.clone() });
                }
            }
        }
        "q6" => {
            v.push(Params { ..base.clone() });
            if has_hints {
                for hm in [1u8, 2, 3, 4, 5] {
                    v.push(Params { hint_mode: hm, ..base.clone() });
                }
            }
        }
        "seeds" => {
            for (i, hm) in [0u8, 1, 2, 3, 1, 3].iter().enumerate() {
                if *hm > 0 && !has_hints { continue; }
                v.push(Params { hint_mode: *hm, tie: if i >= 4 { 2 } else { 0 }, seed: 100 + i as u64, ..base.clone() });
            }
        }
        "donor" => {
            v.push(Params { use_donors: true, ..base.clone() });
            if has_hints {
                v.push(Params { hint_mode: 1, use_donors: true, ..base.clone() });
                v.push(Params { hint_mode: 2, use_donors: true, ..base.clone() });
                v.push(Params { hint_mode: 3, use_donors: true, ..base.clone() });
            }
        }
        "look0" => {
            for hm in [0u8, 1, 2, 3] {
                if hm > 0 && !has_hints { continue; }
                v.push(Params { hint_mode: hm, look: 0, ..base.clone() });
            }
        }
        _ => {
            for &hm in if has_hints { &[0u8, 1, 2][..] } else { &[0u8][..] } {
                for tie in [0u8, 1, 2] {
                    for &cap in &[44usize, 40] {
                        v.push(Params { hint_mode: hm, tie, cap, seed: 7 + tie as u64, ..base.clone() });
                    }
                }
            }
        }
    }
    v
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let puz_path = arg(&args, "--puzzles", r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv");
    let base_path = arg(&args, "--base", "");
    let out_path = arg(&args, "--out", "out.csv");
    let hints_path = arg(&args, "--hints", "");
    let threads: usize = arg(&args, "--threads", "8").parse().unwrap();
    let only = arg(&args, "--only", "");
    let spec = arg(&args, "--variants", "quick");
    let log_path = arg(&args, "--log", "run.tsv");
    let raw = arg(&args, "--raw", "0") == "1";
    let mode = arg(&args, "--mode", "cons");
    let secs: f64 = arg(&args, "--secs", "10").parse().unwrap();
    let max_moves: u64 = arg(&args, "--moves", "1000000000").parse().unwrap();
    let seed_off: u64 = arg(&args, "--seed", "0").parse().unwrap();
    rayon::ThreadPoolBuilder::new().num_threads(threads).build_global().unwrap();

    let puzzles = read_puzzles(&puz_path);
    let base = if base_path.is_empty() { HashMap::new() } else { read_sub(&base_path) };
    let hints = load_hints(&hints_path);
    let donor_paths = arg(&args, "--donors", "");
    let donors: Vec<HashMap<String, Vec<[u8; 4]>>> =
        if donor_paths.is_empty() { vec![] } else { donor_paths.split(',').map(|d| read_sub(d)).collect() };
    let only_set: Vec<String> = if only.is_empty() {
        vec![]
    } else if std::path::Path::new(&only).exists() {
        std::fs::read_to_string(&only).unwrap().split_whitespace().map(|s| s.to_string()).collect()
    } else {
        only.split(',').map(|s| s.to_string()).collect()
    };
    let t0 = Instant::now();
    let done = AtomicUsize::new(0);
    let todo: Vec<&Puzzle> = puzzles.iter().filter(|p| only_set.is_empty() || only_set.contains(&p.id)).collect();
    let ntodo = todo.len();
    let results: Vec<(String, Option<Vec<[u8; 4]>>, usize, usize, f64, String)> = todo
        .par_iter()
        .map(|p| {
            let tp = Instant::now();
            let base_len = base.get(&p.id).map(|b| b.len()).unwrap_or(usize::MAX);
            let h = hints.get(&p.id);
            let mut best: Option<Vec<[u8; 4]>> = None;
            let mut best_tag = String::new();
            let pdon: Vec<Vec<search::Ins>> = donors
                .iter()
                .filter_map(|d| d.get(&p.id).and_then(|bp| lns::to_values(&p.start, bp, p.lim)))
                .collect();
            if mode == "lns" {
                if let Some(bp) = base.get(&p.id) {
                    if let Some(vals) = lns::to_values(&p.start, bp, p.lim) {
                        let seed = 12345 + p.id.bytes().map(|b| b as u64).sum::<u64>() + seed_off;
                        let res = std::panic::catch_unwind(|| lns::run_lns(&p.start, &p.targets, p.lim, vals, secs, seed, max_moves));
                        if let Ok(res) = res {
                            if let Some(rp) = regalloc(&p.start, &res) {
                                if verify(&p.start, &p.targets, p.lim, &rp) {
                                    best_tag = format!("lns{}", rp.len());
                                    best = Some(rp);
                                }
                            }
                        }
                    }
                }
            }
            if mode == "graft" {
                if let (Some(bp), Some(hh)) = (base.get(&p.id), h) {
                    if let Some(vals) = lns::to_values(&p.start, bp, p.lim) {
                        for (gi, hm) in [1u8, 2, 3].iter().enumerate() {
                            for cap in [40usize, 30] {
                                let prm = Params { hint_mode: *hm, ..Params::default() };
                                let hv: Vec<u64> = hh.vec(*hm);
                                let res = std::panic::catch_unwind(|| lns::graft(&p.start, &p.targets, p.lim, &vals, &hh.cov, &hv, &prm, cap));
                                if let Ok(Some(gp)) = res {
                                    let gp = if secs > 0.0 {
                                        lns::run_lns(&p.start, &p.targets, p.lim, gp, secs, 99 + gi as u64, max_moves)
                                    } else {
                                        gp
                                    };
                                    if let Some(rp) = regalloc(&p.start, &gp) {
                                        if verify(&p.start, &p.targets, p.lim, &rp) && best.as_ref().map_or(true, |b| rp.len() < b.len()) {
                                            best_tag = format!("graft_h{}c{}", hm, cap);
                                            best = Some(rp);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            if mode == "pipe" {
                // constructive variants -> LNS on best two
                let mut cons: Vec<Vec<search::Ins>> = vec![];
                for prm in variants(&spec, h.is_some()).iter() {
                    let hv: Vec<u64> = h.map(|hh| hh.vec(prm.hint_mode)).unwrap_or_default();
                    if prm.hint_mode > 0 && hv.is_empty() {
                        continue;
                    }
                    if let Ok(Some(prog)) = std::panic::catch_unwind(|| solve(&p.start, &p.targets, p.lim, &hv, prm, &[])) {
                        if let Some(rp) = regalloc(&p.start, &prog) {
                            if verify(&p.start, &p.targets, p.lim, &rp) {
                                cons.push(prog);
                            }
                        }
                    }
                }
                cons.sort_by_key(|c| c.len());
                cons.dedup_by_key(|c| c.len());
                let k = cons.len().min(2);
                for (ci, c) in cons.into_iter().take(k).enumerate() {
                    let seed = 777 + ci as u64 + seed_off;
                    let res = std::panic::catch_unwind(|| lns::run_lns(&p.start, &p.targets, p.lim, c, secs / k as f64, seed, max_moves));
                    if let Ok(res) = res {
                        if let Some(rp) = regalloc(&p.start, &res) {
                            if verify(&p.start, &p.targets, p.lim, &rp) && best.as_ref().map_or(true, |b| rp.len() < b.len()) {
                                best_tag = format!("pipe{}", ci);
                                best = Some(rp);
                            }
                        }
                    }
                }
            }
            let vlist = if mode == "lns" || mode == "graft" || mode == "pipe" { vec![] } else { variants(&spec, h.is_some()) };
            for (vi, prm) in vlist.iter().enumerate() {
                let hv: Vec<u64> = h.map(|hh| hh.vec(prm.hint_mode)).unwrap_or_default();
                if prm.hint_mode > 0 && hv.is_empty() {
                    continue;
                }
                let dv: Vec<search::Ins> = vec![];
                let _ = dv;
                let r = std::panic::catch_unwind(|| solve(&p.start, &p.targets, p.lim, &hv, prm, if prm.use_donors { &pdon } else { &[] }));
                let dbg = std::env::var("OPUS_DEBUG").is_ok();
                match &r {
                    Ok(None) if dbg => eprintln!("{} v{}: solve None", p.id, vi),
                    Err(_) if dbg => eprintln!("{} v{}: panic", p.id, vi),
                    _ => {}
                }
                if let Ok(Some(prog)) = r {
                    let ra = regalloc(&p.start, &prog);
                    if dbg && ra.is_none() { eprintln!("{} v{}: regalloc fail len={}", p.id, vi, prog.len()); }
                    if dbg { if let Some(rp) = &ra { if !verify(&p.start, &p.targets, p.lim, rp) { eprintln!("{} v{}: verify fail", p.id, vi); } } }
                    if let Some(rp) = ra {
                        if verify(&p.start, &p.targets, p.lim, &rp) {
                            if best.as_ref().map_or(true, |b| rp.len() < b.len()) {
                                best = Some(rp);
                                best_tag = format!("v{}h{}t{}c{}", vi, prm.hint_mode, prm.tie, prm.cap);
                            }
                        }
                    }
                }
            }
            let k = done.fetch_add(1, Ordering::Relaxed) + 1;
            let bl = best.as_ref().map(|b| b.len()).unwrap_or(usize::MAX);
            if k % 25 == 0 || k == ntodo {
                eprintln!("[{:7.1}s] {}/{} {} ours={} base={}", t0.elapsed().as_secs_f64(), k, ntodo, p.id, bl, base_len);
            }
            (p.id.clone(), best, bl, base_len, tp.elapsed().as_secs_f64(), best_tag)
        })
        .collect();
    // merge
    let mut merged: HashMap<String, Vec<[u8; 4]>> = base.clone();
    let mut log = std::fs::File::create(&log_path).unwrap();
    writeln!(log, "id\tours\tbase\tsecs\ttag").unwrap();
    let (mut sum_ours, mut sum_base, mut wins, mut saved) = (0usize, 0usize, 0, 0usize);
    for (id, best, bl, base_len, secs, tag) in &results {
        writeln!(log, "{}\t{}\t{}\t{:.2}\t{}", id, bl, base_len, secs, tag).unwrap();
        if *bl != usize::MAX {
            sum_ours += bl;
        }
        if *base_len != usize::MAX {
            sum_base += base_len;
        }
        if let Some(b) = best {
            if b.len() < *base_len || raw {
                wins += 1;
                if *base_len != usize::MAX {
                    saved += base_len - b.len();
                }
                merged.insert(id.clone(), b.clone());
            }
        }
    }
    eprintln!("puzzles={} ours_sum={} base_sum={} wins={} saved={} time={:.1}s", results.len(), sum_ours, sum_base, wins, saved, t0.elapsed().as_secs_f64());
    if merged.len() == puzzles.len() {
        // final full verification
        let mut total = 0;
        for p in &puzzles {
            let pr = &merged[&p.id];
            assert!(verify(&p.start, &p.targets, p.lim, pr), "merged program invalid for {}", p.id);
            total += pr.len();
        }
        write_sub(&out_path, &puzzles, &merged);
        eprintln!("WROTE {} total={}", out_path, total);
    }
}
