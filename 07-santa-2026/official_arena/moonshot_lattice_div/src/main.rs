use std::collections::{BTreeMap, HashMap};

#[derive(Clone, Debug)]
struct Puzzle {
    id: String,
    start: Vec<u64>,
    targets: Vec<u64>,
    limit: u64,
    family: Option<String>,
    tier: Option<String>,
}

fn load_puzzles(path: &str) -> Vec<Puzzle> {
    let mut rdr = csv::Reader::from_path(path).expect("open csv");
    let mut out = Vec::new();
    for rec in rdr.records() {
        let r = rec.expect("record");
        out.push(Puzzle {
            id: r[0].to_string(),
            start: serde_json::from_str(&r[1]).expect("start"),
            targets: serde_json::from_str(&r[2]).expect("targets"),
            limit: r[3].parse().expect("limit"),
            family: r.get(5).map(|s| s.to_string()),
            tier: r.get(6).map(|s| s.to_string()),
        });
    }
    out
}

fn load_sub_lens(path: &str) -> HashMap<String, usize> {
    let mut rdr = csv::Reader::from_path(path).expect("open sub");
    let mut out = HashMap::new();
    for rec in rdr.records() {
        let r = rec.expect("record");
        let prog: Vec<serde_json::Value> = serde_json::from_str(&r[1]).expect("prog");
        out.insert(r[0].to_string(), prog.len());
    }
    out
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

#[derive(Clone, Debug, Default)]
struct Features {
    n: usize,
    lb: usize,
    max_s: u64,
    min_t: u64,
    max_t: u64,
    span_log10: f64,
    max_log10: f64,
    limit_ratio: f64,
    top_decade: i32,
    top_decade_cnt: usize,
    num_decades: usize,
    close_abs: usize,
    close_rel: usize,
    exact_mult: usize,
    near_mult: usize,
    near_rat: usize,
    near_prod: usize,
    large_gcd: usize,
    smooth_97: usize,
    even_cnt: usize,
    smooth_bit_frac: f64,
    avg_log2_t: f64,
    total_bits: f64,
}

fn analyze_puzzle(p: &Puzzle) -> Features {
    let t = &p.targets;
    let n = t.len();
    let lb = t.iter().filter(|x| !p.start.contains(x)).count();
    let max_s = *p.start.iter().max().unwrap();
    let min_t = t[0];
    let max_t = t[n - 1];
    let span_log10 = (max_t as f64).log10() - (min_t as f64).log10();
    let max_log10 = (max_t as f64).log10();
    let limit_ratio = (p.limit as f64) / (max_t as f64);

    let mut dec_cnt: BTreeMap<i32, usize> = BTreeMap::new();
    for &x in t {
        let d = (x as f64).log10().floor() as i32;
        *dec_cnt.entry(d).or_default() += 1;
    }
    let (&top_decade, &top_decade_cnt) = dec_cnt.iter().max_by_key(|&(_, c)| *c).unwrap();

    let mut close_abs = 0;
    let mut close_rel = 0;
    for i in 0..n.saturating_sub(1) {
        let d = t[i + 1] - t[i];
        if d <= 100_000 { close_abs += 1; }
        if (d as u128) * 10000 < t[i] as u128 { close_rel += 1; }
    }

    let mut exact_mult = 0;
    let mut near_mult = 0;
    let mut near_rat = 0;
    let mut large_gcd = 0;
    for i in 0..n {
        for j in (i + 1)..n {
            let (ti, tj) = (t[i], t[j]);
            let g = gcd(ti, tj);
            if g > 1000 && (g as u128) * 1000 > ti as u128 {
                large_gcd += 1;
            }
            let q = tj / ti;
            let rem = tj % ti;
            if (2..=200).contains(&q) {
                let dist = rem.min(ti - rem);
                if dist == 0 {
                    exact_mult += 1;
                } else if dist <= 100_000 || (dist as u128) * 10000 < ti as u128 {
                    near_mult += 1;
                }
            }
            if (tj as u128) < 30u128 * (ti as u128) {
                for den in 2..=12u128 {
                    let num = ((tj as u128) * den + (ti as u128) / 2) / (ti as u128);
                    if num > den && gcd(num as u64, den as u64) == 1 {
                        let a = (tj as u128) * den;
                        let b = (ti as u128) * num;
                        let err = a.abs_diff(b);
                        if err == 0 || (err <= 100_000 * den && err * 10000 < a) {
                            near_rat += 1;
                            break;
                        }
                    }
                }
            }
        }
    }

    let mut near_prod = 0;
    for i in 0..n {
        for j in i..n {
            let prod = (t[i] as u128) * (t[j] as u128);
            if prod <= (max_t as u128) * 2 {
                for k in (j + 1)..n {
                    let err = (t[k] as u128).abs_diff(prod);
                    if err <= 100_000 || err * 10000 < t[k] as u128 {
                        near_prod += 1;
                    }
                }
            }
        }
    }

    let primes: [u64; 25] = [2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59,61,67,71,73,79,83,89,97];
    let mut smooth_97 = 0;
    let mut even_cnt = 0;
    let mut total_bits = 0.0;
    let mut tot_smooth_bits = 0.0;
    for &val in t {
        if val % 2 == 0 { even_cnt += 1; }
        let b = (val as f64).log2().max(1.0);
        total_bits += b;
        let mut x = val;
        for &pr in &primes {
            while x % pr == 0 { x /= pr; }
        }
        if x < 1000 { smooth_97 += 1; }
        tot_smooth_bits += b - (x as f64).log2().max(0.0);
    }

    Features {
        n, lb, max_s, min_t, max_t, span_log10, max_log10, limit_ratio,
        top_decade, top_decade_cnt, num_decades: dec_cnt.len(),
        close_abs, close_rel, exact_mult, near_mult, near_rat, near_prod, large_gcd,
        smooth_97, even_cnt,
        smooth_bit_frac: tot_smooth_bits / total_bits.max(1.0),
        avg_log2_t: total_bits / (n as f64),
        total_bits,
    }
}

fn classify(f: &Features) -> &'static str {
    if f.max_t <= 100 {
        return "tiny";
    }
    if f.span_log10 < 1.05 && f.num_decades <= 2 {
        return "independent";
    }
    if f.top_decade_cnt >= 10 && f.top_decade >= 11 && f.span_log10 > 2.5 {
        return "mixed";
    }
    if f.close_rel >= 1 || f.near_mult >= 2 || (f.max_log10 > 13.0 && f.near_rat >= 1) {
        return "shared";
    }
    "multiplicative"
}

fn small_factor(mut x: u64) -> Vec<u64> {
    let mut res = Vec::new();
    let mut d = 2u64;
    while d * d <= x && d <= 100_000 {
        while x % d == 0 {
            res.push(d);
            x /= d;
        }
        d += if d == 2 { 1 } else { 2 };
    }
    if x > 1 { res.push(x); }
    res
}

fn run_analyze() {
    let root = r"D:\tri-model-blitz\03-santa-2026-elf-calc";
    let practice = load_puzzles(&format!(r"{root}\data\official\practice_puzzles.csv"));
    let official = load_puzzles(&format!(r"{root}\data\official\puzzles.csv"));
    let base_lens = load_sub_lens(&format!(r"{root}\results\official\sub_official_fused_v1.csv"));

    println!("=== PRACTICE PUZZLES ({}) BY OFFICIAL FAMILY ===", practice.len());
    let mut p_by_fam: BTreeMap<String, Vec<(&Puzzle, Features)>> = BTreeMap::new();
    let mut conf: BTreeMap<(String, String), usize> = BTreeMap::new();
    for p in &practice {
        let f = analyze_puzzle(p);
        let fam = p.family.clone().unwrap_or_else(|| "none".into());
        let pred = classify(&f);
        *conf.entry((fam.clone(), pred.to_string())).or_default() += 1;
        p_by_fam.entry(fam).or_default().push((p, f));
    }

    for (fam, items) in &p_by_fam {
        let cnt = items.len();
        let tots: usize = items.iter().map(|(_, f)| f.n).sum();
        let lbs: usize = items.iter().map(|(_, f)| f.lb).sum();
        let max_s_min = items.iter().map(|(_, f)| f.max_s).min().unwrap();
        let max_s_max = items.iter().map(|(_, f)| f.max_s).max().unwrap();
        let span_min = items.iter().map(|(_, f)| f.span_log10).fold(1e9f64, f64::min);
        let span_max = items.iter().map(|(_, f)| f.span_log10).fold(0.0f64, f64::max);
        let log_min = items.iter().map(|(_, f)| f.max_log10).fold(1e9f64, f64::min);
        let log_max = items.iter().map(|(_, f)| f.max_log10).fold(0.0f64, f64::max);
        let avg = |g: fn(&Features) -> f64| items.iter().map(|(_, f)| g(f)).sum::<f64>() / cnt as f64;
        println!(
            "Family={fam:15} count={cnt:3} targets={tots:4} LB={lbs:4} max_s=[{max_s_min},{max_s_max}] span=[{span_min:.2},{span_max:.2}] max_log10=[{log_min:.2},{log_max:.2}]"
        );
        println!(
            "  avg: top_dec={:.1} cl_abs={:.2} cl_rel={:.2} ex_m={:.2} nr_m={:.2} nr_r={:.2} nr_p={:.2} lgcd={:.2} sm97={:.2} sm_bits={:.3} even={:.3}",
            avg(|f| f.top_decade_cnt as f64),
            avg(|f| f.close_abs as f64),
            avg(|f| f.close_rel as f64),
            avg(|f| f.exact_mult as f64),
            avg(|f| f.near_mult as f64),
            avg(|f| f.near_rat as f64),
            avg(|f| f.near_prod as f64),
            avg(|f| f.large_gcd as f64),
            avg(|f| f.smooth_97 as f64),
            avg(|f| f.smooth_bit_frac),
            avg(|f| f.even_cnt as f64 / f.n as f64),
        );
    }

    println!("\n=== CLASSIFIER CONFUSION ON PRACTICE ===");
    for ((t, pr), c) in &conf {
        println!("  true={t:15} pred={pr:15} : {c}");
    }

    println!("\n=== DEEP INSPECT: PRACTICE MULTIPLICATIVE (first 3) ===");
    for (p, _) in p_by_fam["multiplicative"].iter().take(3) {
        println!("  {} start={:?} n={} limit={}", p.id, p.start, p.targets.len(), p.limit);
        for (i, &v) in p.targets.iter().enumerate() {
            if i < 12 || i + 4 >= p.targets.len() {
                let fac = small_factor(v);
                let mut hint = String::new();
                for a in 0..i {
                    let q = v / p.targets[a];
                    let r = v % p.targets[a];
                    let d = r.min(p.targets[a] - r);
                    if q >= 2 && (d <= 5000 || (d as u128) * 1000 < v as u128) {
                        let sd = if r <= p.targets[a] - r { r as i64 } else { -((p.targets[a] - r) as i64) };
                        hint = format!("~ {}*T[{}]{:+}", q, a, sd);
                        break;
                    }
                    let g = gcd(v, p.targets[a]);
                    if g > 500 && hint.is_empty() {
                        hint = format!("gcd(T[{}])={} ({}*g, {}*g)", a, g, p.targets[a]/g, v/g);
                    }
                }
                println!("    T[{:2}]={:16} fac={:?} {}", i, v, fac, hint);
            }
        }
    }

    println!("\n=== DEEP INSPECT: PRACTICE SHARED (first 2) ===");
    for (p, _) in p_by_fam["shared"].iter().take(2) {
        println!("  {} start={:?} n={} limit={}", p.id, p.start, p.targets.len(), p.limit);
        for (i, &v) in p.targets.iter().enumerate().take(15) {
            let mut hints = Vec::new();
            for a in 0..i {
                let diff = v - p.targets[a];
                if diff <= 100_000 {
                    hints.push(format!("T[{}]+{}", a, diff));
                } else {
                    let q = v / p.targets[a];
                    let r = v % p.targets[a];
                    let d = r.min(p.targets[a] - r);
                    if (2..=100).contains(&q) && d <= 100_000 {
                        let sd = if r <= p.targets[a] - r { r as i64 } else { -((p.targets[a] - r) as i64) };
                        hints.push(format!("{}*T[{}]{:+}", q, a, sd));
                    }
                }
            }
            println!("    T[{:2}]={:18} hints={:?}", i, v, hints);
        }
    }

    let total_base: usize = base_lens.values().sum();
    let total_targets: usize = official.iter().map(|p| p.targets.len()).sum();
    let total_lb: usize = official.iter().map(|p| p.targets.iter().filter(|t| !p.start.contains(t)).count()).sum();
    println!("\n============================================================");
    println!("OFFICIAL 1,000 PUZZLES: targets={total_targets}, LB={total_lb}, baseline={total_base} ({:.3} ops/target)", total_base as f64 / total_targets as f64);

    let mut off_fam: BTreeMap<&str, Vec<(&Puzzle, Features, usize)>> = BTreeMap::new();
    let mut off_ind_dec: BTreeMap<i32, Vec<(&Puzzle, Features, usize)>> = BTreeMap::new();
    let mut off_mix_dec: BTreeMap<i32, Vec<(&Puzzle, Features, usize)>> = BTreeMap::new();

    for p in &official {
        let f = analyze_puzzle(p);
        let fam = classify(&f);
        let bl = base_lens[&p.id];
        off_fam.entry(fam).or_default().push((p, f.clone(), bl));
        if fam == "independent" {
            off_ind_dec.entry(f.top_decade).or_default().push((p, f, bl));
        } else if fam == "mixed" {
            off_mix_dec.entry(f.top_decade).or_default().push((p, f, bl));
        }
    }

    println!("\n=== OFFICIAL BREAKDOWN BY INFERRED FAMILY ===");
    for (fam, items) in &off_fam {
        let cnt = items.len();
        let tots: usize = items.iter().map(|(_, f, _)| f.n).sum();
        let lbs: usize = items.iter().map(|(_, f, _)| f.lb).sum();
        let bls: usize = items.iter().map(|(_, _, b)| *b).sum();
        let bits: f64 = items.iter().map(|(_, f, _)| f.total_bits).sum();
        println!(
            "  {:15}: puzzles={:4} targets={:5} LB={:5} base={:7} ({:5.2} ops/t) avg_bits={:5.1}",
            fam, cnt, tots, lbs, bls, bls as f64 / tots as f64, bits / tots as f64
        );
    }

    println!("\n=== OFFICIAL INDEPENDENT BY DECADE ===");
    for (dec, items) in &off_ind_dec {
        let cnt = items.len();
        let tots: usize = items.iter().map(|(_, f, _)| f.n).sum();
        let bls: usize = items.iter().map(|(_, _, b)| *b).sum();
        let avg_b = items.iter().map(|(_, f, _)| f.avg_log2_t).sum::<f64>() / cnt as f64;
        let min_lim_r = items.iter().map(|(_, f, _)| f.limit_ratio).fold(1e9f64, f64::min);
        println!(
            "  10^{:2}..10^{:2}: puzzles={:3} targets={:5} base={:7} ({:5.2} ops/t) avg_bits={:5.1} min_lim_r={:.4}",
            dec, dec + 1, cnt, tots, bls, bls as f64 / tots as f64, avg_b, min_lim_r
        );
    }

    println!("\n=== OFFICIAL MIXED BY TOP DECADE ===");
    for (dec, items) in &off_mix_dec {
        let cnt = items.len();
        let tots: usize = items.iter().map(|(_, f, _)| f.n).sum();
        let bls: usize = items.iter().map(|(_, _, b)| *b).sum();
        let top_tots: usize = items.iter().map(|(_, f, _)| f.top_decade_cnt).sum();
        println!(
            "  top=10^{:2}: puzzles={:3} targets={:5} (in_top_dec={:5}) base={:7} ({:5.2} ops/t)",
            dec, cnt, tots, top_tots, bls, bls as f64 / tots as f64
        );
    }

    let mut ind_even = 0usize;
    let mut ind_div3 = 0usize;
    let mut ind_div5 = 0usize;
    let mut ind_tot = 0usize;
    let mut ind_max_gcd = 0u64;
    for (p, _, _) in &off_fam["independent"] {
        for &v in &p.targets {
            ind_tot += 1;
            if v % 2 == 0 { ind_even += 1; }
            if v % 3 == 0 { ind_div3 += 1; }
            if v % 5 == 0 { ind_div5 += 1; }
        }
        for i in 0..p.targets.len() {
            for j in (i+1)..p.targets.len() {
                let g = gcd(p.targets[i], p.targets[j]);
                if g > ind_max_gcd { ind_max_gcd = g; }
            }
        }
    }
    println!("\n=== INDEPENDENT RANDOMNESS CHECK ({ind_tot} targets) ===");
    println!("  even={:.4} (0.5), div3={:.4} (0.3333), div5={:.4} (0.2), max_pair_gcd={}",
        ind_even as f64 / ind_tot as f64,
        ind_div3 as f64 / ind_tot as f64,
        ind_div5 as f64 / ind_tot as f64,
        ind_max_gcd
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(|s| s.as_str()) == Some("analyze") {
        run_analyze();
    } else {
        println!("Usage: moonshot_lattice_div analyze");
    }
}
