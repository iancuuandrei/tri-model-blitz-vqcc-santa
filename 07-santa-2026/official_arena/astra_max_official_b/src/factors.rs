use crate::{bank::Bank, cover::Map, machine::*, search::synth, solve::values};
// For noisy products x=ab+u, y=ac+v, z=bc+w the ratio xy/z
// estimates a^2. The floating-point estimates only nominate integers.
// Every candidate and every final instruction is evaluated in integers.
fn near(x: V, d: V) -> (V, V) {
    let a = (x + d / 2) / d;
    (a, x.abs_diff(a * d))
}
fn affinity(d: V, t: V) -> i32 {
    if t < d * 3 {
        return 0;
    }
    let (a, r) = near(t, d);
    let bits = d.ilog2() as i32;
    let residual = (r + 1).ilog2() as i32;
    let mut gain = (bits - residual - 4).max(0);
    if r < 96 {
        gain += 2
    }
    if r == 0 {
        gain += 2
    }
    if a == d {
        gain += 5
    }
    if a > 50_000_000 {
        gain /= 2
    }
    gain
}
fn candidates(p: &Puzzle) -> Vec<V> {
    let ts = &p.goals[..p.goals.len().min(17)];
    let mut options = Map::default();
    let mut insert = |z: f64| {
        let v = z.round() as V;
        if (120..=35_000_000).contains(&v) {
            options.entry(v).or_insert(());
        }
    };
    for &x in ts {
        for m in 1..=16 {
            insert((x as f64 / m as f64).sqrt())
        }
    }
    for (i, &x) in ts.iter().enumerate() {
        for &y in &ts[..i] {
            for &z in ts {
                if z != x && z != y {
                    insert((x as f64 * y as f64 / z as f64).sqrt())
                }
            }
        }
    }
    let mut pool = options.into_keys().collect::<Vec<_>>();
    let evaluate = |a: V| {
        let mut sum = 0;
        for &x in &p.goals {
            let q = affinity(a, x);
            sum += q + q * q / 10
        }
        sum
    };
    let mut first = pool.iter().map(|&x| (evaluate(x), x)).collect::<Vec<_>>();
    first.sort_unstable_by(|a, b| b.cmp(a));
    first.truncate(20);
    for (_, x) in first {
        for &t in ts {
            let (y, r) = near(t, x);
            if (120..=35_000_000).contains(&y) && r < 26000 {
                pool.push(y)
            }
        }
        for d in 1..=3 {
            pool.extend([x + d, x - d]);
        }
    }
    pool.sort_unstable();
    pool.dedup();
    let mut scores = pool.iter().map(|&x| (evaluate(x), x)).collect::<Vec<_>>();
    scores.sort_unstable_by(|a, b| b.cmp(a));
    scores.truncate(72);
    let mut chosen = vec![];
    let mut best = [0i32; 32];
    for _ in 0..6 {
        let mut win = (0, 0);
        for &(s, x) in &scores {
            if chosen.iter().any(|&a: &V| a.max(x) % a.min(x) == 0) {
                continue;
            }
            let mut delta = 0;
            let mut support = 0;
            for (k, &t) in p.goals.iter().enumerate() {
                let a = affinity(x, t);
                let q = a + a * a / 10;
                delta += (q - best[k]).max(0);
                if a >= 5 {
                    support += 1
                }
            }
            if support >= 2 || p.goals.iter().any(|&t| t.abs_diff(x * x) < 256) {
                win = win.max((delta + s / 7, x));
            }
        }
        if win.0 < 17 {
            break;
        }
        chosen.push(win.1);
        for (k, &t) in p.goals.iter().enumerate() {
            let a = affinity(win.1, t);
            best[k] = best[k].max(a + a * a / 10)
        }
    }
    chosen
}
pub fn plan(p: &Puzzle, b: &mut Bank, mode: usize) -> Option<crate::radix::Plan> {
    if p.init.iter().any(|&x| x > 34) || p.goals.len() < 6 {
        return None;
    }
    let mut xs = candidates(p);
    if xs.is_empty() {
        return None;
    }
    if mode % 2 == 1 {
        xs.reverse()
    }
    let mut v = p.init.clone();
    let mut g = vec![];
    for e in [div(v[0], v[0]), add(1, 1), add(2, 1), add(2, 2)] {
        if !v.contains(&e.z) {
            v.push(e.z);
            g.push(e)
        }
    }
    for &x in &xs {
        if v.contains(&x) {
            continue;
        }
        let vs = values(p, &g, x, 44);
        b.build(&vs, p.limit, 1 << 34);
        let path = synth(b, x, 3, 44, false)?;
        for e in path {
            if !v.contains(&e.z) {
                g.push(e);
                v.push(e.z)
            }
        }
    }
    let mut freq = Map::default();
    let mut products = vec![];
    for (i, &a) in xs.iter().enumerate() {
        for &d in &xs[..=i] {
            if a > p.limit / d {
                continue;
            }
            let m = a * d;
            let mut count = 0;
            for &t in &p.goals {
                let (k, r) = near(t, m);
                if k > 0 && k <= 65536 && r <= 20000 && (r + 1).ilog2() + 6 < t.ilog2() {
                    if k == 1 {
                        count += 1
                    } else {
                        *freq.entry(k).or_default() += 3
                    }
                    if r > 0 {
                        *freq.entry(r).or_default() += 3
                    }
                }
            }
            if count > 0 {
                products.push(mul(a, d))
            }
        }
    }
    if mode % 2 == 1 {
        let n = (v.len() + 5).min(37);
        crate::radix::cover(&mut v, &mut g, &mut freq, p, n);
    }
    for e in products {
        if !v.contains(&e.z) {
            g.push(e);
            v.push(e.z)
        }
    }
    Some(crate::radix::Plan {
        radix: 0,
        g,
        order: p.goals.clone(),
    })
}
