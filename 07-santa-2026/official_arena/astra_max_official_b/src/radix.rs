use crate::{
    bank::Bank,
    cover::{Map, pairs},
    machine::*,
    search::synth,
};
// Balanced signed-digit trie. Multiply and correction nodes are identified
// by numeric value so prefixes used by several roots are shared.
fn digit(t: V, b: V, limit: V) -> (V, V) {
    let (q, r) = (t / b, t % b);
    if b - r < r && t + (b - r) <= limit {
        (q + 1, b - r)
    } else {
        (q, r)
    }
}
fn score(p: &Puzzle, b: V, freq: &mut Map<u32>) -> i64 {
    let mut seen: Map<()> = Map::default();
    freq.clear();
    let mut total = 0i64;
    for &t in &p.goals {
        let mut v = t;
        while v >= b {
            if seen.insert(v, ()).is_some() {
                break;
            }
            let (q, r) = digit(v, b, p.limit);
            total += 100;
            if r > 0 {
                total += 100;
                *freq.entry(r).or_default() += 1;
            }
            v = q;
        }
        if v > 0 && v < b {
            *freq.entry(v).or_default() += 1
        }
    }
    for &x in freq.keys() {
        if !p.init.contains(&x) {
            total += if x < 40 {
                45
            } else {
                75 + 4 * x.ilog2() as i64
            }
        }
    }
    total
}
fn choose(p: &Puzzle, r: &mut Rng) -> (V, Map<u32>) {
    let mut best = (i64::MAX, 17u64);
    let mut freq = Map::default();
    for b in (3..=128).chain((0..256).map(|_| {
        let x = 1 << r.pick(17);
        (x + 2 + r.pick(x)) as V
    })) {
        if b > p.limit.min(*p.goals.last().unwrap()) {
            continue;
        }
        let s = score(p, b, &mut freq);
        best = best.min((s, b));
    }
    score(p, best.1, &mut freq);
    (best.1, freq)
}
fn reward(freq: &Map<u32>, z: V) -> u64 {
    let Some(&v) = freq.get(&z) else { return 0 };
    v as u64 * 8 + z.ilog2() as u64
}
fn marginal(x: V, v: &[V], freq: &Map<u32>, limit: V) -> u64 {
    let mut gain = reward(freq, x) * 4;
    for &y in v {
        gain += reward(freq, x + y) + reward(freq, x.abs_diff(y));
        if x <= limit / y {
            gain += reward(freq, x * y)
        }
        if x % y == 0 {
            gain += reward(freq, x / y)
        }
        if y % x == 0 {
            gain += reward(freq, y / x)
        }
    }
    gain
}
pub fn cover(v: &mut Vec<V>, g: &mut Prog, freq: &mut Map<u32>, p: &Puzzle, n: usize) {
    // Greedy marginal-gain coverage by an extra basis and its one-op closure.
    while v.len() < n.min(44) {
        for &x in v.iter() {
            freq.remove(&x);
        }
        let mut options = Map::default();
        pairs(v, p.limit, |e, _, _| {
            if !v.contains(&e.z) && e.z <= 1 << 21 {
                options.entry(e.z).or_insert(e);
            }
        });
        let mut best = (0, 0);
        let mut take = None;
        for &e in options.values() {
            let key = (marginal(e.z, v, freq, p.limit), e.z);
            if key > best {
                best = key;
                take = Some(e);
            }
        }
        if best.0 == 0 {
            break;
        }
        let Some(e) = take else { break };
        v.push(e.z);
        g.push(e);
        // Keep uncovered demand as a secondary incentive for direct hits.
        for &x in v.iter() {
            let z = e.z;
            for a in [x + z, x.abs_diff(z), x.saturating_mul(z)] {
                if let Some(q) = freq.get_mut(&a) {
                    *q /= 2
                }
            }
        }
        freq.retain(|_, q| *q > 0);
    }
}
pub struct Plan {
    pub radix: V,
    pub g: Prog,
    pub order: Vec<V>,
}
pub fn plan(p: &Puzzle, r: &mut Rng, b: &mut Bank, kind: usize) -> Plan {
    let (radix, mut freq) = choose(p, r);
    for &x in &p.goals {
        for &y in &p.goals {
            if x <= y {
                continue;
            }
            let q = (x + y / 2) / y;
            if q > 1 << 20 {
                continue;
            }
            let delta = x.abs_diff(q * y);
            if delta > 0 && delta < 1 << 20 && delta.ilog2() + 7 < x.ilog2() {
                *freq.entry(delta).or_default() += 4;
                if delta % q == 0 {
                    *freq.entry(delta / q).or_default() += 3
                }
                if q > 1 {
                    *freq.entry(q).or_default() += 6
                }
            }
        }
    }
    let mut g = vec![];
    let mut v = p.init.clone();
    if !v.contains(&1) {
        g.push(div(v[0], v[0]));
        v.push(1)
    }
    if !v.contains(&2) {
        g.push(add(1, 1));
        v.push(2)
    }
    let wanted = if kind % 2 == 0 { 8 } else { 13 };
    cover(&mut v, &mut g, &mut freq, p, wanted);
    if !v.contains(&radix) {
        b.build(&v, p.limit, 1 << 34);
        if let Some(path) = synth(b, radix, 2, 64, false) {
            for e in path {
                if !v.contains(&e.z) {
                    v.push(e.z);
                    g.push(e)
                }
            }
        }
    }
    let mut order = p.goals.clone();
    order.sort_by_key(|&t| {
        let mut q = t;
        let mut d = 0;
        while q >= radix {
            q = digit(q, radix, p.limit).0;
            d += 1
        }
        (d, q, t)
    });
    Plan { radix, g, order }
}
pub fn prefix(b: &Bank, target: V, radix: V, cutoff: usize) -> Option<Prog> {
    if radix < 2 || b.cost(radix) != 0 {
        return None;
    }
    let mut v = target;
    let mut suffix = vec![];
    let mut best = None;
    let mut bound = cutoff;
    while v >= radix {
        let (q, r) = digit(v, radix, b.limit);
        if r > 0 && b.cost(r) > 2 {
            break;
        }
        let mut tail = vec![mul(q, radix)];
        if r != 0 {
            b.append(r, &mut tail);
            tail.push(if q * radix > v {
                sub(q * radix, r)
            } else {
                add(q * radix, r)
            });
        }
        tail.append(&mut suffix);
        suffix = tail;
        if suffix.len() >= bound {
            break;
        }
        if b.cost(q) <= 2 && suffix.len() + (b.cost(q) as usize) < bound {
            let mut h = vec![];
            b.append(q, &mut h);
            h.extend_from_slice(&suffix);
            bound = h.len();
            best = Some(h);
        }
        v = q;
    }
    best
}
