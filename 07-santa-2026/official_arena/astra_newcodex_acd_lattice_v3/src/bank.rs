//! Register-bank choice, exact division and quotient/remainder repairs.
use crate::{dag::*, relations::*};
use referee::{Op::*, Puzzle};
use std::cmp::Reverse;

struct Bank {
    code: Map<Option<E>>,
    products: Vec<u64>,
    alphabet: Vec<u64>,
}
impl Bank {
    fn new(v: &[u64], lim: u64) -> Self {
        let mut code: Map<_> = v.iter().map(|&x| (x, None)).collect();
        let mut products = vec![];
        for (i, &x) in v.iter().enumerate() {
            for &y in &v[..=i] {
                let (a, b) = (x.max(y), x.min(y));
                let mut add = |e: E| {
                    code.entry(e.v).or_insert(Some(e));
                };
                if a + b <= lim {
                    add(E::new(a, Add, b))
                }
                if a > b {
                    add(E::new(a, Sub, b))
                }
                if b > 1 && a <= lim / b {
                    add(E::new(a, Mul, b));
                    products.push(a * b);
                }
                if a % b == 0 {
                    add(E::new(a, Div, b))
                }
            }
        }
        let mut alphabet: Vec<_> = code.keys().copied().collect();
        alphabet.sort_unstable();
        products.sort_unstable();
        products.dedup();
        Self {
            code,
            products,
            alphabet,
        }
    }
    fn score(&self, p: &Puzzle) -> (usize, usize, usize) {
        let mut hits = 0;
        let mut near = 0;
        for &t in &p.targets {
            let mut best = 6;
            for &a in &self.products {
                if a >= t {
                    break;
                }
                for q in [t / a, t / a + 1] {
                    if a * q > p.value_limit {
                        continue;
                    }
                    let r = t.abs_diff(a * q);
                    let x = self.code.get(&q);
                    let y = self.code.get(&r);
                    if x.is_some() && (y.is_some() || r == 0) {
                        let c = 1
                            + usize::from(r != 0)
                            + [self.code.get(&a), x, y]
                                .into_iter()
                                .filter(|z| matches!(z, Some(Some(_))))
                                .count();
                        best = best.min(c);
                    }
                    if x.is_some() || (y.is_some() && a > t.isqrt() / 32) {
                        near += 1;
                    }
                }
            }
            hits += 6 - best;
        }
        (hits, near, self.code.len())
    }
    fn emit(&self, t: u64, a: u64, d: u64, q: u64, r: u64, lim: u64) -> Option<Plan> {
        if q == 0 || d == 0 || q > lim / a || d > lim / t || (a * q).abs_diff(d * t) != r {
            return None;
        }
        let mut z = vec![];
        for x in [a, q, r, d] {
            if x == 0 || x == 1 && r != 1 {
                continue;
            }
            if let Some(&Some(e)) = self.code.get(&x) {
                if !z.contains(&e) {
                    z.push(e)
                }
            } else if !self.code.contains_key(&x) {
                return None;
            }
        }
        if q > 1 {
            z.push(E::new(a, Mul, q))
        }
        if r != 0 {
            z.push(E::adjust(a * q, t * d))
        }
        if d > 1 {
            z.push(E::new(t * d, Div, d))
        }
        if z.last().is_none_or(|e| e.v != t) {
            return None;
        }
        Some(z)
    }
}

// Prefer distinct products and differences (the Sidon/Golomb objectives).
// All chosen constants already have definitions in the warm program. The
// scheduler is charged for all that survive, even when a leaf is replaced.
fn select(p: &Puzzle, h: &Helpers, tune: bool) -> Bank {
    let mut order: Vec<_> = (0..h.g.val.len())
        .filter(|&i| !h.ban[i] && h.g.val[i] <= 100_000_000)
        .collect();
    order.sort_by_key(|&i| (i >= h.g.base, Reverse(h.g.uses[i]), i));
    let mut pool = vec![];
    let mut products = Set::default();
    let mut gaps = Set::default();
    while pool.len() < 44 && !order.is_empty() {
        let j = order
            .iter()
            .enumerate()
            .max_by_key(|&(j, &i)| {
                let v = h.g.val[i];
                let uniq = pool
                    .iter()
                    .map(|&x| {
                        usize::from(!gaps.contains(&v.abs_diff(x)))
                            + 2 * usize::from(!products.contains(&(v * x)))
                            + usize::from((10_000_000..=10_000_000_000_000).contains(&(v * x)))
                    })
                    .sum::<usize>();
                (i < h.g.base, uniq + 3 * h.g.uses[i].min(12), Reverse(j))
            })
            .unwrap()
            .0;
        let v = h.g.val[order.remove(j)];
        for &x in &pool {
            products.insert(v * x);
            gaps.insert(v.abs_diff(x));
        }
        pool.push(v);
    }
    let mut b = Bank::new(&pool, p.value_limit);
    if tune && !order.is_empty() {
        let mut score = b.score(p);
        for (k, &idx) in order.iter().take(6).enumerate() {
            let i = pool.len() - 1 - k;
            let old = std::mem::replace(&mut pool[i], h.g.val[idx]);
            let alt = Bank::new(&pool, p.value_limit);
            let alt_score = alt.score(p);
            if alt_score > score {
                score = alt_score;
                b = alt
            } else {
                pool[i] = old
            }
        }
    }
    b
}
// Gauss reduction in dimension two. Both coordinates are signed, so the
// returned rows cover positive and negative corrections. |T|,|a| <= 10^18.
fn gauss(t: u64, a: u64) -> [(i128, i128); 2] {
    let (mut x, mut y) = ((1, t as i128 % a as i128), (0, a as i128));
    let norm = |(u, v): (i128, i128)| u * u + v * v;
    loop {
        if norm(x) > norm(y) {
            std::mem::swap(&mut x, &mut y)
        }
        let s = x.0 * y.0 + x.1 * y.1;
        let n = norm(x);
        if 2 * s.abs() <= n {
            break;
        }
        let k = s.signum() * ((s.abs() + n / 2) / n);
        y = (y.0 - k * x.0, y.1 - k * x.1);
    }
    [x, y]
}
fn probe(
    p: &Puzzle,
    h: &Helpers,
    b: &Bank,
    full: bool,
    fixes: &mut Vec<(isize, Plan)>,
) -> (usize, usize) {
    let lim = p.value_limit;
    let mut tried = 0;
    let mut hits = 0;
    let mut choices = vec![Vec::<Plan>::new(); p.targets.len()];
    let mut den = b.alphabet.clone();
    if !den.contains(&1) {
        den.insert(0, 1)
    }
    let mut cs = b.alphabet.clone();
    cs.insert(0, 0);
    let sz = (2 * cs.len()).next_power_of_two();
    let mut first = vec![usize::MAX; sz];
    let mut prev = vec![0; cs.len()];
    let mut residues = vec![0; cs.len()];
    for &a in &b.products {
        // Enumerate the finite alphabet with a residue index. Reduced basis
        // vectors are just seeds, never a completeness assumption.
        if full {
            first.fill(usize::MAX);
            for (i, &c) in cs.iter().enumerate() {
                let r = c % a;
                residues[i] = r;
                let k = hash(r) as usize & (sz - 1);
                prev[i] = first[k];
                first[k] = i;
            }
        }
        for (i, &t) in p.targets.iter().enumerate() {
            tried += 1;
            let mut test = |d: u64, q: u64, r: u64| {
                if let Some(z) = b.emit(t, a, d, q, r, lim) {
                    hits += 1;
                    if z.len() < h.costs[i] && !choices[i].contains(&z) {
                        choices[i].push(z);
                        if choices[i].len() > 10 {
                            choices[i].sort_by_key(Vec::len);
                            choices[i].truncate(8)
                        }
                    }
                }
            };
            for (d, r) in gauss(t, a) {
                let z = d.unsigned_abs() as u64;
                if z == 0 || z > lim / t {
                    continue;
                }
                let u = z as i128 * t as i128 - r * d.signum();
                if u > 0 && u <= lim as i128 {
                    test(z, u as u64 / a, r.unsigned_abs() as u64);
                }
            }
            if !full {
                continue;
            }
            for &d in &den {
                if d > lim / t {
                    break;
                }
                let x = d * t;
                let residue = x % a;
                for (sgn, key) in [
                    (1, residue),
                    (-1, if residue == 0 { 0 } else { a - residue }),
                ] {
                    let mut j = first[hash(key) as usize & (sz - 1)];
                    while j != usize::MAX {
                        if residues[j] == key {
                            let c = cs[j];
                            let z = if sgn == 1 { x.saturating_sub(c) } else { x + c };
                            if z > 0
                                && z <= lim
                                && (c != 0 || sgn == 1)
                                && (z == a || b.code.contains_key(&(z / a)))
                            {
                                test(d, z / a, c)
                            }
                        }
                        j = prev[j];
                    }
                }
            }
        }
    }
    for (i, z) in choices.into_iter().enumerate() {
        for q in z {
            fixes.push(((h.costs[i] - q.len()) as isize, q));
        }
    }
    (tried, hits)
}

// A compact necessary-condition filter for the costlier two-step queries.
// Hits are always reconstructed with the full graph and exact cut mask.
pub struct Filter(Vec<u64>);
impl Filter {
    #[inline]
    fn add(&mut self, v: u64) {
        let z = hash(v);
        self.0[(z as usize >> 6) & 65535] |= 1 << (z & 63);
        self.0[(z as usize >> 28) & 65535] |= 1 << ((z >> 52) & 63);
    }
    #[inline]
    pub fn has(&self, v: u64) -> bool {
        let z = hash(v);
        self.0[(z as usize >> 6) & 65535] >> (z & 63) & 1 == 1
            && self.0[(z as usize >> 28) & 65535] >> ((z >> 52) & 63) & 1 == 1
    }
    pub fn new(h: &Helpers) -> Self {
        let mut small: Vec<_> =
            h.g.val
                .iter()
                .copied()
                .filter(|&x| x <= 2_000_000_000)
                .collect();
        small.sort_unstable_by_key(|&x| (Reverse(h.g.uses[h.g.id[&x]]), x));
        small.truncate(70);
        let mut f = Self(vec![0; 65536]);
        f.add(0);
        for &v in &h.g.val {
            f.add(v)
        }
        for (i, &x) in small.iter().enumerate() {
            for &y in &small[..=i] {
                for w in [x + y, x.abs_diff(y), x * y] {
                    if w == 0 || w > h.limit {
                        continue;
                    }
                    f.add(w);
                    for &z in &small {
                        f.add(w + z);
                        f.add(w.abs_diff(z));
                        if w as u128 * z as u128 <= h.limit as u128 {
                            f.add(w * z)
                        }
                        if w % z == 0 {
                            f.add(w / z)
                        }
                    }
                }
            }
        }
        f
    }
}

fn radix(h: &Helpers, b: &Bank, fixes: &mut Vec<(isize, Plan)>) {
    let g = &h.g;
    let mut keys: Vec<u64> = b
        .alphabet
        .iter()
        .copied()
        .chain(g.val.iter().copied())
        .filter(|&a| a > 1)
        .collect();
    keys.sort_unstable();
    keys.dedup();
    let mut f = None;
    for i in (g.base..g.val.len()).rev() {
        let t = g.val[i];
        let (cost, blocked) = g.cut(i);
        if t < 1000 || cost < 5 {
            continue;
        }
        let bloom = f.get_or_insert_with(|| Filter::new(h));
        let build = |v: u64, max: usize| -> Option<Plan> {
            if v == 0 || g.id.get(&v).is_some_and(|&j| !blocked[j]) {
                return Some(vec![]);
            }
            if max == 0 {
                return None;
            }
            if let Some(e) = h.atlas.one(v, &g.val, &blocked) {
                return Some(vec![e]);
            }
            if max < 2 {
                return None;
            }
            h.atlas.two(v, &g.val, &blocked, h.limit)
        };
        let mut best = cost;
        let mut chosen = None;
        for &a in &keys {
            if a >= t {
                break;
            }
            if best < 4 {
                break;
            }
            for q in [t / a, t / a + 1] {
                let x = a * q;
                let r = x.abs_diff(t);
                if x > h.limit || !bloom.has(q) || !bloom.has(r) {
                    continue;
                }
                let core = 1 + usize::from(r != 0);
                let Some(mut z) = build(a, 1) else { continue };
                let Some(qq) = build(q, best.saturating_sub(z.len() + core + 1)) else {
                    continue;
                };
                z.extend(qq);
                if z.len() + core >= best {
                    continue;
                }
                let Some(rr) = build(r, best - z.len() - core - 1) else {
                    continue;
                };
                z.extend(rr);
                if z.len() + core >= best {
                    continue;
                }
                z.push(E::new(a, Mul, q));
                if t != x {
                    z.push(E::adjust(x, t))
                }
                best = z.len();
                chosen = Some(z);
            }
        }
        if let Some(z) = chosen {
            fixes.push(((cost - best) as isize, z));
        }
    }
}
pub fn search(p: &Puzzle, warm: &Plan, h: &Helpers) -> (Plan, usize, usize) {
    let mut d = warm.clone();
    let mut fixes = vec![];
    if p.targets.len() <= 4 {
        return (d, 0, 0);
    }
    let full = p.targets[0] * 10 >= *p.targets.last().unwrap();
    let bank = select(p, h, full);
    let (tried, hits) = probe(p, h, &bank, full, &mut fixes);
    radix(h, &bank, &mut fixes);
    apply_best(p, &mut d, fixes);
    (d, tried, hits)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn gauss_basis() {
        for t in [1, 3, 111, 67337231, 999999999999999997] {
            for a in [2, 17, 98, 75499054, 99999999843211] {
                let [x, y] = gauss(t, a);
                for (d, r) in [x, y] {
                    assert_eq!((t as i128 * d - r) % a as i128, 0)
                }
                assert_eq!((x.0 * y.1 - x.1 * y.0).abs(), a as i128);
                assert!(x.0 * x.0 + x.1 * x.1 >= 2 * (x.0 * y.0 + x.1 * y.1).abs());
            }
        }
    }
}

// Joint radix selection over target and helper alternatives. The same
// Boolean setup variables used for divisor cover also price common radices,
// quotient expressions and corrections. Only a strictly shorter scheduled
// program can replace a previously verified incumbent.
pub fn joint(p: &Puzzle, pr: &referee::Program) -> (Option<referee::Program>, usize, usize) {
    if p.targets.len() < 5 {
        return (None, 0, 0);
    }
    let base = lift(p, pr);
    let h = Helpers::new(p, &base);
    let g = &h.g;
    let mut keys = g.val.clone();
    let mut small: Vec<_> = (0..g.val.len())
        .filter(|&i| g.val[i] <= 100_000_000)
        .collect();
    small.sort_unstable_by_key(|&i| (Reverse(g.uses[i]), i));
    small.truncate(84);
    for (j, &i) in small.iter().enumerate() {
        let x = g.val[i];
        for &k in &small[..=j] {
            let y = g.val[k];
            keys.extend([x + y, x.abs_diff(y), x * y]);
            let (a, b) = (x.max(y), x.min(y));
            if a % b == 0 {
                keys.push(a / b)
            }
        }
    }
    keys.retain(|&x| x > 1 && x <= p.value_limit);
    keys.sort_unstable();
    keys.dedup();
    let mut options = vec![vec![]; p.targets.len()];
    let mut extras = vec![];
    let mut trials = 0;
    let f = Filter::new(&h);
    for i in (g.base..g.val.len()).rev() {
        let t = g.val[i];
        let (cost, blocked) = g.cut(i);
        let target = p.targets.binary_search(&t).ok();
        if cost < 4 || target.is_none() && cost < 5 || t < 5000 {
            continue;
        }
        let mut budget = 80;
        let build = |v: u64, max: usize| -> Option<Plan> {
            if v == 0 || g.id.get(&v).is_some_and(|&j| !blocked[j]) {
                return Some(vec![]);
            }
            if max == 0 {
                return None;
            }
            if let Some(e) = h.atlas.one(v, &g.val, &blocked) {
                return Some(vec![e]);
            }
            if max < 2 {
                return None;
            }
            h.atlas.two(v, &g.val, &blocked, p.value_limit)
        };
        let mut cand = vec![];
        let mut cap = if target.is_some() { cost + 1 } else { cost - 1 };
        let split = keys.partition_point(|&x| x < t.isqrt());
        // Work from balanced products outwards. A small allowance for equal
        // or more expensive recipes is useful when two helper sets overlap.
        'key: for off in 0..2 * split.max(keys.len() - split) {
            let select = if off % 2 == 0 {
                split + off / 2
            } else {
                split.wrapping_sub(1 + off / 2)
            };
            let Some(&a) = keys.get(select) else { continue };
            if a >= t {
                continue;
            }
            let q0 = t / a;
            for q in [q0, q0 + 1] {
                if q < 2 {
                    continue;
                }
                let u = q * a;
                let r = t.abs_diff(u);
                let core = 1 + usize::from(r > 0);
                if u > p.value_limit || !f.has(q) || !f.has(r) || cap < core {
                    continue;
                }
                let Some(mut z) = build(a, 1) else { continue };
                if z.len() + core > cap {
                    continue;
                }
                if cap <= core + z.len() + 2
                    && r != 0
                    && !g.id.contains_key(&q)
                    && !g.id.contains_key(&r)
                    && h.atlas.one(q, &g.val, &blocked).is_none()
                {
                    continue;
                }
                if budget == 0 {
                    break 'key;
                }
                budget -= 1;
                let Some(qe) = build(q, cap - core - z.len()) else {
                    continue;
                };
                z.extend(qe);
                let Some(re) = build(r, cap - core - z.len()) else {
                    continue;
                };
                z.extend(re);
                z.push(E::new(a, Mul, q));
                if r > 0 {
                    z.push(E::adjust(u, t));
                }
                if z.len() < cost && target.is_none() {
                    cap = z.len() - 1;
                }
                cand.push(z);
            }
        }
        cand.sort_by_key(Vec::len);
        cand.truncate(24);
        if let Some(j) = target {
            trials += cand.len();
            options[j] = cand;
        } else if let Some(z) = cand.into_iter().next() {
            extras.push(((cost - z.len()) as isize, z));
        }
    }
    let (mut d, bits) = crate::cover::choose(p, &base, &h, &options);
    let mut best = compile(p, &d, pr.len());
    apply_best(p, &mut d, extras);
    let cap = best.as_ref().map_or(pr.len(), Vec::len);
    if let Some(q) = compile(p, &d, cap) {
        best = Some(q)
    }
    (best, bits, trials)
}
