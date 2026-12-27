//! Structural hypotheses. Integers up to 10^18 are calculator values, and
//! no inferred relation is accepted as an instruction without a VM replay.
use crate::{
    data::*,
    factor::{gcd, sqroot},
};
use std::cmp::Reverse;
use std::collections::{BTreeMap, VecDeque};

pub fn nearest(x: V, d: V) -> V {
    (x + d / 2) / d
}
pub fn signed(x: i64, d: V) -> i64 {
    x.signum() * nearest(x.unsigned_abs(), d) as i64
}
fn cf(mut x: V, mut y: V, max: V, mut take: impl FnMut(V, V)) {
    let (mut p0, mut p1, mut q0, mut q1) = (0, 1, 1, 0);
    while y != 0 {
        let k = x / y;
        (x, y) = (y, x % y);
        (p0, p1) = (p1, k * p1 + p0);
        (q0, q1) = (q1, k * q1 + q0);
        if q1 > max {
            break;
        }
        if p1 > 0 {
            take(p1, q1)
        }
    }
}
#[derive(Clone, Debug)]
pub struct Hub {
    pub h: V,
    pub items: Vec<(usize, V)>,
}
/// Reduced rational component labels. If noisy edges give an unusable
/// common scale, retain the independent pair estimates.
pub fn clusters(t: &[V]) -> Vec<Hub> {
    let n = t.len();
    let mut adj = vec![vec![]; n];
    let mut pairs = Vec::new();
    for (i, &x) in t.iter().enumerate() {
        if x < 500 {
            continue;
        }
        for (j, &y) in t.iter().enumerate().skip(i + 1) {
            let mut best = None;
            cf(y, x, 300, |p, q| {
                let err = (q as u128 * y as u128).abs_diff(p as u128 * x as u128);
                let test = err * q as u128;
                if test * 2000 >= x as u128 {
                    return;
                }
                let h = nearest(y, p);
                if h <= 50 || x.abs_diff(h * q).max(y.abs_diff(h * p)) >= 50000.max(h / 2000) {
                    return;
                }
                let v = (test, q, p, h);
                if best.is_none_or(|old| v < old) {
                    best = Some(v)
                }
            });
            if let Some((e, q, p, h)) = best {
                let key = (e * 1_000_000_000_000 / (x as u128)) as V;
                adj[i].push((key, j, q, p));
                adj[j].push((key, i, p, q));
                pairs.push(Hub {
                    h,
                    items: vec![(i, q), (j, p)],
                })
            }
        }
        adj[i].sort_unstable();
    }
    let mut labels = vec![(0u64, 1u64); n];
    let mut hubs = Vec::new();
    for i in 0..n {
        if labels[i].0 != 0 || adj[i].is_empty() {
            continue;
        }
        labels[i] = (1, 1);
        let mut todo = VecDeque::from([i]);
        let mut cc = Vec::new();
        let mut lcm = 1u64;
        while let Some(u) = todo.pop_front() {
            cc.push(u);
            for &(_, v, q, p) in &adj[u] {
                if labels[v].0 != 0 {
                    continue;
                }
                let (a, b) = labels[u];
                let (g, h) = (gcd(a, q), gcd(b, p));
                let Some(num) = (a / g).checked_mul(p / h) else {
                    continue;
                };
                let Some(den) = (b / h).checked_mul(q / g) else {
                    continue;
                };
                let Some(l) = (lcm / gcd(lcm, den)).checked_mul(den) else {
                    continue;
                };
                if l > t[i] || num > t[v] {
                    continue;
                }
                labels[v] = (num, den);
                lcm = l;
                todo.push_back(v)
            }
        }
        let mut items: Vec<_> = cc
            .iter()
            .filter_map(|&j| {
                let (a, b) = labels[j];
                a.checked_mul(lcm / b)
                    .filter(|&v| v <= t[j])
                    .map(|v| (j, v))
            })
            .collect();
        if items.len() < 2 {
            continue;
        }
        let g = items.iter().fold(0, |g, (_, s)| gcd(g, *s));
        for (_, s) in &mut items {
            *s /= g
        }
        items.sort_by_key(|&(j, s)| nearest(t[j], s));
        let (j, s) = items[items.len() / 2];
        let median = nearest(t[j], s);
        let &(m, k) = items
            .iter()
            .filter(|&&(j, s)| {
                t[j].abs_diff(median.saturating_mul(s)) <= 50000.max(s.saturating_mul(500))
            })
            .max_by_key(|item| item.1)
            .unwrap();
        let h = nearest(t[m], k);
        if h >= 50 {
            hubs.push(Hub { h, items })
        }
    }
    for pair in pairs {
        if !hubs.iter().any(|a| {
            pair.items
                .iter()
                .all(|(j, _)| a.items.iter().any(|(i, _)| i == j))
        }) {
            hubs.push(pair)
        }
    }
    hubs
}
fn candidates(t: &[V], hubs: &[Hub]) -> Vec<(V, i32)> {
    let mut h: Vec<_> = hubs
        .iter()
        .map(|x| x.h)
        .chain(t.iter().copied().filter(|&v| v >= 10000).take(24))
        .filter(|&v| v >= 10000)
        .collect();
    h.sort_unstable();
    h.dedup();
    let mut votes = BTreeMap::<V, i32>::new();
    let valid = |u| (100..=100_000_000).contains(&u);
    let mut vote = |x: V, w: i32| {
        if valid(x) {
            *votes.entry(x).or_default() += w
        }
    };
    for (i, &x) in h.iter().enumerate() {
        for k in [1, 2, 3, 4, 5, 6, 8, 9, 10, 12, 16] {
            let u = (x / k).isqrt();
            for v in [u, u + 1] {
                let e = x.abs_diff(k * v * v);
                if e <= 5000.min(v / 5) && (k == 1 || e <= 1000.min(v / 10)) {
                    vote(v, if k == 1 { 10 } else { 2 })
                }
            }
        }
        for &y in h.iter().skip(i + 1) {
            let g = gcd(x, y);
            if valid(g) && valid(x / g) && valid(y / g) {
                vote(g, 6);
                vote(x / g, 4);
                vote(y / g, 4)
            }
            if y > x.saturating_mul(400) {
                continue;
            }
            cf(y, x, 5_000_000, |p, q| {
                if q < 100 || p > 5_000_000 {
                    return;
                }
                let c = nearest(x / q + y / p, 2);
                for r in c.saturating_sub(1)..=c + 1 {
                    if !valid(r) {
                        continue;
                    }
                    let (a, b) = (x.abs_diff(q * r), y.abs_diff(p * r));
                    if a <= 100 && b <= 100 && a + b < r / 50 {
                        vote(r, 5);
                        vote(p, 3);
                        vote(q, 3)
                    }
                }
            })
        }
    }
    let hs = &h[..h.len().min(18)];
    for (i, &x) in hs.iter().enumerate() {
        for (j, &y) in hs.iter().enumerate().skip(i + 1) {
            for (k, &z) in hs.iter().enumerate() {
                if k == i || k == j {
                    continue;
                }
                let prod = x as u128 * y as u128 / z as u128;
                if !(10000..=10_000_000_000_000_000).contains(&prod) {
                    continue;
                }
                let u = (prod as V).isqrt();
                for a in [u, u + 1] {
                    let b = nearest(x, a);
                    let c = nearest(y, a);
                    if !valid(b) || !valid(c) {
                        continue;
                    }
                    let ok = |p: V, q: V, s: V| s.abs_diff(p * q) <= 3000.min(p.min(q) / 10);
                    if ok(a, b, x) && ok(a, c, y) && ok(b, c, z) {
                        vote(a, 8);
                        vote(b, 8);
                        vote(c, 8)
                    }
                }
            }
        }
    }
    for _ in 0..2 {
        let mut seeds: Vec<_> = votes.iter().map(|(&u, &w)| (Reverse(w), u)).collect();
        seeds.sort_unstable();
        let mut more = BTreeMap::new();
        for &(_, u) in seeds.iter().take(50) {
            for &x in &h {
                for k in 1..=4 {
                    let v = nearest(x, k * u);
                    if valid(v) && x.abs_diff(v * k * u) <= 5000.min(u.min(v) / 10) {
                        *more.entry(v).or_insert(0) += 1;
                    }
                }
            }
        }
        for (v, w) in more {
            *votes.entry(v).or_default() += w.min(6);
        }
    }
    let mut v: Vec<_> = votes.into_iter().collect();
    v.sort_unstable_by_key(|&(u, w)| (Reverse(w), u));
    v.truncate(128);
    v
}
#[derive(Debug, Clone, Copy)]
pub struct Link {
    pub a: usize,
    pub b: usize,
    pub q: V,
    pub r: i64,
}
#[derive(Default, Debug, Clone)]
pub struct Recovery {
    pub u: Vec<V>,
    pub links: Vec<Option<Link>>,
    pub hubs: Vec<Hub>,
}
impl Recovery {
    pub fn count(&self) -> usize {
        self.links.iter().flatten().count()
    }
}
fn check(t: V, h: V) -> Option<(V, i64)> {
    if h < 10000 || h > 2 * t {
        return None;
    }
    let q = nearest(t, h);
    if !(1..=50_000_000).contains(&q) {
        return None;
    }
    let r = t as i64 - (q * h) as i64;
    let a = r.unsigned_abs();
    (a.saturating_mul(20000) < h.min(t) && a <= 50000.max(3000 * q)).then_some((q, r))
}
fn assign(t: &[V], u: &[V]) -> Vec<Option<Link>> {
    let mut out = vec![None; t.len()];
    let mut keys = vec![(u32::MAX, u64::MAX); t.len()];
    for (a, &x) in u.iter().enumerate() {
        for (b, &y) in u.iter().enumerate().skip(a) {
            let Some(h) = x.checked_mul(y) else { continue };
            for (i, &z) in t.iter().enumerate() {
                if let Some((q, r)) = check(z, h) {
                    let pre = signed(r, q);
                    let post = r - pre * q as i64;
                    let k = (bits(q), pre.unsigned_abs() + post.unsigned_abs());
                    if k < keys[i] {
                        keys[i] = k;
                        out[i] = Some(Link { a, b, q, r })
                    }
                }
            }
        }
    }
    out
}
fn metric(links: &[Option<Link>]) -> (usize, u64) {
    let mut n = 0;
    let mut penalty = 0.0;
    for l in links.iter().flatten() {
        n += 1;
        let pre = signed(l.r, l.q);
        let post = l.r - pre * l.q as i64;
        penalty += (pre.unsigned_abs() as f64).ln_1p()
            + (post.unsigned_abs() as f64).ln_1p()
            + 0.28 * (l.q as f64).ln();
    }
    (links.len() - n, (penalty * 1e5) as u64)
}
/// Renormalize one coordinate at a time. This avoids spending a common
/// factor twice when both ends of a cross product are initially underscaled.
fn normalize(t: &[V], u: &mut Vec<V>) {
    for _ in 0..3 {
        let mut changed = false;
        for i in 0..u.len() {
            let l = assign(t, u);
            let mut g = 0;
            for x in l.iter().flatten() {
                if x.a == i && x.b == i {
                    g = gcd(g, sqroot(x.q))
                } else if x.a == i || x.b == i {
                    g = gcd(g, x.q)
                }
            }
            if g > 1 && u[i] <= 100_000_000 / g {
                let old = u[i];
                u[i] *= g;
                if metric(&assign(t, u)).0 > metric(&l).0 {
                    u[i] = old
                } else {
                    changed = true
                }
            }
        }
        u.sort_unstable();
        u.dedup();
        for i in (0..u.len()).rev() {
            let old = metric(&assign(t, u));
            let v = u.remove(i);
            if metric(&assign(t, u)).0 > old.0 {
                u.insert(i, v)
            } else {
                changed = true
            }
        }
        if !changed {
            break;
        }
    }
    for _ in 0..2 {
        for i in 0..u.len() {
            let orig = u[i];
            let mut best = (metric(&assign(t, u)), orig);
            for v in (orig - 5).max(100)..=orig + 5 {
                u[i] = v;
                let m = metric(&assign(t, u));
                if m < best.0 {
                    best = (m, v)
                }
            }
            u[i] = best.1;
        }
    }
}
pub fn recover(t: &[V]) -> Recovery {
    assert!(t.len() <= 64);
    let hubs = clusters(t);
    let seeds = candidates(t, &hubs);
    let n = seeds.len();
    let mut mask = vec![0u64; n * n];
    let mut costs = vec![0u32; n * n];
    let mut starts = vec![];
    for (i, &(x, _)) in seeds.iter().enumerate() {
        for j in i..n {
            let h = x * seeds[j].0;
            let mut m = 0;
            let mut penalty = 0;
            for (k, &z) in t.iter().enumerate() {
                if let Some((q, r)) = check(z, h) {
                    m |= 1u64 << k;
                    penalty += bits(q) * 2 + bits(r.unsigned_abs());
                }
            }
            mask[i * n + j] = m;
            mask[j * n + i] = m;
            costs[i * n + j] = penalty;
            costs[j * n + i] = penalty;
        }
    }
    for i in 0..n {
        for j in i..n {
            let e = mask[i * n + j];
            if e == 0 {
                continue;
            }
            let m = e | mask[i * n + i] | mask[j * n + j];
            starts.push((
                Reverse(m.count_ones()),
                costs[i * n + j],
                Reverse(seeds[i].1 + seeds[j].1),
                i,
                j,
                m,
            ))
        }
    }
    starts.sort_unstable();
    let mut best = (t.len(), u64::MAX);
    let mut basis = vec![];
    let mut dedup = std::collections::BTreeSet::new();
    for &(_, _, _, i, j, mut used) in starts.iter().take(24) {
        let mut chosen = vec![i];
        if j != i {
            chosen.push(j)
        }
        while chosen.len() < 6 && (used.count_ones() as usize) < t.len() {
            let mut next = None;
            for k in 0..n {
                if chosen.contains(&k) {
                    continue;
                }
                let mut m = mask[k * n + k];
                let mut c = costs[k * n + k];
                for &a in &chosen {
                    m |= mask[k * n + a];
                    c += costs[k * n + a]
                }
                let gain = (m & !used).count_ones();
                if gain == 0 {
                    continue;
                }
                let key = (Reverse(gain), c, Reverse(seeds[k].1), k, m);
                if next.is_none_or(|old| key < old) {
                    next = Some(key)
                }
            }
            if let Some((_, _, _, k, m)) = next {
                used |= m;
                chosen.push(k)
            } else {
                break;
            }
        }
        if used.count_ones() < 3 || t.len() - used.count_ones() as usize > best.0 + 1 {
            continue;
        }
        let mut u: Vec<_> = chosen.iter().map(|&j| seeds[j].0).collect();
        u.sort_unstable();
        if !dedup.insert(u.clone()) {
            continue;
        }
        normalize(t, &mut u);
        let mut key = metric(&assign(t, &u));
        key.1 += u.len() as V * 250_000;
        if key < best {
            best = key;
            basis = u
        }
    }
    let links = assign(t, &basis);
    Recovery {
        u: basis,
        links,
        hubs,
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn no_square_seed() {
        let [a, b, c] = [163451, 284818, 522040];
        let mut t = [
            a * b + 1,
            a * c - 2,
            b * c + 3,
            13 * a * b + 17,
            19 * a * c + 3,
            37 * b * c - 9,
        ];
        t.sort_unstable();
        let v = recover(&t);
        assert_eq!(v.count(), 6, "{v:?}");
    }
    #[test]
    fn prime_hub() {
        let h = 4_675_865_791;
        let a = clusters(&[2 * h + 11, 3 * h - 2, 101 * h + 7]);
        assert!(a.iter().any(|a| a.items.len() == 3 && a.h == h));
    }
    #[test]
    fn canonical() {
        let a = 123457;
        let b = 893213;
        let mut v = vec![a, b];
        let t = [4 * a * a, 2 * a * b, b * b];
        normalize(&t, &mut v);
        assert_eq!(v, [a * 2, b])
    }
}
/// A product can also be represented by two reciprocally scaled bases.
/// Merge duplicate scales before re-estimating the remaining coordinates.
/// Permit larger pre-perturbations only after seeding the basis.
pub fn consolidate(t: &[V], r: &Recovery) -> Recovery {
    let mut u = r.u.clone();
    if u.is_empty() {
        return r.clone();
    }
    let mut changed = true;
    while changed {
        changed = false;
        'merge: for a in 0..u.len() {
            for b in a + 1..u.len() {
                let d = gcd(u[a], u[b]);
                if d >= 100 && u[a] / d <= 64 && u[b] / d <= 64 {
                    u[a] = d;
                    u.remove(b);
                    changed = true;
                    break 'merge;
                }
            }
        }
    }
    let expanded = |v: &[V]| {
        let mut out = vec![None; t.len()];
        let mut keys = vec![(u32::MAX, u32::MAX); t.len()];
        for (a, &x) in v.iter().enumerate() {
            for (b, &y) in v.iter().enumerate().skip(a) {
                let h = x * y;
                for (i, &z) in t.iter().enumerate() {
                    if h > 2 * z {
                        continue;
                    }
                    let q = nearest(z, h);
                    if q == 0 || q > 50_000_000 {
                        continue;
                    }
                    let rem = z as i64 - (q * h) as i64;
                    let ar = rem.unsigned_abs();
                    if check(z, h).is_none()
                        && (ar > 5000 * q
                            || ar.saturating_mul(100) > h
                            || ar.saturating_mul(10000) > z)
                    {
                        continue;
                    }
                    let a0 = signed(rem, q);
                    let a1 = rem - q as i64 * a0;
                    let k = (bits(q), bits(a0.unsigned_abs()) + bits(a1.unsigned_abs()));
                    if k < keys[i] {
                        keys[i] = k;
                        out[i] = Some(Link { a, b, q, r: rem })
                    }
                }
            }
        }
        out
    };
    for _ in 0..2 {
        for i in 0..u.len() {
            let l = expanded(&u);
            let mut g = 0;
            for a in l.iter().flatten() {
                if a.a == i && a.b == i {
                    g = gcd(g, sqroot(a.q))
                } else if a.a == i || a.b == i {
                    g = gcd(g, a.q)
                }
            }
            if g > 1 && u[i] <= 1_200_000 / g {
                u[i] *= g
            }
        }
        let cost = |l: &[Option<Link>]| {
            let (n, w) = metric(l);
            let big = l.iter().flatten().map(|x| bits(x.q) as u64).sum::<u64>();
            (n, w + big * 90000)
        };
        // One-coordinate scale changes, including submultiples.
        for i in 0..u.len() {
            let mut best = (cost(&expanded(&u)), u[i]);
            let u0 = u[i];
            for k in 2..=16 {
                for v in [if u0 % k == 0 { u0 / k } else { 0 }, u0 * k] {
                    if !(100..=1_200_000).contains(&v) {
                        continue;
                    }
                    u[i] = v;
                    let key = cost(&expanded(&u));
                    if key < best.0 {
                        best = (key, v)
                    }
                }
            }
            u[i] = best.1;
        }
    }
    u.sort_unstable();
    u.dedup();
    for i in (0..u.len()).rev() {
        let n = metric(&expanded(&u)).0;
        let x = u.remove(i);
        if metric(&expanded(&u)).0 > n {
            u.insert(i, x)
        }
    }
    let links = expanded(&u);
    Recovery {
        u,
        links,
        hubs: r.hubs.clone(),
    }
}
