//! Shared integer products and small linear identities in calculator targets.
use crate::{dag::*, relations::*};
use num_bigint::BigInt as Z;
use num_traits::{Signed, ToPrimitive, Zero};
use referee::{Op::*, Puzzle};
use std::array;
type Row = [Z; 4];
fn dot(a: &Row, b: &Row) -> Z {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
fn subtract(b: &mut [Row; 3], i: usize, j: usize, n: Z, d: Z) {
    let k = if n.is_negative() {
        -((-n + (&d >> 1usize)) / d)
    } else {
        (n + (&d >> 1usize)) / d
    };
    if !k.is_zero() {
        for a in 0..4 {
            let z = &k * &b[j][a];
            b[i][a] -= z;
        }
    }
}
// Exact three-row LLL with delta=3/4, using Gram minors throughout.
fn triples(t: [u64; 3], scale: u64) -> Vec<[i128; 4]> {
    let mut b: [Row; 3] = array::from_fn(|i| {
        array::from_fn(|j| {
            Z::from(if j == 3 {
                t[i]
            } else if i == j {
                scale
            } else {
                0
            })
        })
    });
    let mut k = 1;
    while k < 3 {
        let d = dot(&b[0], &b[0]);
        if k == 2 {
            let ab = dot(&b[0], &b[1]);
            let num = &d * dot(&b[1], &b[2]) - &ab * dot(&b[0], &b[2]);
            let den = &d * dot(&b[1], &b[1]) - &ab * &ab;
            subtract(&mut b, 2, 1, num, den);
        }
        let num = dot(&b[k], &b[0]);
        subtract(&mut b, k, 0, num, d.clone());
        let norm = |i: usize| -> Z {
            if k == 1 {
                dot(&b[i], &b[i])
            } else {
                let z = dot(&b[0], &b[i]);
                &d * dot(&b[i], &b[i]) - &z * &z
            }
        };
        if norm(k) * 4 < norm(k - 1) * 3 {
            b.swap(k, k - 1);
            k = 1;
        } else {
            k += 1
        }
    }
    b.into_iter()
        .filter_map(|r| {
            let mut v = [0; 4];
            for i in 0..4 {
                v[i] = r[i].to_i128()?;
                if i != 3 {
                    v[i] /= scale as i128;
                }
            }
            Some(v)
        })
        .collect()
}
fn identity(h: &Helpers, t: [u64; 3], c: [i128; 4], k: usize) -> Option<Plan> {
    let s = c[k].signum();
    if s == 0 {
        return None;
    }
    let den = c[k].unsigned_abs() as u64;
    if den > h.limit / t[k] {
        return None;
    }
    let mut terms = vec![];
    let mut q = Vec::new();
    for j in 0..3 {
        if k == j || c[j] == 0 {
            continue;
        }
        let a = c[j].unsigned_abs() as u64;
        let x = h.mul(&mut q, t[j], a)?;
        terms.push(-(x as i128) * s * c[j].signum());
    }
    if terms.len() != 2 {
        return None;
    }
    let z = terms[0] + terms[1];
    if z <= 0 || z > h.limit as i128 {
        return None;
    }
    if terms[1] > terms[0] {
        terms.swap(0, 1)
    }
    q.push(E::new(
        terms[0] as u64,
        if terms[1] < 0 { Sub } else { Add },
        terms[1].unsigned_abs() as u64,
    ));
    let end = den * t[k];
    if end as i128 - z != s * c[3] {
        return None;
    }
    h.adjust(&mut q, z as u64, end)?;
    h.divide(&mut q, end, den)?;
    Some(q)
}
fn construct_parent(h: &Helpers, a: u64) -> Option<Plan> {
    if let Some(q) = h.build(a, 2) {
        return Some(q);
    }
    let mut best = None;
    let mut cap = 6;
    for (i, &k) in h.g.val.iter().enumerate() {
        if h.ban[i] || k <= 1 || k > a {
            continue;
        }
        for v in [a / k, a / k + 1] {
            if k * v > h.limit {
                continue;
            }
            let Some(mut q) = h.build(v, 1) else { continue };
            q.push(E::new(v, Mul, k));
            if h.adjust(&mut q, k * v, a).is_some() && q.len() < cap {
                cap = q.len();
                best = Some(q);
            }
        }
    }
    best
}
fn sibling(h: &Helpers, a: u64, t: u64, cap: usize) -> Option<Plan> {
    let mut best = None;
    let mut stop = cap;
    for u in [t / a, t / a + 1] {
        if u == 0 || u > h.limit / a {
            continue;
        }
        let mut q = vec![];
        if let Some(x) = h.mul(&mut q, a, u)
            && q.len() < stop
            && h.adjust(&mut q, x, t).is_some()
            && q.len() < stop
        {
            stop = q.len();
            best = Some(q);
        }
    }
    best
}
pub fn shared(p: &Puzzle, warm: &Plan, h: &Helpers) -> (Plan, usize, usize) {
    let ts = &p.targets;
    let n = ts.len();
    assert!(n <= 32);
    let mut fixes = vec![];
    let mut parents: Map<u32> = Map::default();
    let mut squares = Set::default();
    let mut sets = vec![];
    let mut offsets: Vec<_> = h.g.val.iter().copied().filter(|&x| x <= 20000).collect();
    offsets.sort_unstable();
    offsets.truncate(56);
    offsets.push(0);
    for (i, &x) in ts.iter().enumerate() {
        let bit = 1u32 << i;
        let s = x.isqrt();
        for a in [s, s + 1] {
            if a > 1 && (a * a).abs_diff(x) <= 200000 {
                squares.insert(a);
                *parents.entry(a).or_default() |= bit;
            }
        }
        for &k in offsets.iter().filter(|&&k| k > 1 && k < x / 64) {
            let a = (x + k / 2) / k;
            *parents.entry(a).or_default() |= bit;
        }
        for j in i + 1..n {
            let y = ts[j];
            let both = bit | (1u32 << j);
            let d = gcd(x, y);
            if d >= 128 {
                *parents.entry(d).or_default() |= both;
            }
            convergents(x, y, |u, v, r| {
                if u > 1_000_000 || v > 1_000_000 || x / v < 128 {
                    return false;
                }
                if r.unsigned_abs() > ((u + v) as u128) * 20000 {
                    return true;
                }
                for (value, k) in [(x, v), (y, u)] {
                    let a = (value + k / 2) / k;
                    *parents.entry(a).or_default() |= both;
                    if k > 1 {
                        for &e in &offsets {
                            for w in [value.saturating_sub(e), value + e] {
                                if w % k == 0 && w / k >= 128 {
                                    *parents.entry(w / k).or_default() |= both;
                                }
                            }
                        }
                    }
                }
                true
            });
            for k in j + 1..n {
                let z = ts[k];
                let diff = gcd(z - y, y - x);
                if diff >= 128 {
                    *parents.entry(diff).or_default() |= both | (1u32 << k);
                }
                let rank = (x + y).abs_diff(z).min((z - y) % x).min((z + y) % x);
                sets.push((rank, i, j, k));
            }
        }
    }
    sets.sort_unstable();
    let mut num = 0;
    for &(_, i, j, k) in sets.iter().take(18) {
        let t = [ts[i], ts[j], ts[k]];
        let scale = (t[0] / 10_000_000).clamp(1, 1000000);
        num += 1;
        for c in triples(t, scale) {
            if c[..3].contains(&0) {
                continue;
            }
            for (l, id) in [i, j, k].into_iter().enumerate() {
                if h.costs[id] < 3 {
                    continue;
                }
                if let Some(q) = identity(h, t, c, l)
                    && q.len() < h.costs[id]
                {
                    fixes.push(((h.costs[id] - q.len()) as isize, q));
                }
            }
        }
    }
    let mut ranked: Vec<_> = parents
        .into_iter()
        .filter(|&(a, mask)| {
            a > 1 && !ts.contains(&a) && (mask.count_ones() > 1 || squares.contains(&a))
        })
        .collect();
    ranked.sort_unstable_by_key(|&(a, mask)| {
        (
            !squares.contains(&a),
            std::cmp::Reverse(mask.count_ones()),
            !h.g.id.contains_key(&a),
            std::cmp::Reverse(a),
        )
    });
    let mut fit = 0;
    for &(a, mask) in ranked.iter().take(48) {
        let Some(base) = construct_parent(h, a) else {
            continue;
        };
        let mut block = base.clone();
        let mut saved = 0;
        for (i, &x) in ts.iter().enumerate() {
            if mask >> i & 1 == 0 && !squares.contains(&a) {
                continue;
            }
            if h.costs[i] < 2 {
                continue;
            }
            let q = if squares.contains(&a) && a * a <= p.value_limit && x.abs_diff(a * a) <= 200000
            {
                let mut q = vec![E::new(a, Mul, a)];
                if h.adjust(&mut q, a * a, x).is_none() {
                    continue;
                }
                q
            } else if let Some(q) = sibling(h, a, x, h.costs[i]) {
                q
            } else {
                continue;
            };
            if q.len() >= h.costs[i] {
                continue;
            }
            let diff = h.costs[i] - q.len();
            if diff > base.len() {
                let mut z = base.clone();
                z.extend_from_slice(&q);
                fixes.push(((diff - base.len()) as isize, z));
            }
            block.extend(q);
            saved += diff;
        }
        if saved > base.len() {
            fit += 1;
            fixes.push(((saved - base.len()) as isize, block));
        }
    }
    let mut d = warm.clone();
    apply_best(p, &mut d, fixes);
    (d, num, fit)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn lll_is_integral() {
        for t in [
            [11111, 22222, 33334],
            [535614856379827, 669885193564743, 748280625743698],
            [999999999999999000, 999999999999999999, 1000000000000000000],
        ] {
            let r = triples(t, 7);
            assert_eq!(r.len(), 3);
            for c in &r {
                assert_eq!(c[3], (0..3).map(|i| c[i] * t[i] as i128).sum::<i128>());
            }
            let det = (0..3)
                .map(|i| {
                    r[0][i]
                        * (r[1][(i + 1) % 3] * r[2][(i + 2) % 3]
                            - r[1][(i + 2) % 3] * r[2][(i + 1) % 3])
                })
                .sum::<i128>();
            assert_eq!(det.abs(), 1);
        }
    }
}

// Overlapping products can be visible even when none of the factors is
// present in the starting registers. Squares give an anchor, as do triangles
// xy, xz, yz. Rank hypotheses by the number and relative size of corrections.
pub fn product_groups(p: &Puzzle, warm: &Plan, h: &Helpers) -> (Plan, usize) {
    let t = &p.targets;
    if t.len() < 6 || t[0] * 10 >= *t.last().unwrap() {
        return (warm.clone(), 0);
    }
    let n = t.len().min(14);
    let mut seeds = Set::default();
    for (i, &x) in t[..n].iter().enumerate() {
        let r = x.isqrt();
        seeds.insert(r);
        seeds.insert(r + 1);
        for &y in &t[i + 1..n] {
            if y / x > 80 {
                break;
            }
            for &z in &t[..n] {
                if z == x || z == y || z / x > 80 || x / z > 80 {
                    continue;
                }
                let a = (x as u128 * y as u128 / z as u128).isqrt() as u64;
                seeds.insert(a);
                seeds.insert(a + 1);
            }
        }
    }
    let mut ranked = vec![];
    for a in seeds {
        if !(800..=1_000_000_000).contains(&a) {
            continue;
        }
        let mut b = vec![a];
        let mut score = 0;
        for &x in &t[..n] {
            let z = (x + a / 2) / a;
            if z < a / 16 || z > 16 * a {
                continue;
            }
            let e = x.abs_diff(z * a);
            if e <= a.min(z) / 12 {
                score += 1 + (e <= a / 80) as usize + (z == a) as usize;
                if !b.contains(&z) {
                    b.push(z)
                }
            }
        }
        if score < 4 || b.len() < 3 {
            continue;
        }
        let mut edges = vec![];
        for (i, &x) in t.iter().enumerate() {
            let mut best = None;
            for (j, &u) in b.iter().enumerate() {
                for &v in &b[..=j] {
                    if u > p.value_limit / v {
                        continue;
                    }
                    let delta = (u * v).abs_diff(x);
                    if delta > u.min(v) / 12 {
                        continue;
                    }
                    best = Some(
                        best.map_or((delta, u, v), |old: (u64, u64, u64)| old.min((delta, u, v))),
                    );
                }
            }
            if let Some((e, u, v)) = best {
                if u != a && v != a {
                    score += 2 + usize::from(e <= a / 80);
                }
                edges.push((i, u, v));
            }
        }
        if edges.len() >= 3 {
            ranked.push((std::cmp::Reverse(score), a, edges))
        }
    }
    ranked.sort_unstable();
    let mut d = warm.clone();
    let mut attempt = 0;
    for (_, _, edges) in ranked.iter().take(4) {
        let mut required = vec![];
        for &(i, a, b) in edges {
            required.push(a);
            required.push(b);
            let e = (a * b).abs_diff(t[i]);
            if e != 0 {
                required.push(e)
            }
        }
        required.sort_unstable();
        required.dedup();
        let mut parts: Map<Plan> = Map::default();
        for x in required {
            let q = if let Some(z) = h.build(x, 2) {
                Some(z)
            } else if let Some(z) = h.atlas.three(x, &h.g.val, &h.ban, p.value_limit, false) {
                Some(z)
            } else {
                construct_parent(h, x)
            };
            if let Some(z) = q {
                parts.insert(x, z);
            }
        }
        let mut blocks = vec![];
        for &(i, a, b) in edges {
            let x = t[i];
            let e = (a * b).abs_diff(x);
            let mut q = Vec::new();
            if !parts.contains_key(&a)
                || !parts.contains_key(&b)
                || e > 0 && !parts.contains_key(&e)
            {
                continue;
            }
            for v in [a, b, e] {
                if v > 0 {
                    for &z in &parts[&v] {
                        if !q.contains(&z) {
                            q.push(z)
                        }
                    }
                }
            }
            q.push(E::new(a, Mul, b));
            if e > 0 {
                q.push(E::adjust(a * b, x))
            }
            blocks.push(q);
        }
        if blocks.is_empty() {
            continue;
        }
        attempt += 1;
        let mut z: Plan = blocks.iter().flatten().copied().collect();
        if let Some(q) = patch(p, &d, &z)
            && q.len() < d.len()
        {
            d = q
        }
        // Select a subset when the joint construction needs expensive outliers.
        for (j, b) in blocks.iter().enumerate() {
            if let Some(q) = patch(p, &d, b)
                && q.len() < d.len()
            {
                d = q
            }
            for c in &blocks[..j] {
                z.clear();
                z.extend_from_slice(b);
                z.extend_from_slice(c);
                if let Some(q) = patch(p, &d, &z)
                    && q.len() < d.len()
                {
                    d = q
                }
            }
        }
    }
    (d, attempt)
}
