use crate::{
    Random,
    dag::{Dag, Expr},
};
use referee::{Coverage, MAX_OPS, Op::*, Program, Puzzle};
use std::collections::BTreeMap;

/// Enumerate exact inverse edges x op k = t and k op x = t. Never use
/// floating-point rounding to decide divisibility or intermediate legality.
#[inline]
pub(crate) fn inverse(t: u64, k: u64, limit: u64) -> impl Iterator<Item = (u64, Expr)> {
    let mut a = [(0, Expr(Add, 0, 0)); 5];
    if t > k {
        a[0] = (t - k, Expr(Add, t - k, k))
    }
    if t + k <= limit {
        a[1] = (t + k, Expr(Sub, t + k, k))
    }
    if k > t {
        a[2] = (k - t, Expr(Sub, k, k - t))
    }
    if k > 1 && t.is_multiple_of(k) {
        a[3] = (t / k, Expr(Mul, t / k, k))
    }
    if k > 1 && k <= limit / t {
        a[4] = (t * k, Expr(Div, t * k, k))
    }
    // k / x is also legal. For k >= t it may coexist with x / k.
    let last = if k >= t && k.is_multiple_of(t) {
        Some((k / t, Expr(Div, k, k / t)))
    } else {
        None
    };
    a.into_iter()
        .filter(move |(x, _)| *x != 0 && *x != t)
        .chain(last.filter(move |(x, _)| *x != t))
}

pub(crate) fn direct(d: &Dag<'_>, t: u64) -> Option<Expr> {
    for k in d.values().rev() {
        for (x, e) in inverse(t, k, d.p.value_limit) {
            if d.has(x) {
                return Some(e);
            }
        }
        if t == 1 {
            return Some(Expr(Div, k, k));
        }
    }
    None
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b)
    }
    a
}

fn small(d: &mut Dag<'_>, t: u64) -> Option<u64> {
    if d.has(t) {
        return Some(t);
    }
    if let Some(e) = direct(d, t) {
        return d.push(e);
    }
    if t == 1 {
        return d.one();
    }
    let a = small(d, t / 2)?;
    let b = small(d, t - a)?;
    d.push(Expr(Add, a, b))
}

/// Reusable mixed-radix construction. Each recursive quotient strictly shrinks.
/// A balanced digit is permitted only when the rounded-up product fits the cap.
pub(crate) fn build(d: &mut Dag<'_>, t: u64, base: u64) -> Option<u64> {
    if d.has(t) {
        return Some(t);
    }
    if t <= base {
        return small(d, t);
    }
    if let Some(e) = direct(d, t) {
        return d.push(e);
    }
    let sq = t.isqrt();
    if sq * sq == t {
        build(d, sq, base)?;
        return d.push(Expr(Mul, sq, sq));
    }
    let mut best = (u64::MAX, 0, 0, 0);
    // Compare an ordinary radix digit with factors and nearby smooth products.
    for b in [
        base, 2, 3, 5, 7, 10, 11, 13, 16, 19, 23, 25, 27, 31, 32, 49, 64, 81, 100, 125, 128, 256,
        1000, 1024,
    ] {
        if b >= t || (b > base && !d.has(b)) {
            continue;
        }
        let rem = t % b;
        let up = rem > b / 2 && t + (b - rem) <= d.p.value_limit;
        let q = t / b + u64::from(up);
        let c = if up { b - rem } else { rem };
        if b != base && c != 0 && !d.has(c) && !d.has(q) {
            continue;
        }
        let cost = if d.has(q) {
            0
        } else {
            (q.ilog2() as u64 + 1) * 42
        } + if c == 0 {
            0
        } else if d.has(c) {
            85
        } else {
            120
        } + if b == base || d.has(b) { 0 } else { 65 };
        if cost < best.0 {
            best = (cost, q, b, c)
        }
    }
    let (_, q, b, c) = best;
    if q == 0 {
        return None;
    }
    build(d, q, base)?;
    small(d, b)?;
    let prod = d.push(Expr(Mul, q, b))?;
    if c == 0 {
        return Some(prod);
    }
    small(d, c)?;
    d.push(Expr(if prod < t { Add } else { Sub }, prod, c))
}

fn patterns(d: &mut Dag<'_>, base: u64, seed: u64) -> Option<()> {
    let mut weights = BTreeMap::<u64, usize>::new();
    for (i, &x) in d.p.targets.iter().enumerate() {
        for &y in d.p.targets.iter().skip(i + 1).take(48) {
            for k in [gcd(x, y), y - x] {
                if k > 1 {
                    *weights.entry(k).or_default() += 1
                }
            }
        }
    }
    let mut weights = weights
        .into_iter()
        .filter(|(_, count)| *count >= 2)
        .collect::<Vec<_>>();
    weights.sort_by_key(|&(k, n)| std::cmp::Reverse((n, k.ilog2())));
    for (v, _) in weights.into_iter().take(2 + seed as usize % 4) {
        build(d, v, base)?;
    }
    Some(())
}

fn choose_split(d: &Dag<'_>, t: u64) -> Option<(u64, Expr)> {
    let mut winner = None;
    let mut score = t.ilog2();
    for k in d.values() {
        for (v, e) in inverse(t, k, d.p.value_limit) {
            if v >= t || v == 0 {
                continue;
            }
            // Multiplication by a shared factor, or +/- a recent target.
            let bits = v.ilog2();
            if bits + 2 < score {
                score = bits;
                winner = Some((v, e))
            }
        }
    }
    winner
}

/// Try to reuse an existing scale and a known signed digit. A large
/// divisor wins only if the residual is cheap. Cache pressure is limited by
/// using the same modest library for all targets in this pass.
fn adaptive(d: &mut Dag<'_>, t: u64, base: u64) -> Option<u64> {
    if d.has(t) {
        return Some(t);
    }
    if let Some(e) = direct(d, t) {
        return d.push(e);
    }
    if t < 256 {
        return build(d, t, base);
    }
    let mut best = None;
    let mut best_cost = t.ilog2() * 32;
    for b in d.values() {
        if b < 3 || b >= t {
            continue;
        }
        let rem = t % b;
        for (c, q, op) in [(rem, t / b, Add), (b - rem, t / b + 1, Sub)] {
            if op == Sub && (rem == 0 || t + c > d.p.value_limit) {
                continue;
            }
            if c != 0 && !d.has(c) {
                continue;
            }
            let cost =
                if d.has(q) { 0 } else { (q.ilog2() + 1) * 32 } + if c == 0 { 80 } else { 170 };
            if cost < best_cost {
                best_cost = cost;
                best = Some((q, b, c, op))
            }
        }
    }
    if let Some((q, b, c, op)) = best {
        adaptive(d, q, base)?;
        let prod = d.push(Expr(Mul, q, b))?;
        return if c == 0 {
            Some(prod)
        } else {
            d.push(Expr(op, prod, c))
        };
    }
    build(d, t, base)
}

fn library(d: &mut Dag<'_>, seed: u64) -> Option<()> {
    let mut rng = Random(seed);
    let mut radices = [
        16, 25, 32, 49, 64, 81, 100, 121, 125, 128, 144, 169, 196, 225, 243, 256, 343, 512, 625,
        729, 1000, 1024, 1331, 1728, 4096,
    ];
    rng.shuffle(&mut radices);
    for v in 1..=10 + rng.draw() % 6 {
        if v <= d.p.value_limit {
            small(d, v)?;
        }
    }
    for &v in &radices[..12] {
        if v <= d.p.value_limit {
            build(d, v, 12)?;
        }
    }
    Some(())
}

/// Reuse an earlier target x when m*t = n*x +/- c for small m,n,c.
/// All legal intermediates are checked before committing to this branch.
fn affine(d: &mut Dag<'_>, t: u64, base: u64) -> Option<bool> {
    if t < 100_000 {
        return Some(false);
    }
    let mut best = None;
    let mut cost = t.ilog2();
    for &x in &d.p.targets {
        if !d.has(x) || x < 1000 {
            continue;
        }
        for m in 1..=12 {
            let Some(scaled) = t.checked_mul(m).filter(|&v| v <= d.p.value_limit) else {
                break;
            };
            let n = (scaled + x / 2) / x;
            if n == 0 || n > 32 || n == m || gcd(n, m) > 1 {
                continue;
            }
            let Some(product) = n.checked_mul(x).filter(|&v| v <= d.p.value_limit) else {
                continue;
            };
            let diff = product.abs_diff(scaled);
            let weight = if diff == 0 || d.has(diff) {
                0
            } else {
                diff.ilog2() + 1
            } + if d.has(m) || m == 1 { 0 } else { 3 }
                + if d.has(n) || n == 1 { 0 } else { 3 };
            if weight + 9 < cost {
                cost = weight + 9;
                best = Some((x, m, n, scaled, diff));
            }
        }
    }
    let Some((x, m, n, scaled, diff)) = best else {
        return Some(false);
    };
    let prod = if n == 1 {
        x
    } else {
        small(d, n)?;
        d.push(Expr(Mul, x, n))?
    };
    if diff != 0 {
        build(d, diff, base)?;
        d.push(Expr(if prod < scaled { Add } else { Sub }, prod, diff))?;
    }
    if m != 1 {
        small(d, m)?;
        d.push(Expr(Div, scaled, m))?;
    }
    Some(true)
}

pub(crate) fn ordered(p: &Puzzle, seed: u64) -> Vec<u64> {
    let mut order = p.targets.clone();
    match seed % 5 {
        1 => order.reverse(),
        2 | 3 => Random(seed).shuffle(&mut order),
        _ => (),
    }
    order
}

pub fn multi_target_chain(p: &Puzzle, mode: Coverage, seed: u64) -> Option<Program> {
    p.check().ok()?;
    if p.lower_bound(mode) > MAX_OPS {
        return None;
    }
    let mut d = Dag::new(p, mode);
    let bases = [
        16, 10, 32, 8, 7, 12, 25, 27, 31, 19, 24, 36, 64, 17, 11, 20, 13, 9, 5, 23, 6, 3,
    ];
    let base = bases[seed as usize % bases.len()];
    let order = ordered(p, seed);
    if seed % 4 != 3 {
        patterns(&mut d, base, seed)?
    }
    let use_library = seed % 3 == 2 && p.targets.len() >= 4 && p.value_limit > 1_000_000;
    if use_library {
        library(&mut d, seed)?
    }
    // Close all one-step targets before committing to another expensive branch.
    for (index, &t) in order.iter().enumerate() {
        if d.has(t) {
            continue;
        }
        for &goal in &order[index..] {
            if !d.has(goal)
                && let Some(e) = direct(&d, goal)
            {
                d.push(e)?;
            }
        }
        if d.has(t) {
            continue;
        }
        if seed % 3 != 1 && affine(&mut d, t, base)? {
            continue;
        }
        if let Some((v, e)) = choose_split(&d, t) {
            if use_library {
                adaptive(&mut d, v, base)?;
            } else {
                build(&mut d, v, base)?;
            }
            d.push(e)?;
        } else if use_library {
            adaptive(&mut d, t, base)?;
        } else {
            build(&mut d, t, base)?;
        }
    }
    d.complete_writes()?;
    d.schedule()
}
