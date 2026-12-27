//! Build the structured half first. Price legal instructions on values,
//! and share both exact hub multiples and perturbed targets between plans.
use crate::{dag::Graph, data::*, egraph, factor, lns::Counts, pool::*, repair, theorem::*};
use std::cmp::Reverse;
#[derive(Clone, Copy, Debug)]
struct Plan {
    base: V,
    d0: i64,
    f1: V,
    d1: i64,
    f2: V,
    d2: i64,
    cost: i32,
}
fn cost(b: &Builder, x: V) -> i32 {
    if x == 0 {
        return 0;
    }
    if b.have.contains(&x) {
        return 100;
    }
    if b.b.one.contains_key(&x) {
        return 200;
    }
    let discount = b.wanted.get(&x).copied().unwrap_or(0).min(5) * 12;
    (225 + bits(x) as i32 * 16 - discount).max(240)
}
fn fcost(b: &Builder, f: V) -> i32 {
    if f == 1 { 0 } else { cost(b, f) }
}
fn legal(base: V, d0: i64, f1: V, d1: i64, f2: V, l: V) -> bool {
    let Some(a) = adjust(base, d0, l) else {
        return false;
    };
    let Some(m) = a.checked_mul(f1).filter(|&x| x <= l) else {
        return false;
    };
    let Some(y) = adjust(m, d1, l) else {
        return false;
    };
    y.checked_mul(f2).is_some_and(|x| x <= l)
}
fn chain(b: &Builder, t: V, base: V, f: V, best: &mut Option<Plan>) {
    let rem = t as i64 - (base * f) as i64;
    let mut ceiling = best.map_or(1_000_000, |p| p.cost);
    if f == 1 {
        let c = cost(b, rem.unsigned_abs());
        if c < ceiling {
            *best = Some(Plan {
                base,
                d0: 0,
                f1: 1,
                d1: rem,
                f2: 1,
                d2: 0,
                cost: c,
            })
        }
        return;
    }
    let mut fs = factor::divisors(f, f - 1);
    fs.sort_unstable_by_key(|&d| (fcost(b, d) + fcost(b, f / d), Reverse(d)));
    for f2 in fs {
        let f1 = f / f2;
        let mut fixed = fcost(b, f1) + fcost(b, f2);
        if f1 == f2 {
            fixed = fcost(b, f1) + 100
        }
        if fixed >= ceiling {
            continue;
        }
        let mut mid = |r: i64, d2: i64| {
            let partial = fixed + cost(b, d2.unsigned_abs());
            if partial >= ceiling || (r != 0 && partial + 100 >= ceiling) {
                return;
            }
            let mut here = ceiling;
            let mut test = |d0: i64| {
                let d1 = r - d0 * f1 as i64;
                let c0 = cost(b, d0.unsigned_abs());
                if partial + c0 >= here {
                    return;
                }
                let c1 = if d0 != 0 && d0.unsigned_abs() == d1.unsigned_abs() {
                    100
                } else {
                    cost(b, d1.unsigned_abs())
                };
                let c = partial + c0 + c1;
                if c >= here || !legal(base, d0, f1, d1, f2, b.limit) {
                    return;
                }
                here = c;
                *best = Some(Plan {
                    base,
                    d0,
                    f1,
                    d1,
                    f2,
                    d2,
                    cost: c,
                });
            };
            test(0);
            let q = signed(r, f1);
            test(q);
            // Both signs of each live value, in both positions. Solving
            // backwards for d0 includes P1 shifts with a live d1.
            if r != 0 {
                for &x in &b.b.live {
                    for d in [x as i64, -(x as i64)] {
                        test(d);
                        if (r - d) % f1 as i64 == 0 {
                            test((r - d) / f1 as i64)
                        }
                    }
                }
                // P1/P1 or P1/exact. A split with a zero end was already tested.
                if partial + 400 < ceiling && f2 == 1 {
                    for &x in &b.b.val {
                        if x > 16_777_216 {
                            continue;
                        }
                        for d in [x as i64, -(x as i64)] {
                            let y = (r - f1 as i64 * d).unsigned_abs();
                            if b.b.one.contains_key(&y) {
                                test(d)
                            }
                        }
                    }
                }
            }
            ceiling = here;
        };
        if f2 == 1 {
            mid(rem, 0)
        } else {
            let q = signed(rem, f2);
            mid(q, rem - q * f2 as i64);
            mid(0, rem);
            for &x in &b.b.live {
                for d in [x as i64, -(x as i64)] {
                    if (rem - d) % f2 as i64 == 0 {
                        mid((rem - d) / f2 as i64, d)
                    }
                }
            }
            // Also allow a one-op end perturbation when the inner
            // displacement is itself already materialized.
            for &x in &b.b.live {
                for a in [x as i64, -(x as i64)] {
                    let d = rem - f2 as i64 * a;
                    if b.b.one.contains_key(&d.unsigned_abs()) {
                        mid(a, d)
                    }
                }
            }
        }
    }
}
fn run_plan(b: &mut Builder, p: Plan, t: V) {
    let mut x = p.base;
    for (f, d) in [(1, p.d0), (p.f1, p.d1), (p.f2, p.d2)] {
        if f > 1 {
            b.materialize(f);
            b.put(mul(x, f));
            x *= f
        }
        if d != 0 {
            b.materialize(d.unsigned_abs());
            let z = shift(x, d);
            b.put(z);
            x = z.z
        }
    }
    assert_eq!(x, t)
}
fn from_existing(b: &Builder, t: V, h: V) -> Option<Plan> {
    let mut best = None;
    if h >= 100 && h <= 2 * t {
        let q = nearest(t, h);
        if q > 0 && q <= 50_000_000 {
            chain(b, t, h, q, &mut best)
        }
    }
    for e in b.ops.iter().rev() {
        let x = e.z;
        if x == h || x < 10000 || x > 2 * t {
            continue;
        }
        let q = nearest(t, x);
        if !(1..=50_000_000).contains(&q) {
            continue;
        }
        let r = t.abs_diff(q * x);
        if r > 50_000.max(6000 * q) || r.saturating_mul(1000) > t {
            continue;
        }
        if q > 1 && r > 50000 && r.saturating_mul(50) > x {
            continue;
        }
        if q > 1 && best.is_some_and(|p| p.cost <= 100) {
            continue;
        }
        chain(b, t, x, q, &mut best);
    }
    best
}
fn prepare(b: &mut Builder, p: &Puzzle, r: &Recovery, style: usize) {
    let mut freq = Map::<i32>::default();
    for x in r.links.iter().flatten() {
        if x.q > 1 {
            let mut fs = factor::factors(x.q);
            fs.dedup();
            for v in fs {
                *freq.entry(v).or_default() += 1
            }
            *freq.entry(x.q).or_default() += 1;
        }
        let a = signed(x.r, x.q);
        for v in [
            x.r.unsigned_abs(),
            a.unsigned_abs(),
            (x.r - a * x.q as i64).unsigned_abs(),
        ] {
            if v > 0 {
                *b.wanted.entry(v).or_default() += 1
            }
        }
    }
    for (&x, &n) in &freq {
        *b.wanted.entry(x).or_default() += n
    }
    let mut helpers: Vec<_> = freq
        .keys()
        .copied()
        .filter(|x| freq[x] >= 2 && *x <= 50000 && *x <= p.l)
        .collect();
    if style % 3 == 1 {
        helpers.extend(
            b.wanted
                .iter()
                .filter(|&(v, c)| *c >= 3 && *v <= 4096)
                .map(|(&v, _)| v),
        );
    }
    helpers.sort_unstable();
    helpers.dedup();
    if style % 3 != 2 {
        b.materialize(1);
        b.materialize(2)
    }
    let mut u = r.u.clone();
    if style % 3 == 1 {
        u.reverse()
    }
    if style % 3 == 2 {
        helpers.retain(|v| freq.get(v).copied().unwrap_or(0) >= 3);
        u.sort_by_key(|&x| mix(x ^ style as u64));
    }
    for &m in helpers.iter().take(18) {
        b.materialize(m)
    }
    for v in u {
        if v <= b.limit {
            b.materialize(v)
        }
    }
}
/// CF hubs are also tried without a product decomposition, including
/// the prime-hub case. Filter weak, high-error, two-member links.
fn unstructured(b: &mut Builder, p: &Puzzle, r: &Recovery, style: usize) {
    let mut group = r.hubs.clone();
    group.sort_by_key(|h| h.h);
    for a in &group {
        if a.h < 50 || a.h > b.limit {
            continue;
        }
        let mut items: Vec<_> = a
            .items
            .iter()
            .copied()
            .filter(|&(j, s)| {
                let t = p.t[j];
                !b.have.contains(&t)
                    && s <= 50_000_000
                    && t.abs_diff(a.h.saturating_mul(s)) <= 50000.max(500 * s)
            })
            .collect();
        if items.len() < 2 {
            continue;
        }
        items.sort_by_key(|x| x.1);
        let mut h = a.h;
        if style % 2 == 1 {
            let w = |z: V| {
                items
                    .iter()
                    .map(|&(i, s)| {
                        let er = p.t[i].abs_diff(z.saturating_mul(s));
                        if er == 0 { 0 } else { cost(b, er) }
                    })
                    .sum::<i32>()
            };
            h = (h.saturating_sub(5).max(1)..=(h + 5).min(p.l))
                .min_by_key(|&z| w(z))
                .unwrap()
        }
        if !b.have.contains(&h) {
            if let Some(q) = from_existing(b, h, 0).filter(|x| x.cost < 600) {
                run_plan(b, q, h)
            } else {
                b.materialize(h)
            }
        }
        for (i, _) in items {
            let t = p.t[i];
            if b.have.contains(&t) {
                continue;
            }
            if let Some(q) = from_existing(b, t, h) {
                run_plan(b, q, t)
            }
        }
    }
}
pub fn structured(p: &Puzzle, r: &Recovery, style: usize) -> Builder {
    extend_structured(Builder::new(p), p, r, style)
}
fn extend_structured(mut b: Builder, p: &Puzzle, r: &Recovery, style: usize) -> Builder {
    prepare(&mut b, p, r, style);
    let mut todo: Vec<_> = r
        .links
        .iter()
        .enumerate()
        .filter_map(|(i, a)| a.map(|l| (i, l)))
        .collect();
    match style % 4 {
        0 => todo.sort_by_key(|&(_, l)| (l.a, l.b, l.q, l.r)),
        1 => todo.sort_by_key(|&(_, l)| (l.q, l.r.unsigned_abs())),
        2 => todo.sort_by_key(|&(_, l)| (mix((l.a * 8 + l.b) as V + style as V), l.q)),
        _ => {}
    }
    for (i, l) in todo {
        let t = p.t[i];
        if b.have.contains(&t) {
            continue;
        }
        let (x, y) = (r.u[l.a], r.u[l.b]);
        let h = x * y;
        if h <= p.l && b.have.contains(&x) && b.have.contains(&y) {
            b.put(mul(x, y))
        }
        if let Some(q) = from_existing(&b, t, if b.have.contains(&h) { h } else { 0 }) {
            run_plan(&mut b, q, t)
        }
    }
    unstructured(&mut b, p, r, style);
    for &t in &p.t {
        if b.have.contains(&t) {
            continue;
        }
        if let Some(q) = from_existing(&b, t, 0).filter(|q| q.cost < 720) {
            run_plan(&mut b, q, t)
        }
    }
    b
}

pub fn compile(p: &Puzzle, s: &[Step], cap: usize) -> Option<Prog> {
    let g = Graph::compact(p, s);
    let q = g.allocate(48, true, cap)?;
    decode(p, &q)?;
    Some(q)
}
pub fn solve(
    p: &Puzzle,
    start: &Prog,
    s: &mut Counts,
    seed: V,
    width: usize,
    rounds: usize,
    mode: &str,
) -> Option<Prog> {
    if p.family == "tiny" {
        return None;
    }
    let r = if p.family == "indep" {
        Recovery::default()
    } else {
        recover(&p.t)
    };
    let alt = consolidate(&p.t, &r);
    s.basis = alt.u.len();
    s.hubs = r.hubs.len();
    s.covered = alt.count();
    if mode == "scan" {
        return None;
    }
    let mut best = None;
    let mut structured_best = None;
    let mut donors = vec![];
    if p.family != "indep" {
        for j in 0..rounds.max(1) {
            let rec = if j % 4 == 3 { &r } else { &alt };
            let mut b = structured(p, rec, j);
            let todo: Vec<_> =
                p.t.iter()
                    .copied()
                    .filter(|t| !b.have.contains(t))
                    .collect();
            let sub = Puzzle {
                t: p.t.iter().copied().filter(|t| b.have.contains(t)).collect(),
                ..p.clone()
            };
            let g = Graph::compact(&sub, &b.ops);
            let estimate = g.len() * 10
                + todo
                    .iter()
                    .map(|&x| bits(x) as usize * 16 / 10)
                    .sum::<usize>();
            if structured_best
                .as_ref()
                .is_none_or(|(v, _, _)| estimate < *v)
            {
                structured_best = Some((estimate, g.steps().to_vec(), todo.clone()));
            }
            if todo.len() > 6 || p.family == "mixed" {
                continue;
            }
            for &t in &todo {
                b.materialize(t)
            }
            if let Some(q) = compile(p, &b.ops, start.len() + 36) {
                donors.push(b.ops.clone());
                if best.as_ref().is_none_or(|v: &Prog| q.len() < v.len()) {
                    best = Some(q)
                }
            }
        }
    }
    if matches!(p.family.as_str(), "mixed" | "indep") {
        let (_, prefix, todo) = structured_best.unwrap_or_else(|| (0, vec![], p.t.clone()));
        let steps = crate::beam::tail(p, start, &prefix, &todo, width, seed, s);
        if let Some(q) = compile(p, &steps, start.len() + 80) {
            best = Some(q)
        }
        donors.push(steps);
    }
    if let Some(c) = &best {
        let mut v = repair::shorten(p, c, 4, 0);
        if v.len() <= start.len() + 16 {
            v = egraph::compress(p, &v, 2);
            let (new, cnt) = repair::walk::explore(p, &v, 6, width, seed, true);
            s.calls += cnt.calls;
            s.changes += cnt.changes;
            v = new;
        }
        best = Some(v)
    }
    if !donors.is_empty() {
        let (v, c) = egraph::run(p, start, &donors, 1, seed);
        s.calls += c.calls;
        s.changes += c.changes;
        if v.len() < start.len() && best.as_ref().is_none_or(|q| v.len() < q.len()) {
            best = Some(v)
        }
    }
    best
}

/// Recut a complete set of hubs at once. For mixed cases the warm random
/// branches may already contain cheap shifts, so we price a second
/// structured plan against their independently reachable constants.
pub fn replace(
    p: &Puzzle,
    start: &Prog,
    s: &mut Counts,
    seed: V,
    width: usize,
    rounds: usize,
) -> Prog {
    if matches!(p.family.as_str(), "tiny" | "indep") {
        return start.clone();
    }
    let raw = recover(&p.t);
    let alt = consolidate(&p.t, &raw);
    s.covered = alt.count();
    s.hubs = raw.hubs.len();
    s.basis = alt.u.len();
    let mut best = start.clone();
    if alt.count() < 3 && raw.hubs.is_empty() {
        return best;
    }
    for r in 0..rounds {
        let rec = if r % 5 == 4 { &raw } else { &alt };
        let g = Graph::compact(p, &decode(p, &best).unwrap());
        let mut roots = vec![];
        let k = mix(seed ^ p.idx as V ^ r as V);
        for (i, &t) in p.t.iter().enumerate() {
            let id = g.ids[&t];
            if id < g.n {
                continue;
            }
            if let Some(x) = rec.links.get(i).copied().flatten() {
                let pair = (x.a * 8 + x.b) as V;
                if r < 2
                    || match r % 4 {
                        0 => mix(pair ^ k) % 3 != 0,
                        1 => x.q > 1,
                        2 => x.a == k as usize % rec.u.len() || x.b == k as usize % rec.u.len(),
                        _ => g.cut(&[id]).saved >= 3,
                    }
                {
                    roots.push(id)
                }
            } else if rec
                .hubs
                .iter()
                .any(|a| a.items.iter().any(|&(j, _)| i == j))
                && (r < 2 || rec.count() < 5)
            {
                roots.push(id)
            }
        }
        if roots.len() < 2 {
            continue;
        }
        let cut = g.cut(&roots);
        let mut b = Builder::new(p);
        for j in g.n..g.s.len() {
            if !cut.blocked[j] {
                b.put(g.s[j])
            }
        }
        let offset = b.ops.len();
        let style = (r + 1) % 4;
        b = extend_structured(b, p, rec, style);
        if roots.iter().any(|&i| !b.have.contains(&g.s[i].z)) {
            continue;
        }
        s.calls += 1;
        let patch: Vec<_> = b.ops[offset..]
            .iter()
            .copied()
            .filter(|e| g.ids.get(&e.z).is_none_or(|&i| cut.removed[i]))
            .collect();
        if let Some(h) = g.patch(p, &cut, &patch)
            && h.len() <= best.len() + 9
            && let Some(mut q) = h.allocate(48, true, best.len() + 9)
            && decode(p, &q).is_some()
        {
            q = repair::shorten(p, &q, 3, 0);
            q = egraph::compress(p, &q, 2);
            if q.len() < best.len() + 4 {
                let (v, c) = repair::walk::explore(p, &q, 4, width, k, true);
                s.calls += c.calls;
                s.changes += c.changes;
                q = v;
            }
            if q.len() < best.len() {
                s.changes += 1;
                best = q
            }
        }
    }
    best
}

/// A different LNS neighborhood. Keep every large instruction as a consumer,
/// then rebuild only the small boundary. Where several missing constants
/// can share the same new one-instruction pivot, pay for that pivot once.
pub fn small_repair(
    p: &Puzzle,
    start: &Prog,
    s: &mut Counts,
    seed: V,
    width: usize,
    rounds: usize,
) -> Prog {
    if p.family == "tiny" || start.len() <= p.required() {
        return start.clone();
    }
    let mut best = start.clone();
    for r in 0..rounds {
        let cut = match r % 5 {
            0 => 8192,
            1 => 1 << 20,
            2 => 512,
            3 => 65536,
            _ => 1 << 22,
        };
        let g = Graph::compact(p, &decode(p, &best).unwrap());
        let mut targets: Set = p.t.iter().copied().filter(|&t| t <= cut).collect();
        let mut outer = vec![];
        for e in g.steps() {
            if e.z > cut {
                outer.push(*e);
                if e.a <= cut {
                    targets.insert(e.a);
                }
                if e.b <= cut {
                    targets.insert(e.b);
                }
            }
        }
        let mut needed: Vec<_> = targets
            .into_iter()
            .filter(|t| !p.start.contains(t))
            .collect();
        if needed.is_empty() || needed.len() + outer.len() >= best.len() {
            continue;
        }
        let mut b = Builder::new(p);
        let mut rng = mix(seed ^ p.idx as V ^ r as V);
        needed.sort_by_key(|&x| (bits(x), mix(rng ^ x)));
        for &t in &needed {
            b.wanted.insert(t, g.uses[g.ids[&t]] as i32);
        }
        let mut invalid = false;
        while !needed.is_empty() {
            if b.b.live.len() >= 110 {
                invalid = true;
                break;
            }
            needed.retain(|t| !b.have.contains(t));
            if needed.is_empty() {
                break;
            }
            if b.ops.len() + needed.len() + outer.len() > best.len() + 6 {
                invalid = true;
                break;
            }
            if let Some(e) = needed.iter().find_map(|x| b.b.one.get(x).copied()) {
                b.put(e);
                continue;
            }
            // Invert the second operation, then count distinct boundary
            // values which the same potential first instruction unlocks.
            let mut freq: Map<(usize, V)> = Map::default();
            for &t in &needed {
                for &x in &b.b.live {
                    for y in [
                        t.abs_diff(x),
                        t + x,
                        if t % x == 0 { t / x } else { 0 },
                        if x % t == 0 { x / t } else { 0 },
                    ] {
                        if y != 0 && b.b.one.contains_key(&y) {
                            let e = freq.entry(y).or_default();
                            if e.1 != t {
                                e.1 = t;
                                e.0 += 1
                            }
                        }
                    }
                }
            }
            if !freq.is_empty() {
                let k = rnd(&mut rng);
                let choice = *freq
                    .keys()
                    .max_by_key(|&&x| {
                        let n = freq[&x].0;
                        let quality = if r % 2 == 0 {
                            80u32.saturating_sub(bits(x).abs_diff(8) * 3)
                        } else {
                            0
                        };
                        (n, quality + (mix(x ^ k) % 60) as u32, x)
                    })
                    .unwrap();
                b.put(b.b.one[&choice]);
                continue;
            }
            let mut chosen = None;
            for &t in &needed {
                if let Some(v) = b.b.three(t) {
                    chosen = Some(v);
                    break;
                }
            }
            if let Some(v) = chosen {
                b.extend(&v)
            } else {
                let n = if r < 2 { 1 } else { needed.len().min(4) };
                let i = rnd(&mut rng) as usize % n;
                b.materialize(needed[i])
            }
        }
        if invalid {
            continue;
        }
        b.extend(&outer);
        s.calls += 1;
        if let Some(q) = compile(p, &b.ops, best.len() + 6) {
            let mut v = repair::shorten(p, &q, 2, 0);
            v = egraph::compress(p, &v, 2);
            if v.len() <= best.len() + 2 {
                let (q, c) = repair::walk::explore(p, &v, 3, width, rng, true);
                s.calls += c.calls;
                s.changes += c.changes;
                v = q
            }
            if v.len() < best.len() {
                best = v;
                s.changes += 1
            }
        }
    }
    best
}

#[cfg(test)]
pub(crate) fn test_chain(b: &mut Builder, t: V, base: V, f: V, out: &mut Option<usize>) {
    let mut best = None;
    chain(b, t, base, f, &mut best);
    if let Some(q) = best {
        let n = b.ops.len();
        run_plan(b, q, t);
        *out = Some(b.ops.len() - n);
    }
}
