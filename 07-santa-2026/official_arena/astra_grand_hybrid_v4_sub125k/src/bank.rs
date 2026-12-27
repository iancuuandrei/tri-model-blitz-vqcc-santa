//! Joint bank optimization and meet-in-the-middle repairs.
//! A bank is a proposed set of 44 reusable values. Every use has to
//! survive a dependency cut and the final finite-register scheduler.
use crate::{
    dag::{Cut, Graph},
    data::*,
    factor::gcd,
    lns::Counts,
    pool::*,
};
use std::cmp::Reverse;
const SIZE: usize = 44;
struct Job {
    i: usize,
    cut: Cut,
}
#[derive(Clone, Copy, Debug)]
struct Atom {
    z: V,
    prev: u32,
    b: u16,
    op: u8,
    rev: bool,
    depth: u8,
}
struct Dict {
    values: Vec<Atom>,
    ids: Map<u32>,
    limit: V,
    n: usize,
    end1: usize,
}
impl Dict {
    fn new(bank: &[V], limit: V, depth: usize) -> Self {
        let mut d = Self {
            values: Vec::new(),
            ids: Map::default(),
            limit,
            n: bank.len(),
            end1: 0,
        };
        let space = if depth == 2 {
            bank.len().pow(3) * 3
        } else {
            bank.len().pow(2) * 2
        };
        d.values.reserve(space);
        d.ids.reserve(space);
        for &z in bank {
            d.ids.insert(z, d.values.len() as u32);
            d.values.push(Atom {
                z,
                prev: 0,
                b: 0,
                op: 0,
                rev: false,
                depth: 0,
            });
        }
        let mut lo = 0;
        for layer in 1..=depth {
            let hi = d.values.len();
            for a in lo..hi {
                let x = d.values[a].z;
                for (b, &y) in bank.iter().take((a + 1).min(d.n)).enumerate() {
                    let mut add = |z: V, op: u8, rev: bool| {
                        if z > 0
                            && z <= limit
                            && let std::collections::hash_map::Entry::Vacant(e) = d.ids.entry(z)
                        {
                            e.insert(d.values.len() as u32);
                            d.values.push(Atom {
                                z,
                                prev: a as u32,
                                b: b as u16,
                                op,
                                rev,
                                depth: layer as u8,
                            })
                        }
                    };
                    add(x + y, b'+', false);
                    add(x.abs_diff(y), b'-', x < y);
                    if let Some(z) = x.checked_mul(y) {
                        add(z, b'*', false)
                    }
                    if x >= y {
                        if x % y == 0 {
                            add(x / y, b'/', false)
                        }
                    } else if y % x == 0 {
                        add(y / x, b'/', true)
                    }
                }
            }
            if layer == 1 {
                d.end1 = d.values.len()
            }
            lo = hi;
        }
        d
    }
    #[inline]
    fn get(&self, z: V) -> Option<usize> {
        self.ids.get(&z).map(|&v| v as usize)
    }
    #[inline]
    fn mask(&self, i: usize) -> u128 {
        let a = self.values[i];
        if a.depth == 0 {
            1u128 << i
        } else {
            (1u128 << a.prev) | (1u128 << a.b)
        }
    }
    fn emit(&self, i: usize, out: &mut Vec<Step>) {
        let e = self.values[i];
        if e.depth == 0 {
            return;
        }
        let a = e.prev as usize;
        if e.depth > 1 {
            self.emit(a, out)
        }
        let (x, y) = (self.values[a].z, self.values[e.b as usize].z);
        out.push(if e.rev {
            Step::new(y, e.op, x, e.z)
        } else {
            Step::new(x, e.op, y, e.z)
        });
    }
}
#[derive(Clone, Copy)]
struct Choice {
    mask: u128,
    points: i32,
}
struct Proposal {
    t: V,
    seq: Vec<Step>,
    delta: usize,
}
fn witness(g: &Graph, c: &Cut, patch: &[Step]) -> Option<Vec<Step>> {
    let mut seq: Vec<Step> = vec![];
    for &s in patch {
        if g.ids.get(&s.z).is_some_and(|&j| !c.removed[j]) || seq.iter().any(|e| e.z == s.z) {
            continue;
        }
        for v in [s.a, s.b] {
            if !g.ids.get(&v).is_some_and(|&j| !c.blocked[j]) && !seq.iter().any(|e| e.z == v) {
                return None;
            }
        }
        seq.push(s);
        if seq.len() > c.saved {
            return None;
        }
    }
    Some(seq)
}
fn save(g: &Graph, j: &Job, patch: &[Step], out: &mut Vec<Proposal>) {
    let t = g.s[j.i].z;
    if let Some(seq) = witness(g, &j.cut, patch)
        && let Some(last) = seq.last()
        && last.z == t
        && !seq.iter().all(|e| g.ids.contains_key(&e.z))
        && (seq.len() < j.cut.saved || out.iter().rev().take(20).filter(|r| r.t == t).count() < 4)
        && !out.iter().rev().take(8).any(|p| p.seq == seq)
    {
        out.push(Proposal {
            t,
            delta: j.cut.saved - seq.len(),
            seq,
        })
    }
}
fn apply(
    p: &Puzzle,
    start: &Prog,
    g0: &Graph,
    mut proposals: Vec<Proposal>,
    s: &mut Counts,
) -> Prog {
    proposals.sort_unstable_by_key(|r| Reverse(r.delta));
    let mut pairs = Vec::new();
    let mut shared: Map<Vec<usize>> = Map::default();
    for (i, p) in proposals.iter().enumerate() {
        for e in p.seq.iter().take(p.seq.len() - 1) {
            if g0.ids.contains_key(&e.z) {
                continue;
            }
            let a = shared.entry(e.z).or_default();
            for &j in a.iter().take(6) {
                if proposals[j].t != p.t {
                    pairs.push((j, i))
                }
            }
            a.push(i)
        }
    }
    let mut best = start.clone();
    let mut g = g0.clone();
    for (i, k) in (0..proposals.len())
        .take_while(|&i| proposals[i].delta > 0)
        .map(|i| (i, i))
        .chain(pairs.into_iter().take(100))
    {
        let (a, b) = (&proposals[i], &proposals[k]);
        let Some(&ia) = g.ids.get(&a.t) else { continue };
        let Some(&ib) = g.ids.get(&b.t) else { continue };
        let mut roots = vec![ia];
        let mut patch = a.seq.clone();
        if ia != ib {
            roots.push(ib);
            patch.extend_from_slice(&b.seq)
        }
        let cut = g.cut(&roots);
        patch.retain(|e| g.ids.get(&e.z).is_none_or(|&j| cut.removed[j]));
        s.calls += 1;
        if let Some(h) = g.patch(p, &cut, &patch)
            && h.len() < best.len()
            && let Some(v) = h.allocate(48, true, best.len() - 1)
            && decode(p, &v).is_some()
        {
            best = v;
            g = h;
            s.changes += 1;
            if ia != ib {
                s.accepted_hubs += 1
            }
        }
    }
    best
}
/// Cost of the cheapest available exact recipe for each query, capped
/// at the cost of retaining its current cone. Equal-cost hits add one
/// tie point. A slot change is evaluated against *all* queries.
fn evaluate(choices: &[Vec<Choice>], mask: u128) -> i32 {
    choices
        .iter()
        .map(|list| {
            list.iter()
                .find(|c| c.mask & !mask == 0)
                .map_or(0, |c| c.points)
        })
        .sum()
}
fn optimize(choices: &[Vec<Choice>], n: usize, k: usize, steps: usize) -> (u128, i32, i32) {
    let mut mask = (1u128 << k) - 1;
    let before = evaluate(choices, mask);
    let mut score = before;
    let full = (1u128 << n) - 1;
    for _ in 0..steps {
        let mut winner = mask;
        let mut old = mask;
        while old != 0 {
            let keep = mask ^ (old & old.wrapping_neg());
            old &= old - 1;
            // Each recipe needs either zero or one extra slot. Aggregate
            // all swap-in gains in a single pass over the supported masks.
            let mut bonus = [0i32; 128];
            let mut fixed = 0;
            for list in choices {
                let base = list
                    .iter()
                    .find(|e| e.mask & !keep == 0)
                    .map_or(0, |e| e.points);
                fixed += base;
                let mut seen = mask;
                for e in list {
                    if e.points <= base {
                        break;
                    }
                    let need = e.mask & !keep;
                    if need.is_power_of_two() && (need & seen) == 0 {
                        bonus[need.trailing_zeros() as usize] += e.points - base;
                        seen |= need;
                    }
                }
            }
            let mut cand = full ^ mask;
            while cand != 0 {
                let b = cand.trailing_zeros() as usize;
                cand &= cand - 1;
                if fixed + bonus[b] > score {
                    score = fixed + bonus[b];
                    winner = keep | (1u128 << b)
                }
            }
        }
        if winner == mask {
            break;
        }
        mask = winner;
    }
    debug_assert_eq!(evaluate(choices, mask), score);
    (mask, before, score)
}
fn select(
    p: &Puzzle,
    g: &Graph,
    jobs: &[Job],
    seed: V,
    width: usize,
    out: &mut Vec<Proposal>,
    s: &mut Counts,
) -> Vec<V> {
    let mut ids: Vec<_> = (0..g.s.len()).collect();
    ids.sort_by_cached_key(|&i| {
        let v = g.s[i].z;
        let affinity = if p.family == "indep" { 14 } else { 10 };
        Reverse((
            g.uses[i].min(6) as i32 * 28
                + if i < g.n { 70 } else { 0 }
                + (mix(v ^ seed) % 86) as i32
                - (bits(v).abs_diff(affinity) as i32 * 5),
            v,
        ))
    });
    ids.truncate((SIZE + width * 5).min(100));
    let pool: Vec<_> = ids.iter().map(|&i| g.s[i].z).collect();
    let d = Dict::new(&pool, p.l, 1);
    let mut choices = vec![];
    for j in jobs {
        let t = g.s[j.i].z;
        let mut list = vec![];
        let blocked = ids
            .iter()
            .enumerate()
            .fold(0u128, |m, (i, &b)| m | ((j.cut.blocked[b] as u128) << i));
        let mut offer = |mask: u128, cost: usize| {
            if blocked & mask == 0 && cost <= j.cut.saved {
                let points =
                    ((j.cut.saved - cost) as i32 * 32 + 1) * if g.goal[j.i] { 3 } else { 1 };
                list.push(Choice { mask, points });
            }
        };
        if let Some(a) = d.get(t) {
            offer(d.mask(a), d.values[a].depth as usize)
        }
        for (midx, &m) in pool.iter().enumerate() {
            if m <= 1 || blocked >> midx & 1 != 0 {
                continue;
            }
            for (bidx, &b) in pool.iter().enumerate() {
                if blocked >> bidx & 1 != 0 {
                    continue;
                }
                let mask = (1u128 << midx) | (1u128 << bidx);
                for z in [t.abs_diff(b), t + b] {
                    if z == 0 || z > p.l || z % m != 0 {
                        continue;
                    }
                    if let Some(a) = d.get(z / m) {
                        offer(mask | d.mask(a), 2 + d.values[a].depth as usize)
                    }
                }
            }
            for q in [t / m, t / m + 1] {
                if q == 0 || q * m > p.l {
                    continue;
                }
                if let Some(a) = d.get(q) {
                    let r = t.abs_diff(q * m);
                    let mask = (1u128 << midx) | d.mask(a);
                    if r == 0 {
                        offer(mask, 1 + d.values[a].depth as usize)
                    } else if let Some(b) = d.get(r) {
                        offer(
                            mask | d.mask(b),
                            2 + d.values[a].depth as usize + d.values[b].depth as usize,
                        )
                    }
                }
            }
            // GCD rational factoring, never materialize t*d. Division
            // precedes multiplication even when the value limit is tight.
            let u = m;
            let h = gcd(t, u);
            if h > 1
                && h != t
                && h != u
                && let Some(a) = d.get(u / h)
                && let Some(b) = d.get(t / h)
            {
                let mask = (1u128 << midx) | d.mask(a) | d.mask(b);
                let cost = 2 + d.values[a].depth as usize + d.values[b].depth as usize;
                offer(mask, cost);
                if mask & blocked == 0 && cost <= j.cut.saved {
                    let mut seq = vec![];
                    d.emit(a, &mut seq);
                    seq.push(div(u, u / h));
                    d.emit(b, &mut seq);
                    seq.push(mul(h, t / h));
                    save(g, j, &seq, out)
                }
            }
        }
        if !list.is_empty() {
            list.sort_unstable_by_key(|e| (Reverse(e.points), e.mask));
            list.dedup_by_key(|e| e.mask);
            choices.push(list)
        }
    }
    let n = pool.len();
    let (mask, before, after) = optimize(&choices, n, SIZE.min(n), width);
    s.bank_before += before as usize;
    s.bank_after += after as usize;
    pool.into_iter()
        .enumerate()
        .filter_map(|(i, v)| (mask >> i & 1 != 0).then_some(v))
        .collect()
}

/// Short vectors satisfy d*T = q*M + r. The coefficients are updated
/// with signed 128-bit arithmetic. Check both products against the VM limit.
fn gauss(t: V, m: V, limit: V, mut hit: impl FnMut(V, V, i64)) {
    if m < 2 || t > limit / 2 {
        return;
    }
    let (mut r0, mut r1) = (m, t % m);
    let (mut d0, mut d1) = (0i128, 1i128);
    while r1 != 0 {
        let k = r0 / r1;
        (r0, r1) = (r1, r0 % r1);
        (d0, d1) = (d1, d0 - k as i128 * d1);
        let d = d1.unsigned_abs();
        if d > (limit / t) as u128 {
            break;
        }
        if d < 2 {
            continue;
        }
        let num = (d as V * t) as i128;
        let r = if d1 < 0 { -(r1 as i128) } else { r1 as i128 };
        let prod = num - r;
        if prod > 0 && prod <= limit as i128 {
            hit(d as V, prod as V / m, r as i64)
        }
    }
}
fn rational(g: &Graph, j: &Job, d: &Dict, out: &mut Vec<Proposal>, s: &mut Counts) {
    let t = g.s[j.i].z;
    if t > d.limit / 2 || j.cut.saved < 3 {
        return;
    }
    for (i, e) in d.values[..d.end1].iter().enumerate() {
        if e.z < 3 || e.depth as usize + 2 > j.cut.saved {
            continue;
        }
        gauss(t, e.z, d.limit, |den, q, r| {
            let (Some(a), Some(b)) = (d.get(den), d.get(q)) else {
                return;
            };
            let mut cost = e.depth + d.values[a].depth + d.values[b].depth + 2;
            if cost as usize > j.cut.saved {
                return;
            }
            let c = if r == 0 {
                None
            } else {
                let Some(c) = d.get(r.unsigned_abs()) else {
                    return;
                };
                cost += d.values[c].depth + 1;
                Some(c)
            };
            if cost as usize > j.cut.saved {
                return;
            }
            let mut seq = Vec::new();
            d.emit(i, &mut seq);
            d.emit(b, &mut seq);
            seq.push(mul(q, e.z));
            if let Some(c) = c {
                d.emit(c, &mut seq);
                seq.push(shift(q * e.z, r))
            }
            d.emit(a, &mut seq);
            seq.push(div(t * den, den));
            s.gauss += 1;
            save(g, j, &seq, out)
        });
    }
}
#[derive(Clone, Copy)]
struct Query {
    t: V,
    j: usize,
    tail: Option<Step>,
}
fn queries(p: &Puzzle, g: &Graph, jobs: &[Job]) -> Vec<Query> {
    let mut res = vec![];
    for (k, j) in jobs.iter().enumerate() {
        let t = g.s[j.i].z;
        res.push(Query {
            t,
            j: k,
            tail: None,
        });
        if j.cut.saved >= 5 && g.goal[j.i] {
            let mut tt: Vec<_> =
                p.t.iter()
                    .copied()
                    .filter(|v| !j.cut.blocked[g.ids[v]])
                    .collect();
            tt.sort_unstable_by_key(|&u| u.abs_diff(t));
            for u in tt.into_iter().take(3) {
                let gap = t.abs_diff(u);
                res.push(Query {
                    t: gap,
                    j: k,
                    tail: Some(if t > u { plus(gap, u) } else { minus(u, gap) }),
                });
            }
        }
    }
    res
}
struct ModBucketTable {
    head: Vec<u32>,
    next: Vec<u32>,
    rem: Vec<V>,
    mask: usize,
}
impl ModBucketTable {
    fn build(d: &Dict, m: V, cap: usize) -> Self {
        let size = (m as usize).min(1 << 17).next_power_of_two();
        let mask = size - 1;
        let mut r = Self {
            head: vec![u32::MAX; size],
            next: Vec::with_capacity(cap),
            rem: Vec::with_capacity(cap),
            mask,
        };
        for (i, e) in d.values[..cap].iter().enumerate() {
            let v = e.z % m;
            let h = (v as usize) & mask;
            r.next.push(r.head[h]);
            r.rem.push(v);
            r.head[h] = i as u32;
        }
        r
    }
}
/// Enumerate A*m+B, A*m-B and B-A*m. A bucket collision is never
/// considered proof of divisibility. Remainder equality is checked first.
fn mitm(g: &Graph, jobs: &[Job], qs: &[Query], d: &Dict, out: &mut Vec<Proposal>, s: &mut Counts) {
    for e in &d.values[..d.n] {
        let m = e.z;
        if m < 4 {
            continue;
        }
        let cap = if m < 192 { d.end1 } else { d.values.len() };
        let buckets = ModBucketTable::build(d, m, cap);
        let mi_id = g.ids[&m];
        for &Query { t, j, tail } in qs {
            let job = &jobs[j];
            if job.cut.blocked[mi_id] {
                continue;
            }
            let room = job.cut.saved - usize::from(tail.is_some());
            if room < 2 {
                continue;
            }
            let rem = t % m;
            // Direct multiplication is not represented by a zero register.
            if rem == 0
                && let Some(a) = d.get(t / m)
                && (d.values[a].depth as usize) < room
            {
                let mut seq = vec![];
                d.emit(a, &mut seq);
                seq.push(mul(t / m, m));
                seq.extend(tail);
                save(g, job, &seq, out);
            }
            if room < 3 {
                continue;
            }
            for (r, add) in [(rem, false), (if rem == 0 { 0 } else { m - rem }, true)] {
                let mut cur = buckets.head[(r as usize) & buckets.mask];
                while cur != u32::MAX {
                    let i = cur as usize;
                    cur = buckets.next[i];
                    let b = d.values[i];
                    if b.depth as usize + 2 > room {
                        break;
                    }
                    if buckets.rem[i] != r {
                        continue;
                    }
                    let z = if add { t + b.z } else { t.abs_diff(b.z) };
                    if z == 0 || z > d.limit {
                        continue;
                    }
                    let q = z / m;
                    let Some(a) = d.get(q) else { continue };
                    if (d.values[a].depth + b.depth + 2) as usize > room {
                        continue;
                    }
                    let mut seq = Vec::new();
                    d.emit(a, &mut seq);
                    seq.push(mul(q, m));
                    d.emit(i, &mut seq);
                    seq.push(if add {
                        minus(z, b.z)
                    } else if b.z > t {
                        minus(b.z, z)
                    } else {
                        plus(z, b.z)
                    });
                    seq.extend(tail);
                    s.bucket += 1;
                    save(g, job, &seq, out);
                }
            }
        }
    }
}
/// Additional products between a pair and a two-step branch. Signed shifts
/// cost an extra instruction. The public constants are at most 60 bits.
fn products(g: &Graph, jobs: &[Job], qs: &[Query], d: &Dict, out: &mut Vec<Proposal>) {
    for &Query { t, j, tail } in qs {
        let job = &jobs[j];
        let room = job.cut.saved - usize::from(tail.is_some());
        if room < 3 {
            continue;
        }
        for z in &d.values[d.n..d.end1] {
            let m = z.z;
            if m <= 1 || m >= t {
                continue;
            }
            for q in [t / m, t / m + 1] {
                let v = m * q;
                if v > d.limit {
                    continue;
                }
                let Some(a) = d.get(q) else { continue };
                let r = t.abs_diff(v);
                let mut cost = 2 + d.values[a].depth as usize;
                if cost + usize::from(r != 0) > room {
                    continue;
                }
                let b = if r > 0 {
                    let Some(b) = d.get(r) else { continue };
                    cost += 1 + d.values[b].depth as usize;
                    Some(b)
                } else {
                    None
                };
                if cost > room {
                    continue;
                }
                let mut seq = vec![];
                d.emit(a, &mut seq);
                d.emit(d.get(m).unwrap(), &mut seq);
                seq.push(mul(q, m));
                if let Some(b) = b {
                    d.emit(b, &mut seq);
                    seq.push(shift(v, t as i64 - v as i64))
                }
                seq.extend(tail);
                save(g, job, &seq, out)
            }
        }
    }
}
pub fn run(p: &Puzzle, start: &Prog, s: &mut Counts, seed: V, width: usize, rounds: usize) -> Prog {
    let mut best = start.clone();
    if p.family == "tiny" {
        return best;
    }
    for r in 0..rounds {
        let g = Graph::compact(p, &decode(p, &best).unwrap());
        let mut jobs = vec![];
        for i in g.n..g.s.len() {
            let cut = g.cut(&[i]);
            if cut.saved >= 2 && (g.goal[i] || g.uses[i] > 1 || cut.saved >= 4) {
                jobs.push(Job { i, cut })
            }
        }
        if jobs.is_empty() {
            break;
        }
        let mut proposals = vec![];
        let pool = select(
            p,
            &g,
            &jobs,
            mix(seed ^ p.idx as V ^ ((r as V) << 20)),
            width,
            &mut proposals,
            s,
        );
        s.bank = s.bank.max(pool.len());
        let d = Dict::new(&pool, p.l, 2);
        let q = queries(p, &g, &jobs);
        mitm(&g, &jobs, &q, &d, &mut proposals, s);
        for j in &jobs {
            rational(&g, j, &d, &mut proposals, s)
        }
        products(&g, &jobs, &q, &d, &mut proposals);
        best = apply(p, &best, &g, proposals, s);
    }
    best
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn slot_swap_prefers_multiple_hits() {
        let c = |mask, points| Choice { mask, points };
        let choices = vec![vec![c(1, 3)], vec![c(2, 1)], vec![c(5, 2)], vec![c(4, 4)]];
        assert_eq!(optimize(&choices, 3, 2, 3), (5, 4, 9));
    }
    #[test]
    fn gauss_signs_and_cap() {
        let mut hits = 0;
        for t in 100..150 {
            for m in 5..60 {
                gauss(t, m, 2000, |d, q, r| {
                    assert_eq!((t * d) as i64, (q * m) as i64 + r);
                    assert!(d >= 2 && d * t <= 2000 && q * m <= 2000);
                    hits += 1
                });
            }
        }
        assert!(hits > 500)
    }
    #[test]
    fn bucket_and_witness_replay() {
        let bank = [5, 23, 130, 214, 317, 538, 991];
        let d = Dict::new(&bank, 50000000, 2);
        let b = ModBucketTable::build(&d, 317, d.values.len());
        for (i, e) in d.values.iter().enumerate() {
            let mut out = vec![];
            d.emit(i, &mut out);
            let mut set: Set = bank.iter().copied().collect();
            for st in out {
                assert!(set.contains(&st.a) && set.contains(&st.b));
                assert_eq!(arith(st.a, st.op, st.b, d.limit), Some(st.z));
                set.insert(st.z);
            }
            assert!(set.contains(&e.z));
            let mut k = b.head[(e.z % 317) as usize];
            while k != u32::MAX && k as usize != i {
                k = b.next[k as usize]
            }
            assert_eq!(k as usize, i)
        }
    }
}

#[path = "wide.rs"]
pub mod wide;

#[path = "deep.rs"]
pub mod deep;
