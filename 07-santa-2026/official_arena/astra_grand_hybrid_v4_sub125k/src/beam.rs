//! Dynamic backward search. Cost layers are instruction counts, including
//! construction of operands that aren't already resident. No bank setup.
use crate::{dag::Graph, data::*, factor::divisors, lns::Counts, pool::*};
use std::cmp::Reverse;
#[derive(Clone, Debug)]
struct State {
    y: V,
    tail: Vec<Step>,
    rank: V,
}
struct Search<'a> {
    bank: &'a Pool,
    layers: Vec<Vec<State>>,
    best: Option<Vec<Step>>,
    bound: usize,
    width: usize,
    seen: Map<usize>,
}
impl<'a> Search<'a> {
    fn new(bank: &'a Pool, cap: usize, width: usize) -> Self {
        Self {
            bank,
            layers: vec![vec![]; cap + 1],
            best: None,
            bound: cap + 1,
            width,
            seen: Map::default(),
        }
    }
    #[inline]
    fn enqueue(&mut self, y: V, c: usize, make: impl FnOnce() -> Vec<Step>) {
        if c >= self.bound || y == 0 || y > self.bank.limit {
            return;
        }
        if self.seen.get(&y).is_some_and(|&old| old <= c) {
            return;
        }
        let b = self.bank;
        if let Some(mut out) = b.cheap(y) {
            if out.len() + c < self.bound {
                out.extend(make());
                self.bound = out.len();
                self.best = Some(out)
            }
            return;
        }
        if c + 2 >= self.bound {
            return;
        }
        // Prefer a small quotient, with a bias for divisibility by live factors.
        let bonus = y.trailing_zeros().min(5) as V + 2 * (y % 3 == 0) as V + 2 * (y % 5 == 0) as V;
        let rank = (bits(y) as V * 32).saturating_sub(bonus * 4) + (y >> bits(y).saturating_sub(5));
        let v = &mut self.layers[c];
        if v.len() >= self.width && rank >= v.last().unwrap().rank {
            return;
        }
        let i = v.partition_point(|x| x.rank <= rank);
        let tail = make();
        debug_assert_eq!(tail.len(), c);
        v.insert(i, State { y, tail, rank });
        v.truncate(self.width);
        self.seen.insert(y, c);
    }
    #[inline]
    fn divide(&mut self, x: V, y: V, d: V, tail: &[Step], given: Option<&[Step]>) {
        if y <= 1 || y >= x || d < 2 {
            return;
        }
        let z = y * d;
        if z > self.bank.limit {
            return;
        }
        let bank = self.bank;
        let r = x.abs_diff(z);
        let dc = given.map_or_else(|| bank.cost(d), |v| v.len());
        let rc = if r == 0 {
            0
        } else if r == d {
            1
        } else {
            let k = bank.cost(r);
            if k > 1 {
                return;
            }
            k + 1
        };
        let c = tail.len() + dc + 1 + rc;
        // Quotient must be synthesized too. Ignore poor reductions
        // except near the 1- and 2-operation leaves.
        if c >= self.bound || (y > 1 << 20 && bits(d) + 4 < 4 * (dc + 1 + rc) as u32) {
            return;
        }
        self.enqueue(y, c, || {
            let mut out = Vec::with_capacity(c);
            if let Some(v) = given {
                out.extend_from_slice(v)
            } else {
                assert!(bank.emit(d, &mut out))
            }
            out.push(mul(y, d));
            if r > 0 {
                if r != d {
                    assert!(bank.emit(r, &mut out))
                }
                out.push(if z > x { minus(z, r) } else { plus(z, r) });
            }
            out.extend_from_slice(tail);
            out
        });
    }
    /// Factor T and the closest completed gap shifted by every legal
    /// signed pool value. Probe the two-op dictionary only for actual divisors.
    fn shifted(&mut self, x: V, tail: &[Step], s: &mut Counts) {
        let b = self.bank;
        for a in std::iter::once(0).chain(b.live.iter().copied()) {
            for n in [x.saturating_sub(a), if a != 0 { x + a } else { 0 }] {
                if n < 2 || n > b.limit {
                    continue;
                }
                s.shifts += 1;
                for d in divisors(n, (1 << 22) - 1) {
                    if d < 1 << 13 || d >= n {
                        continue;
                    }
                    if let Some(w) = b.two(d) {
                        s.hits += 1;
                        self.divide(x, n / d, d, tail, Some(&w));
                    }
                }
            }
        }
    }
    fn expand(&mut self, v: &State, at_root: bool) {
        let (x, b, tail) = (v.y, self.bank, v.tail.as_slice());
        if tail.len() + 2 >= self.bound {
            return;
        }
        let space = self.bound - 1 - tail.len();
        let short = if space >= 4 && x <= 1 << 29 {
            b.four(x)
        } else if space >= 3 && x <= 1 << 36 {
            b.three(x)
        } else {
            b.two(x)
        };
        if let Some(mut w) = short {
            if w.len() + tail.len() < self.bound {
                w.extend_from_slice(tail);
                self.bound = w.len();
                self.best = Some(w)
            }
            return;
        }
        if space <= 2 {
            return;
        }
        // Try all signed live offsets, including non-nearest representatives.
        for &d in &b.live {
            if d < 2 || d >= x {
                continue;
            }
            if x % d == 0 {
                self.divide(x, x / d, d, tail, None)
            }
            if space <= 3 {
                continue;
            }
            for &a in &b.live {
                let u = x.saturating_sub(a);
                if u > 0 && u % d == 0 {
                    self.divide(x, u / d, d, tail, None)
                }
                let u = x + a;
                if u <= b.limit && u % d == 0 {
                    self.divide(x, u / d, d, tail, None)
                }
            }
            if space > 4 {
                self.divide(x, x / d, d, tail, None);
                self.divide(x, x / d + 1, d, tail, None);
            }
        }
        if space >= 4 {
            // A fresh P1 table for this state, never a static 30-bit split.
            for &d in &b.val {
                if d < 32 || d >= x {
                    continue;
                }
                let y = x / d;
                if y == 0 {
                    continue;
                }
                if y * d == x {
                    self.divide(x, y, d, tail, None)
                } else if space >= 5 && (at_root || d >= 256) {
                    self.divide(x, y, d, tail, None);
                    self.divide(x, y + 1, d, tail, None);
                }
            }
        }
    }
}
/// An optional gap is always relative to one preceding completed target.
pub fn solve(
    b: &Pool,
    t: V,
    prev: Option<V>,
    cap: usize,
    width: usize,
    factor: bool,
    s: &mut Counts,
) -> Option<Vec<Step>> {
    if b.set.contains(&t) {
        return Some(vec![]);
    }
    if cap == 0 {
        return None;
    }
    let mut beam = Search::new(b, cap, width.max(2));
    beam.enqueue(t, 0, Vec::new);
    let mut gap = None;
    if let Some(p) = prev.filter(|&p| p < t && b.set.contains(&p)) {
        gap = Some(t - p);
        let tail = [plus(t - p, p)];
        beam.enqueue(t - p, 1, || tail.to_vec());
        if factor {
            beam.shifted(t - p, &tail, s)
        }
    }
    if factor {
        beam.shifted(t, &[], s)
    }
    for c in 0..=cap {
        if c + 2 >= beam.bound {
            break;
        }
        let states = std::mem::take(&mut beam.layers[c]);
        for state in states {
            if beam.seen.get(&state.y).is_some_and(|&k| k < c) {
                continue;
            }
            beam.expand(&state, c == 0 || gap == Some(state.y));
        }
    }
    beam.best
}

/// A rolling set. Only current residents and the instructions just executed
/// compete for the next bank, so discarded helpers cannot reappear for free.
fn retain(live: &mut Vec<V>, added: &[Step], p: &Puzzle, prev: Option<V>, seed: V) {
    let mut usecount = Map::<u32>::default();
    for x in added {
        *usecount.entry(x.a).or_default() += 1;
        *usecount.entry(x.b).or_default() += 1;
        if !live.contains(&x.z) {
            live.push(x.z)
        }
    }
    live.sort_by_cached_key(|&x| {
        let k = bits(x);
        let merit = if Some(x) == prev {
            5000
        } else {
            let recent = usecount.get(&x).copied().unwrap_or(0).min(5);
            let bias = if p.start.contains(&x) { 18 } else { 0 };
            500i32 - (k.abs_diff(14) as i32 * 8)
                + recent as i32 * 11
                + bias
                + (mix(x ^ seed) % 60) as i32
        };
        (Reverse(merit), x)
    });
    live.truncate(44)
}
fn slice(g: &Graph, t: V, bank: &Set) -> Vec<Step> {
    let mut need = vec![false; g.s.len()];
    need[g.ids[&t]] = true;
    let mut out = vec![];
    for i in (g.n..g.s.len()).rev() {
        if !need[i] || bank.contains(&g.s[i].z) {
            continue;
        }
        out.push(g.s[i]);
        let [a, b] = g.input[i];
        need[a] = true;
        need[b] = true
    }
    out.reverse();
    out
}
/// Seed a mixed solve from the actual structured program. Independent
/// puzzles start with input registers only. A warm cone is another priced
/// alternative for each target, and all its intermediate writes are counted.
pub fn tail(
    p: &Puzzle,
    warm: &Prog,
    structured: &[Step],
    todo: &[V],
    width: usize,
    seed: V,
    s: &mut Counts,
) -> Vec<Step> {
    let g = Graph::compact(p, &decode(p, warm).unwrap());
    let mut live = p.start.clone();
    let mut ops = structured.to_vec();
    let mut done: Set = p
        .start
        .iter()
        .copied()
        .chain(ops.iter().map(|x| x.z))
        .collect();
    let prev = if let Some(&v) = todo.first() {
        p.t.iter()
            .copied()
            .rev()
            .find(|&x| x < v && done.contains(&x))
    } else {
        None
    };
    retain(&mut live, &ops, p, prev, seed);
    s.bank = live.len();
    for (i, &t) in todo.iter().enumerate() {
        if done.contains(&t) {
            continue;
        }
        let b = Pool::from(&live, p.l);
        let prev =
            p.t.iter()
                .rev()
                .copied()
                .find(|&x| x < t && b.set.contains(&x));
        let old = slice(&g, t, &done);
        let cap = (bits(t) as usize / 5 + 3).min(old.len().max(1));
        let v = solve(&b, t, prev, cap, width, true, s);
        let plan = match v {
            Some(q) if q.len() <= old.len() => q,
            _ => old,
        };
        let idx = ops.len();
        for e in plan {
            if done.insert(e.z) {
                ops.push(e)
            }
        }
        retain(&mut live, &ops[idx..], p, Some(t), mix(seed + i as V));
        s.bank = s.bank.max(live.len())
    }
    ops
}
