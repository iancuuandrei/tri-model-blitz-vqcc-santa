//! Bounded meet in the middle. Forward paths may reuse all their earlier
//! temporaries. Backward paths use inverse edges with fixed prefix constants,
//! plus square and double. A meet is equality of the actual integer values.
use crate::{
    Random,
    chain::{build, direct, inverse, ordered},
    dag::{Dag, Expr},
};
use rayon::prelude::*;
use referee::{Coverage, MAX_OPS, Op::*, Program, Puzzle, evaluate};
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy)]
struct Path {
    value: u64,
    steps: [Expr; 4],
    n: usize,
}
impl Path {
    fn root(value: u64) -> Self {
        Self {
            value,
            steps: [Expr(Add, 0, 0); 4],
            n: 0,
        }
    }
    fn extend(mut self, v: u64, e: Expr) -> Self {
        self.steps[self.n] = e;
        self.n += 1;
        self.value = v;
        self
    }
    fn iter(&self) -> impl DoubleEndedIterator<Item = Expr> + '_ {
        self.steps[..self.n].iter().copied()
    }
}

fn keep(front: &mut Vec<Path>, width: usize, goal: u64, seed: u64) {
    if front.len() <= width {
        return;
    }
    front.select_nth_unstable_by_key(width, |p| {
        let v = p.value;
        let delta = goal.abs_diff(v);
        let factor = goal.is_multiple_of(v) || v.is_multiple_of(goal);
        let closeness = (delta + 1).ilog2();
        let noise = (v.wrapping_mul(0x9e3779b97f4a7c15 ^ seed) >> 59) as u32;
        (
            closeness * 3 + v.ilog2() + noise + if factor { 0 } else { 32 },
            v,
        )
    });
    front.truncate(width);
}

fn backward(
    keys: &[u64],
    goal: u64,
    limit: u64,
    depth: usize,
    width: usize,
    seed: u64,
) -> HashMap<u64, Path> {
    let root = Path::root(goal);
    let mut seen = HashMap::from([(goal, root)]);
    let mut current = vec![root];
    for _ in 0..depth {
        let mut next = vec![];
        for p in &current {
            let t = p.value;
            let mut add = |v, e| {
                if let std::collections::hash_map::Entry::Vacant(slot) = seen.entry(v) {
                    let path = p.extend(v, e);
                    slot.insert(path);
                    next.push(path);
                }
            };
            let sq = t.isqrt();
            if sq * sq == t {
                add(sq, Expr(Mul, sq, sq))
            }
            if t % 2 == 0 {
                add(t / 2, Expr(Add, t / 2, t / 2))
            }
            for &k in keys {
                for (v, e) in inverse(t, k, limit) {
                    add(v, e)
                }
            }
        }
        keep(&mut next, width, 1, seed);
        current = next;
    }
    seen
}

fn consider(winner: &mut Option<Vec<Expr>>, p: Path, right: &HashMap<u64, Path>) {
    if let Some(q) = right.get(&p.value)
        && winner.as_ref().is_none_or(|x| x.len() > p.n + q.n)
    {
        *winner = Some(p.iter().chain(q.iter().rev()).collect())
    }
}

pub(crate) fn meet(
    keys: &[u64],
    goal: u64,
    limit: u64,
    depth: usize,
    width: usize,
    seed: u64,
) -> Option<Vec<Expr>> {
    if keys.is_empty() {
        return None;
    }
    let right = backward(keys, goal, limit, depth / 2, width, seed);
    let mut winner = None;
    let mut seen = HashSet::new();
    for &k in keys {
        seen.insert(k);
        consider(&mut winner, Path::root(k), &right)
    }
    let mut current: Vec<_> = keys.iter().copied().map(Path::root).collect();
    for level in 1..=depth.div_ceil(2) {
        if winner.as_ref().is_some_and(|x| x.len() <= level) {
            break;
        }
        let mut next = vec![];
        for (i, p) in current.iter().enumerate() {
            let mut extend = |k: u64| {
                let (a, b) = (k.max(p.value), k.min(p.value));
                for op in [Add, Sub, Mul, Div] {
                    if let Some(v) = evaluate(op, a, b, limit)
                        && seen.insert(v)
                    {
                        let child = p.extend(v, Expr(op, a, b));
                        consider(&mut winner, child, &right);
                        next.push(child);
                    }
                }
            };
            if level == 1 {
                for &k in &keys[..=i] {
                    extend(k)
                }
            } else {
                for &k in keys {
                    extend(k)
                }
                for e in p.iter() {
                    extend(e.value(limit)?)
                }
            }
        }
        keep(&mut next, width, goal, seed);
        current = next;
    }
    winner
}

pub(crate) fn select_keys(d: &Dag<'_>, goal: u64, seed: u64, max: usize) -> Vec<u64> {
    let mut keys: Vec<_> = d.values().collect();
    keys.sort_unstable();
    keys.dedup();
    if keys.len() > max {
        let mut rng = Random(seed);
        let mut sample = keys[..4].to_vec();
        sample.extend(d.values().rev().take(4));
        for &v in &keys {
            if goal.is_multiple_of(v) && sample.len() < max - 4 {
                sample.push(v)
            }
        }
        rng.shuffle(&mut keys);
        for v in keys {
            if sample.len() >= max {
                break;
            }
            if !sample.contains(&v) {
                sample.push(v)
            }
        }
        keys = sample;
    }
    keys
}

fn single(p: &Puzzle, mode: Coverage, seed: u64) -> Option<Program> {
    let mut d = Dag::new(p, mode);
    let order = ordered(p, seed);
    let base = [10, 16, 12, 24, 32, 8][seed as usize % 6];
    for &t in &order {
        if d.has(t) {
            continue;
        }
        if let Some(e) = direct(&d, t) {
            d.push(e)?;
            continue;
        }
        let keys = select_keys(&d, t, seed, 16);
        let (depth, width) = if order.len() <= 4 || t < 100_000 {
            (7, 56)
        } else if t < 10_000_000_000 || keys.iter().any(|&v| v > 100 && t.is_multiple_of(v)) {
            (5, 24)
        } else {
            (3, 12)
        };
        if let Some(route) = meet(&keys, t, p.value_limit, depth, width, seed) {
            for e in route {
                d.push(e)?;
            }
        } else {
            // Try meeting a leading digit group, then synthesize the tail.
            let mut prefix = t;
            while prefix > 50_000 {
                prefix /= base
            }
            if prefix != t
                && !d.has(prefix)
                && let Some(route) = meet(&keys, prefix, p.value_limit, 5, 20, seed)
            {
                for e in route {
                    d.push(e)?;
                }
            }
            build(&mut d, t, base)?;
        }
    }
    d.complete_writes()?;
    d.schedule()
}

/// Parallel restarts share the runner's bounded Rayon pool. No nested OS pools.
pub fn bidir_beam(p: &Puzzle, mode: Coverage, seed: u64) -> Option<Program> {
    p.check().ok()?;
    if p.lower_bound(mode) > MAX_OPS {
        return None;
    }
    (0..2u64)
        .into_par_iter()
        .filter_map(|j| single(p, mode, seed.wrapping_add(j)))
        .min_by_key(|v| v.len())
}
