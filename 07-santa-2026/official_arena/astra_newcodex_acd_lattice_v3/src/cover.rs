//! Choose reusable helpers for nearby products, charging a setup only once.
use crate::{bank::Filter, dag::*, factor, relations::*};
use referee::{Op::Mul, Puzzle};
use std::cmp::Reverse;
use std::collections::BTreeMap;

fn divisors(q: &[u64], out: &mut Vec<u64>) {
    out.clear();
    out.push(1);
    let mut i = 0;
    while i < q.len() {
        let p = q[i];
        let n = out.len();
        let mut pow = 1;
        while i < q.len() && q[i] == p {
            pow *= p;
            for k in 0..n {
                out.push(out[k] * pow);
            }
            i += 1;
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct OptionRow {
    mask: u32,
    gain: i32,
    index: usize,
}
// Exact weighted coverage of the retained table. A row is optional and may
// select at most one recipe. The upper bound allows all undecided helpers
// for free. Branches with no possible strict gain can be discarded.
fn solve(rows: &[Vec<OptionRow>], bits: usize) -> (i32, u32) {
    fn walk(rows: &[Vec<OptionRow>], on: u32, off: u32, left: u32, best: &mut (i32, u32)) {
        let mut here = -(on.count_ones() as i32);
        let mut optimistic = here;
        for row in rows {
            here += row.iter().find(|r| r.mask & !on == 0).map_or(0, |r| r.gain);
            optimistic += row.iter().find(|r| r.mask & off == 0).map_or(0, |r| r.gain);
        }
        if here > best.0 {
            *best = (here, on)
        }
        if left == 0 || optimistic <= best.0 + 1 {
            return;
        }
        let bit = left & left.wrapping_neg();
        walk(rows, on, off | bit, left ^ bit, best);
        walk(rows, on | bit, off, left ^ bit, best);
    }
    let mut best = (0, 0);
    walk(rows, 0, 0, (1 << bits) - 1, &mut best);
    best
}

pub fn choose(p: &Puzzle, warm: &Plan, h: &Helpers, options: &[Vec<Plan>]) -> (Plan, usize) {
    let mut users: Map<u32> = Map::default();
    for (i, row) in options.iter().enumerate() {
        for e in row.iter().flatten() {
            if !h.g.id.contains_key(&e.v) {
                *users.entry(e.v).or_default() |= 1u32 << i;
            }
        }
    }
    let mut helpers: Vec<_> = users
        .into_iter()
        .filter(|(_, r)| r.count_ones() >= 2)
        .collect();
    helpers.sort_unstable_by_key(|&(x, m)| (Reverse(m.count_ones()), x));
    helpers.truncate(18);
    let slots: Map<u32> = helpers
        .iter()
        .enumerate()
        .map(|(i, &(x, _))| (x, 1 << i))
        .collect();
    let mut rows = vec![];
    let mut fixes = vec![];
    for (i, row) in options.iter().enumerate() {
        let mut costs = BTreeMap::new();
        for (index, z) in row.iter().enumerate() {
            let mut mask = 0;
            let mut gain = h.costs[i] as i32;
            let mut seen = Set::default();
            for e in z {
                if seen.insert(e.v) {
                    if let Some(&j) = slots.get(&e.v) {
                        mask |= j
                    } else {
                        gain -= 1;
                    }
                }
            }
            if gain > 0 {
                let entry = costs.entry(mask).or_insert(OptionRow { mask, gain, index });
                if gain > entry.gain {
                    *entry = OptionRow { mask, gain, index }
                }
                if gain > mask.count_ones() as i32 {
                    fixes.push(((gain - mask.count_ones() as i32) as isize, z.clone()));
                }
            }
        }
        let mut row: Vec<_> = costs.into_values().collect();
        row.sort_by_key(|r| (Reverse(r.gain), r.index));
        rows.push(row);
    }
    let (_, on) = solve(&rows, slots.len());
    let mut merged = Plan::new();
    for (i, row) in rows.iter().enumerate() {
        if let Some(c) = row.iter().find(|c| c.mask & !on == 0) {
            let z = &options[i][c.index];
            merged.extend_from_slice(z);
        }
    }
    let mut d = warm.clone();
    if let Some(q) = patch(p, &d, &merged)
        && q.len() < d.len()
    {
        d = q;
    }
    apply_best(p, &mut d, fixes);
    (d, slots.len())
}

struct Constants<'a> {
    h: &'a Helpers,
    filter: &'a Filter,
    ban: Vec<bool>,
    memo: Map<Option<Plan>>,
}
impl Constants<'_> {
    fn get(&mut self, v: u64) -> Option<Plan> {
        if v == 0 || self.h.g.id.get(&v).is_some_and(|&j| !self.ban[j]) {
            return Some(vec![]);
        }
        if let Some(e) = self.h.atlas.one(v, &self.h.g.val, &self.ban) {
            return Some(vec![e]);
        }
        if v > 5000 && !self.filter.has(v) {
            return None;
        }
        self.memo
            .entry(v)
            .or_insert_with(|| self.h.atlas.two(v, &self.h.g.val, &self.ban, self.h.limit))
            .clone()
    }
}
pub fn search(p: &Puzzle, warm: &Plan, h: &Helpers) -> (Plan, usize, usize) {
    if !factor::exists(p) {
        factor::prepare(p)
    }
    let g = &h.g;
    let f = Filter::new(h);
    let mut options = vec![vec![]; p.targets.len()];
    let mut ds = vec![];
    let mut current = usize::MAX;
    let mut c = Constants {
        h,
        filter: &f,
        ban: vec![],
        memo: Map::default(),
    };
    let mut total = 0;
    // Partition a smooth product at every divisor, including composite prime
    // powers. Existing multiples are free leaves in the two-operation search.
    factor::visit(p, |i, v, primes| {
        total += 1;
        let t = p.targets[i];
        let cost = h.costs[i];
        if cost < 3 || primes.len() < 2 {
            return;
        }
        if current != i {
            current = i;
            c.ban = g.cut(g.id[&t]).1;
            c.memo.clear();
        }
        let delta = v.abs_diff(t);
        let Some(correction) = c.get(delta) else {
            return;
        };
        let fixed = 1 + usize::from(v != t) + correction.len();
        if fixed > cost + 1 {
            return;
        }
        divisors(primes, &mut ds);
        for &a in &ds {
            if a <= 1 || a > v / a {
                continue;
            }
            let b = v / a;
            // Small factors recur across the window. Probe the large factor
            // first; most cannot be represented by this register bank.
            let Some(mut z) = c.get(b) else { continue };
            if z.len() + fixed > cost + 1 {
                continue;
            }
            if a != b {
                let Some(x) = c.get(a) else { continue };
                z.extend(x);
            }
            if z.len() + fixed > cost + 1 {
                continue;
            }
            z.push(E::new(a, Mul, b));
            if delta != 0 {
                z.extend_from_slice(&correction);
                z.push(E::adjust(v, t));
            }
            if z.len() == 1 && g.val[g.id[&t]] == v && warm[g.id[&t] - g.base].a == a {
                continue;
            }
            let row = &mut options[i];
            row.push(z);
            if row.len() >= 64 {
                row.sort_by_key(Vec::len);
                row.truncate(24);
            }
        }
    });
    let (d, helpers) = choose(p, warm, h, &options);
    (d, total, helpers)
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn coverage_optimum() {
        for seed in 0..30 {
            let mut rows = vec![];
            for i in 0..10 {
                let mut row = vec![];
                for j in 0..6 {
                    let v = hash(seed + 100 * i + j);
                    row.push(OptionRow {
                        mask: v as u32 % 256,
                        gain: 1 + (v >> 37) as i32 % 5,
                        index: j as usize,
                    })
                }
                row.sort_by_key(|r| Reverse(r.gain));
                rows.push(row);
            }
            let opt = (0u32..256)
                .map(|m| {
                    rows.iter()
                        .map(|r| {
                            r.iter()
                                .filter(|o| o.mask & !m == 0)
                                .map(|o| o.gain)
                                .max()
                                .unwrap_or(0)
                        })
                        .sum::<i32>()
                        - m.count_ones() as i32
                })
                .max()
                .unwrap();
            assert_eq!(solve(&rows, 8).0, opt);
        }
    }
}
