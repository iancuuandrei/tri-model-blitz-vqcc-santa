use crate::data::*;
#[derive(Default, Debug)]
pub struct Counts {
    pub bank_before: usize,
    pub bank_after: usize,
    pub bucket: usize,
    pub gauss: usize,
    pub calls: usize,
    pub changes: usize,
    pub jumps: usize,
    pub accepted_hubs: usize,
    pub basis: usize,
    pub covered: usize,
    pub hubs: usize,
    pub bank: usize,
    pub shifts: usize,
    pub hits: usize,
}
use crate::{beam, dag::Graph, egraph, pool::*, repair};
use std::cmp::Reverse;
/// Return a legal, independent collection of operands. A cut excludes both
/// missing nodes and their descendants, even when crossing a target boundary.
fn operands(g: &Graph, c: &crate::dag::Cut, t: V, prev: Option<V>, seed: V) -> Vec<V> {
    let center = if bits(t) < 24 { 8 } else { 14 };
    let mut keys: Vec<_> =
        g.s.iter()
            .enumerate()
            .filter(|(i, _)| !c.blocked[*i])
            .map(|(i, e)| {
                let degree = g.uses[i].min(6) as i32;
                let small = bits(e.z).abs_diff(center) as i32;
                let mut rank = degree * 16 - small * 6 + (mix(seed ^ e.z) % 117) as i32;
                if Some(e.z) == prev {
                    rank += 2000
                }
                if i < g.n {
                    rank += 55
                }
                (Reverse(rank), e.z)
            })
            .collect();
    keys.sort_unstable();
    keys.iter().take(44).map(|&(_, v)| v).collect()
}
/// Force a new helper to pay for itself across two or more new consumers.
/// A candidate X satisfies e.g. Y=X+a and Z=X*b. The joint cut, rather
/// than independent node costs, prices shared dead ancestors exactly.
fn joint(p: &Puzzle, prog: &Prog, s: &mut Counts, seed: V, limit: usize) -> Prog {
    let mut g = Graph::compact(p, &decode(p, prog).unwrap());
    let mut best = prog.clone();
    let mut index: Map<Vec<Step>> = Map::default();
    let mut saved = vec![0; g.s.len()];
    let mut rank = vec![];
    for i in g.n..g.s.len() {
        let t = g.s[i].z;
        saved[i] = g.cut(&[i]).saved;
        if saved[i] < 2 && !g.goal[i] && g.uses[i] <= 1 {
            continue;
        }
        for e in &g.s {
            let a = e.z;
            if a == t {
                continue;
            }
            let mut add = |x: V, f: Step| {
                if x > p.l || x == 0 || g.ids.contains_key(&x) {
                    return;
                }
                let v = index.entry(x).or_default();
                if v.last().is_some_and(|q| q.z == t) {
                    return;
                }
                if v.len() == 1 {
                    rank.push(x)
                }
                if v.len() < 10 {
                    v.push(f)
                }
            };
            let x = t.abs_diff(a);
            if t > a {
                add(x, plus(x, a))
            } else {
                add(x, minus(a, x))
            }
            if a + t <= p.l {
                add(t + a, minus(t + a, a))
            }
            if a > 1 && t % a == 0 {
                add(t / a, mul(t / a, a))
            }
        }
    }
    rank.sort_by_cached_key(|&x| {
        let v = &index[&x];
        let val = v
            .iter()
            .map(|e| saved[g.ids[&e.z]].saturating_sub(1))
            .sum::<usize>();
        (Reverse(val.min(8) + v.len()), mix(x ^ seed))
    });
    let mut priced = 0;
    for x in rank {
        if priced >= limit {
            break;
        }
        if g.ids.contains_key(&x) {
            continue;
        }
        let mut edges = index[&x].clone();
        edges.retain(|e| {
            g.ids.contains_key(&e.z) && g.ids.contains_key(&if e.a == x { e.b } else { e.a })
        });
        let set: Vec<_> = edges.iter().map(|e| g.ids[&e.z]).collect();
        if set.len() < 2 {
            continue;
        }
        let c = g.cut(&set);
        if c.saved <= edges.len() + 1
            || edges
                .iter()
                .any(|e| c.blocked[g.ids[&if e.a == x { e.b } else { e.a }]])
        {
            continue;
        }
        priced += 1;
        s.calls += 1;
        let mut bank = operands(&g, &c, x, None, seed);
        if bank.is_empty() {
            continue;
        }
        let mut patch = None;
        // An existing edge between any two surviving values costs one op.
        for (i, e) in g.s.iter().enumerate() {
            if c.blocked[i] {
                continue;
            }
            let b = e.z;
            let ok = |a: V| g.ids.get(&a).is_some_and(|&j| !c.blocked[j]);
            let z = if x > b && ok(x - b) {
                Some(plus(x - b, b))
            } else if ok(x + b) {
                Some(minus(x + b, b))
            } else if x % b == 0 && ok(x / b) {
                Some(mul(x / b, b))
            } else if b % x == 0 && ok(b / x) {
                Some(div(b, b / x))
            } else {
                None
            };
            if let Some(q) = z {
                patch = Some(vec![q]);
                break;
            }
        }
        if patch.is_none() && c.saved >= edges.len() + 3 {
            bank.sort_unstable();
            let b = Pool::from(&bank, p.l);
            patch = if c.saved > edges.len() + 3 {
                b.three(x)
            } else {
                b.two(x)
            }
        }
        let Some(mut q) = patch else { continue };
        q.extend(edges);
        if let Some(h) = g.patch(p, &c, &q)
            && let Some(v) = h.allocate(48, true, best.len() - 1)
            && decode(p, &v).is_some()
        {
            best = v;
            g = h;
            s.changes += 1;
            s.accepted_hubs += 1;
        }
    }
    best
}
/// Destroy single and paired cones, then replan the lost roots. A shared
/// helper can have a lower joint removal cost than its two individual cuts.
/// Use equal-cost alternatives transiently, but publish only strict wins.
pub fn optimize(
    p: &Puzzle,
    start: &Prog,
    s: &mut Counts,
    mut seed: V,
    width: usize,
    rounds: usize,
) -> Prog {
    if start.len() <= p.required() {
        return start.clone();
    }
    let mut best = start.clone();
    seed = mix(seed ^ p.idx as V);
    let rich = matches!(p.family.as_str(), "indep" | "mixed" | "dag_big");
    let mut g = Graph::compact(p, &decode(p, start).unwrap());
    for r in 0..rounds {
        let side = r + 1 < rounds;
        let mut jobs = vec![];
        for i in g.n..g.s.len() {
            let c = g.cut(&[i]);
            if c.saved < 3 {
                continue;
            }
            let v = g.s[i].z;
            let excess = 7 * c.saved as i32 - bits(v) as i32;
            let w = excess * 3 + (g.goal[i] as i32) * 3 + (rnd(&mut seed) % 23) as i32;
            jobs.push((Reverse(w), v))
        }
        jobs.sort_unstable();
        let k = if rich { width * 3 + 3 } else { width + 2 };
        let mut changes = 0;
        for (j, &(_, t)) in jobs.iter().take(k).enumerate() {
            let Some(&i) = g.ids.get(&t) else { continue };
            let mut roots = vec![i];
            if j % 5 == 4 && jobs.len() > 1 {
                let b = jobs[rnd(&mut seed) as usize % jobs.len()].1;
                if let Some(&l) = g.ids.get(&b).filter(|&&l| l != i) {
                    roots.push(l)
                }
            }
            let c = g.cut(&roots);
            let max = c.saved + usize::from(side) - 1;
            if max < 2 {
                continue;
            }
            let prev =
                p.t.iter()
                    .rev()
                    .copied()
                    .find(|&x| x < t && !c.blocked[g.ids[&x]]);
            let live = operands(&g, &c, t, prev, rnd(&mut seed));
            let mut bank = Pool::from(&live, p.l);
            s.bank = s.bank.max(live.len());
            let mut patch = vec![];
            let mut solved = true;
            for (j, &a) in roots.iter().enumerate() {
                let x = g.s[a].z;
                s.calls += 1;
                let bound = (max - patch.len()).min(13);
                let Some(v) = beam::solve(
                    &bank,
                    x,
                    if j == 0 { prev } else { None },
                    bound,
                    width,
                    false,
                    s,
                ) else {
                    solved = false;
                    break;
                };
                if patch.len() + v.len() > max {
                    solved = false;
                    break;
                }
                for e in v {
                    if bank.live.len() < 44 {
                        bank.add(e.z)
                    }
                    patch.push(e)
                }
            }
            if !solved || patch.is_empty() || (patch.len() == c.saved && changes >= 2) {
                continue;
            }
            let Some(h) = g.patch(p, &c, &patch) else {
                continue;
            };
            let cap = best.len() - usize::from(!side);
            if let Some(v) = h.allocate(48, true, cap)
                && decode(p, &v).is_some()
            {
                if v.len() < best.len() {
                    s.changes += 1;
                    best = v
                } else {
                    changes += 1
                }
                g = h;
            }
        }
        let q = joint(p, &best, s, seed, if rich { width * 3 } else { width });
        if q.len() < best.len() {
            best = q;
            g = Graph::compact(p, &decode(p, &best).unwrap())
        }
    }
    let (v, c) = egraph::bridge::improve(p, &best, 1, 16, seed);
    s.calls += c.calls;
    s.changes += c.changes;
    if v.len() < best.len() {
        best = v
    }
    let v = repair::shorten(p, &best, 1, 0);
    if v.len() < best.len() {
        s.changes += 1;
        best = v
    }
    best
}
