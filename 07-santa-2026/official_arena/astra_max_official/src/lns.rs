use super::*;
use beam::{Rule, Table};
use neon_gen2_evolve::dag::NodeKind;
use std::cmp::Reverse;
fn evaluate(g: &Dag, p: &Puzzle) -> (Vec<bool>, Vec<usize>, Vec<usize>) {
    let mut target = vec![false; g.nodes.len()];
    let mut fan = vec![0; g.nodes.len()];
    for &v in &p.targets {
        target[g.get(v).unwrap()] = true;
    }
    for n in &g.nodes {
        if let NodeKind::Op { a, b, .. } = n.kind {
            fan[a] += 1;
            if b != a {
                fan[b] += 1;
            }
        }
    }
    let mut cost = vec![0; g.nodes.len()];
    for (i, n) in g.nodes.iter().enumerate() {
        if let NodeKind::Op { a, b, .. } = n.kind {
            cost[i] = 1;
            if fan[a] == 1 && !target[a] {
                cost[i] += cost[a]
            }
            if a != b && fan[b] == 1 && !target[b] {
                cost[i] += cost[b]
            }
        }
    }
    (target, fan, cost)
}
fn rebuild(g: &Dag, p: &Puzzle, desc: &[bool], dead: &[bool], steps: &[Rule]) -> Option<Dag> {
    let mut h = Dag::new(&p.starting_values, p.value_limit);
    for after in [false, true] {
        if after {
            beam::apply(&mut h, steps)?;
        }
        for (i, n) in g.nodes.iter().enumerate() {
            if dead[i] || desc[i] != after {
                continue;
            }
            if let NodeKind::Op { op, a, b } = n.kind {
                h.add_op_vals(op, g.nodes[a].val, g.nodes[b].val)?;
            }
        }
    }
    if p.targets.iter().any(|&v| !h.contains(v)) {
        return None;
    }
    Some(h.prune_dead(&p.targets))
}
fn cut(g: &Dag, target: &[bool], fan: &[usize], i: usize) -> (Vec<bool>, Vec<bool>, usize) {
    let mut desc = vec![false; g.nodes.len()];
    let mut dead = desc.clone();
    dead[i] = true;
    desc[i] = true;
    for (j, n) in g.nodes.iter().enumerate().skip(i + 1) {
        if let NodeKind::Op { a, b, .. } = n.kind {
            desc[j] = desc[a] || desc[b]
        }
    }
    let mut f = fan.to_vec();
    let mut size = 0;
    for j in (0..=i).rev() {
        if !dead[j] {
            continue;
        }
        if let NodeKind::Op { a, b, .. } = g.nodes[j].kind {
            size += 1;
            for k in [a, b] {
                f[k] -= 1;
                if f[k] == 0 && !target[k] && matches!(g.nodes[k].kind, NodeKind::Op { .. }) {
                    dead[k] = true;
                }
                if a == b {
                    break;
                }
            }
        }
    }
    (desc, dead, size)
}
pub fn improve(
    p: &Puzzle,
    prog: &Program,
    rounds: usize,
    width: usize,
    cap: usize,
    rng: &mut Rng,
) -> Program {
    let mut best = prog.clone();
    let mut g = Dag::from_program(p, prog).unwrap().prune_dead(&p.targets);
    for pass in 0..rounds {
        let (target, fan, cost) = evaluate(&g, p);
        let mut order = vec![];
        for (i, n) in g.nodes.iter().enumerate() {
            if cost[i] >= 2 && (target[i] || fan[i] != 1 || cost[i] >= 3) {
                let merit = cost[i] as i32 * 8 - (64 - n.val.leading_zeros()) as i32;
                order.push((merit + rng.gen_range(10) as i32, n.val));
            }
        }
        order.sort_unstable_by_key(|e| Reverse(e.0));
        let mut changed = false;
        for (_, v) in order {
            let Some(i) = g.get(v) else { continue };
            let (target, fan, cost) = evaluate(&g, p);
            if cost[i] < 2 {
                continue;
            }
            let (desc, dead, size) = cut(&g, &target, &fan, i);
            if size < 2 {
                continue;
            }
            let mut s = vec![];
            for (j, node) in g.nodes.iter().enumerate() {
                if !dead[j] && !desc[j] {
                    s.push(node.val);
                }
            }
            if s.len() > cap {
                s.sort_unstable();
                let tail = &mut s[cap * 4 / 5..];
                if pass % 2 == 0 {
                    tail.sort_unstable_by_key(|a| a.abs_diff(v))
                } else {
                    rng.shuffle(tail);
                }
                s.truncate(cap);
            }
            let tab = Table::new(s, p.value_limit);
            let tie = pass + 1 < rounds && rng.gen_range(5) == 0;
            let mut max = size - 1 + tie as usize;
            let mut alt = None;
            if size >= 3 && target[i] && structure::family(p) != structure::Family::Independent {
                let prev: Vec<_> = p
                    .targets
                    .iter()
                    .copied()
                    .filter(|&x| {
                        let k = g.get(x).unwrap();
                        !dead[k] && !desc[k]
                    })
                    .collect();
                alt = structure::bridge(&tab, &prev, v, p.value_limit, max);
                if let Some(q) = &alt {
                    max = q.len().saturating_sub(1);
                }
            }
            if max >= 3
                && width >= 9
                && v < (1 << 34)
                && let Some(s) = tab.mitm3(v)
            {
                max = s.len().saturating_sub(1);
                alt = Some(s);
            }
            let mut steps = tab.solve(v, width, max).or(alt);
            if width >= 12 && size >= 5 && v >= 1 << 23 && (target[i] || fan[i] > 1) {
                let cap = steps.as_ref().map_or(max, |q| q.len().saturating_sub(1));
                if let Some(q) = tab.displaced(v, cap) {
                    steps = Some(q)
                }
            }
            let Some(steps) = steps else { continue };
            let Some(h) = rebuild(&g, p, &desc, &dead, &steps) else {
                continue;
            };
            if h.op_count() > best.len() {
                continue;
            }
            if let Some(q) = h.compile(p) {
                if q.len() < best.len() || (tie && q.len() == best.len()) {
                    changed |= q.len() < best.len();
                    best = q;
                    g = h;
                }
            }
        }
        if !changed && pass >= 2 {
            break;
        }
    }
    best
}
