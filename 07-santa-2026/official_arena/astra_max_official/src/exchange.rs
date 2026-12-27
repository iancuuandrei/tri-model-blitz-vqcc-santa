use super::*;
use neon_gen2_evolve::{
    dag::NodeKind,
    ir::{FxHashMap, fx_hashmap_cap},
};
use std::cmp::Reverse;

// A stored edge a op b = h can also be traversed backwards to rederive
// either endpoint. Price a proposed new h against the number of old
// instructions actually killed, not simply the number of incident edges.
#[derive(Clone, Copy, Debug)]
struct Edge {
    a: usize,
    b: usize,
    op: Op,
}
fn insert(map: &mut FxHashMap<u64, Vec<Edge>>, key: u64, e: Edge, create: bool) {
    if create {
        map.entry(key).or_default().push(e);
    } else if let Some(bucket) = map.get_mut(&key) {
        bucket.push(e);
    }
}
fn moves(g: &Dag, p: &Puzzle) -> Vec<(usize, Edge, Vec<(usize, Edge)>)> {
    let n = g.nodes.len();
    let mut ordinary = vec![true; n];
    let mut fan = vec![0usize; n];
    for &t in &p.targets {
        ordinary[g.get(t).unwrap()] = false
    }
    for (i, node) in g.nodes.iter().enumerate() {
        if let NodeKind::Op { a, b, .. } = node.kind {
            fan[a] += 1;
            if b != a {
                fan[b] += 1;
            }
        } else {
            ordinary[i] = false
        }
    }
    let mut price = vec![0; n];
    for (i, node) in g.nodes.iter().enumerate() {
        if let NodeKind::Op { a, b, .. } = node.kind {
            price[i] = 1;
            for k in [a, b] {
                if ordinary[k] && fan[k] == 1 {
                    price[i] += price[k]
                }
                if a == b {
                    break;
                }
            }
        }
    }
    // Only index helper values adjacent to a node with a removable input.
    let mut pool = fx_hashmap_cap(n * n);
    for pass in 0..2 {
        for (i, x) in g.nodes.iter().enumerate() {
            for (j, y) in g.nodes[..=i].iter().enumerate() {
                let useful = price[i] > 1 || price[j] > 1;
                if useful != (pass == 0) {
                    continue;
                }
                let (a, b) = if x.val >= y.val { (i, j) } else { (j, i) };
                let (l, r) = (g.nodes[a].val, g.nodes[b].val);
                for (v, op) in [
                    (l + r, Add),
                    (l - r, Sub),
                    (l.saturating_mul(r), Mul),
                    (if l % r == 0 { l / r } else { 0 }, Div),
                ] {
                    if v > 0 && v <= p.value_limit && !g.contains(v) {
                        insert(&mut pool, v, Edge { a, b, op }, useful);
                    }
                }
            }
        }
    }
    let mut proposals = vec![];
    for (_, bucket) in pool {
        if bucket.len() < 2 {
            continue;
        }
        for &seed in bucket.iter().take(36) {
            let mut replace = vec![];
            let mut potential = 0;
            for &Edge { a, b, op } in &bucket {
                if a == b {
                    continue;
                }
                let (ra, rb) = match op {
                    Add => (
                        Edge { a: n, b, op: Sub },
                        Edge {
                            a: n,
                            b: a,
                            op: Sub,
                        },
                    ),
                    Sub => (Edge { a: n, b, op: Add }, Edge { a, b: n, op: Sub }),
                    Mul => (
                        Edge { a: n, b, op: Div },
                        Edge {
                            a: n,
                            b: a,
                            op: Div,
                        },
                    ),
                    Div => (Edge { a: n, b, op: Mul }, Edge { a, b: n, op: Div }),
                };
                for (i, rule) in [(a, ra), (b, rb)] {
                    if i == seed.a || i == seed.b || price[i] <= 1 {
                        continue;
                    }
                    if replace.iter().any(|&(k, _)| k == i) {
                        continue;
                    }
                    if let NodeKind::Op { a: u, b: v, .. } = g.nodes[i].kind {
                        let other = if rule.a == n { rule.b } else { rule.a };
                        let mut savings = 0;
                        for k in [u, v] {
                            if ordinary[k]
                                && fan[k] == 1
                                && k != other
                                && k != seed.a
                                && k != seed.b
                            {
                                savings += price[k];
                            }
                            if u == v {
                                break;
                            }
                        }
                        if savings > 0 {
                            potential += savings;
                            replace.push((i, rule));
                        }
                    }
                    break;
                }
            }
            if potential >= 2 {
                proposals.push((potential, seed, replace));
            }
        }
    }
    proposals.sort_unstable_by_key(|e| Reverse(e.0));
    proposals
}
fn replay(g: &Dag, p: &Puzzle, seed: Edge, changes: &[(usize, Edge)]) -> Option<Dag> {
    let mut definitions: Vec<Option<Edge>> = g
        .nodes
        .iter()
        .map(|n| match n.kind {
            NodeKind::Op { op, a, b } => Some(Edge { a, b, op }),
            _ => None,
        })
        .collect();
    definitions.push(Some(seed));
    for &(k, e) in changes {
        definitions[k] = Some(e);
    }
    let mut h = Dag::new(&p.starting_values, p.value_limit);
    let mut mark = vec![0; definitions.len()];
    fn visit(
        i: usize,
        g: &Dag,
        h: &mut Dag,
        mark: &mut [usize],
        defs: &[Option<Edge>],
    ) -> Option<usize> {
        if mark[i] == usize::MAX {
            return None;
        }
        if mark[i] != 0 {
            return Some(mark[i] - 1);
        }
        mark[i] = usize::MAX;
        let id = if let Some(e) = defs[i] {
            let a = visit(e.a, g, h, mark, defs)?;
            let b = visit(e.b, g, h, mark, defs)?;
            h.add_op(e.op, a, b)?
        } else {
            h.get(g.nodes[i].val)?
        };
        if i < g.nodes.len() && g.nodes[i].val != h.nodes[id].val {
            return None;
        }
        mark[i] = id + 1;
        Some(id)
    }
    for &v in &p.targets {
        visit(g.get(v)?, g, &mut h, &mut mark, &definitions)?;
    }
    Some(h)
}
pub fn improve(p: &Puzzle, prog: &Program, rounds: usize) -> Program {
    let mut best = prog.clone();
    for _ in 0..rounds {
        let g = Dag::from_program(p, &best).unwrap().prune_dead(&p.targets);
        let mut improved = false;
        for (_, seed, rewrites) in moves(&g, p).into_iter().take(400) {
            if let Some(h) = replay(&g, p, seed, &rewrites)
                && h.op_count() < best.len()
                && let Some(v) = h.compile(p)
                && v.len() < best.len()
            {
                best = v;
                improved = true;
                break;
            }
        }
        if !improved {
            break;
        }
    }
    best
}
