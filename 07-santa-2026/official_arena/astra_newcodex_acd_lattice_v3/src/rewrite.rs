//! Alternative derivations, shared intermediates, and windows inside a cone.
use crate::{dag::*, local::Atlas, relations::apply_best};
use referee::{Op, Op::*, Puzzle};

#[derive(Clone, Copy)]
struct Rule {
    a: usize,
    b: usize,
    z: usize,
    op: Op,
}

// Removing a helper need not be visible as a single peephole. Saturate all
// one-instruction rules whose operands and outputs are already in the graph.
// A seed-to-output proof is acyclic by construction even for reciprocal rules.
struct Closure<'a> {
    g: &'a Graph,
    users: Vec<Vec<Rule>>,
    target_count: usize,
}
impl<'a> Closure<'a> {
    fn new(g: &'a Graph, limit: u64) -> Self {
        let mut users = vec![vec![]; g.val.len()];
        let mut insert = |a: usize, b: usize, v: u64, op: Op| {
            if let Some(&z) = g.id.get(&v)
                && z >= g.base
                && a != z
                && b != z
            {
                let r = Rule { a, b, z, op };
                users[a].push(r);
                if a != b {
                    users[b].push(r)
                }
            }
        };
        for (i, &x) in g.val.iter().enumerate() {
            for (j, &y) in g.val[..=i].iter().enumerate() {
                insert(i, j, x + y, Add);
                if x > y {
                    insert(i, j, x - y, Sub)
                }
                if y > x {
                    insert(j, i, y - x, Sub)
                }
                if x as u128 * y as u128 <= limit as u128 {
                    insert(i, j, x * y, Mul)
                }
                if x % y == 0 {
                    insert(i, j, x / y, Div)
                }
                if y % x == 0 {
                    insert(j, i, y / x, Div)
                }
            }
        }
        let target_count = g.target[g.base..].iter().filter(|&&b| b).count();
        Self {
            g,
            users,
            target_count,
        }
    }
    fn prove(
        &self,
        ban: &[bool],
        proof: &mut Vec<Rule>,
        seen: &mut [bool],
        queue: &mut Vec<usize>,
    ) -> bool {
        seen.fill(false);
        queue.clear();
        proof.clear();
        queue.extend(0..self.g.base);
        seen[..self.g.base].fill(true);
        let mut n = self.target_count;
        let mut pos = 0;
        while pos < queue.len() && n > 0 {
            let i = queue[pos];
            pos += 1;
            for &r in &self.users[i] {
                if seen[r.z] || ban[r.z] || !seen[r.a] || !seen[r.b] {
                    continue;
                }
                proof.push(r);
                seen[r.z] = true;
                queue.push(r.z);
                n -= usize::from(self.g.target[r.z]);
            }
        }
        n == 0
    }
}
pub fn saturate(p: &Puzzle, d: &mut Plan, trials: usize) {
    let g = Graph::new(p, d);
    let cl = Closure::new(&g, p.value_limit);
    let mut ids: Vec<_> = (g.base..g.val.len()).filter(|&i| !g.target[i]).collect();
    let mut proof = vec![];
    let mut seen = vec![false; g.val.len()];
    let mut queue = vec![];
    for trial in 0..trials {
        let mut ban = vec![false; g.val.len()];
        let mut removed = 0;
        match trial {
            0 => ids.reverse(),
            1 => ids.reverse(),
            _ => ids.sort_unstable_by_key(|&i| hash(g.val[i] ^ hash(trial as u64))),
        }
        for &i in &ids {
            ban[i] = true;
            if cl.prove(&ban, &mut proof, &mut seen, &mut queue) {
                removed += 1
            } else {
                ban[i] = false
            }
        }
        if removed == 0 {
            break;
        }
        if cl.prove(&ban, &mut proof, &mut seen, &mut queue) {
            let mut selected = vec![None; g.val.len()];
            for r in &proof {
                selected[r.z] = Some(E::new(g.val[r.a], r.op, g.val[r.b]));
            }
            let q: Plan = selected.iter().flatten().copied().collect();
            if let Some(new) = trim(p, &q)
                && new.len() < d.len()
            {
                *d = new;
            }
        }
    }
}

fn descendants(g: &Graph, i: usize) -> Vec<bool> {
    let mut ban = vec![false; g.val.len()];
    ban[i] = true;
    for k in i + 1..g.val.len() {
        let [a, b] = g.inputs[k];
        ban[k] = ban[a] || ban[b];
    }
    ban
}
// Legal sub-cuts of a three-instruction window. Retain all older private
// ancestors as possible inputs. Full-cone rewrites alone cannot use these.
fn subcuts(g: &Graph, i: usize) -> Vec<Vec<usize>> {
    let mut cuts = vec![vec![i]];
    let mut pos = 0;
    while pos < cuts.len() {
        let set = &cuts[pos];
        pos += 1;
        if set.len() >= 3 {
            continue;
        }
        let mut add = vec![];
        for &j in set {
            for u in g.inputs[j] {
                if u < g.base || set.contains(&u) || g.uses[u] > 4 {
                    continue;
                }
                let internal = set
                    .iter()
                    .map(|&k| g.inputs[k].iter().filter(|&&a| a == u).count())
                    .sum::<usize>();
                if internal == g.uses[u] {
                    let mut q = set.clone();
                    q.push(u);
                    q.sort_unstable();
                    if !cuts.contains(&q) && !add.contains(&q) {
                        add.push(q)
                    }
                }
            }
        }
        cuts.extend(add);
    }
    cuts
}
pub fn windows(p: &Puzzle, d: &mut Plan) {
    let g = Graph::new(p, d);
    let atlas = Atlas::new(&g.val, p.value_limit);
    let mut pool: Map<Vec<[E; 2]>> = Map::default();
    let mut fixes = vec![];
    for i in g.base..g.val.len() {
        let cuts = subcuts(&g, i);
        if cuts.len() == 1 {
            continue;
        }
        let v = g.val[i];
        let mut ban = descendants(&g, i);
        for cut in cuts[1..].iter().rev() {
            for &u in cut {
                ban[u] = true;
            }
            if let Some(e) = atlas.one(v, &g.val, &ban) {
                fixes.push(((cut.len() - 1) as isize, vec![e]));
            } else if cut.len() == 3 {
                if let Some(z) = atlas.two(v, &g.val, &ban, p.value_limit) {
                    fixes.push((1, z));
                }
            } else {
                for (j, &x) in g.val.iter().enumerate() {
                    if ban[j] {
                        continue;
                    }
                    let mut add = |u: u64, e: E| {
                        if u == 0 || g.id.contains_key(&u) || u > p.value_limit {
                            return;
                        }
                        if let Some(t) = atlas.one(u, &g.val, &ban) {
                            let z = pool.entry(u).or_default();
                            if z.last().is_none_or(|a| a[1].v != v) {
                                z.push([t, e]);
                            }
                        }
                    };
                    if v > x {
                        add(v - x, E::new(v - x, Add, x));
                    }
                    if x > v {
                        add(x - v, E::new(x, Sub, x - v));
                    }
                    add(v + x, E::new(v + x, Sub, x));
                    if v % x == 0 {
                        add(v / x, E::new(v / x, Mul, x));
                    }
                    if (v as u128) * (x as u128) <= p.value_limit as u128 {
                        add(v * x, E::new(v * x, Div, x));
                    }
                }
            }
            for &u in cut {
                ban[u] = u == i;
            }
        }
    }
    let mut sorted: Vec<_> = pool.into_iter().filter(|(_, r)| r.len() > 1).collect();
    sorted.sort_by_key(|&(u, ref r)| (std::cmp::Reverse(r.len()), u));
    for (_, r) in sorted.into_iter().take(400) {
        let mut z = vec![r[0][0]];
        z.extend(r.iter().map(|a| a[1]));
        fixes.push(((r.len() - 1) as isize, z));
    }
    apply_best(p, d, fixes);
}

// Two outer inverse operations, followed by an exact two-operation query.
// Candidate inner values are screened with a bounded register dictionary.
pub fn affine(p: &Puzzle, d: &mut Plan, h: &crate::relations::Helpers) {
    let g = &h.g;
    let mut fixes = vec![];
    let mut f = None;
    for i in (g.base..g.val.len()).rev() {
        let (cost, blocked) = g.cut(i);
        if cost < 5 {
            continue;
        }
        let filter = f.get_or_insert_with(|| crate::bank::Filter::new(h));
        let v = g.val[i];
        let mut budget = 100;
        'outer: for (j, &last) in g.val.iter().enumerate() {
            if blocked[j] {
                continue;
            }
            for w in [v + last, v.abs_diff(last)] {
                if w == 0 || w > p.value_limit {
                    continue;
                }
                let end = if last > v && w == last - v {
                    E::new(last, Sub, w)
                } else {
                    E::adjust(w, v)
                };
                for (k, &a) in g.val.iter().enumerate() {
                    if blocked[k] || a <= 1 || w % a != 0 {
                        continue;
                    }
                    let x = w / a;
                    if x == v || x == w || !filter.has(x) {
                        continue;
                    }
                    budget -= 1;
                    if let Some(mut q) = h.atlas.cheap(x, &g.val, &blocked, p.value_limit) {
                        q.push(E::new(a, Mul, x));
                        q.push(end);
                        fixes.push(((cost - q.len()) as isize, q));
                        break 'outer;
                    }
                    if budget == 0 {
                        break 'outer;
                    }
                }
            }
        }
    }
    apply_best(p, d, fixes);
}

pub fn refine(p: &Puzzle, pr: &referee::Program) -> Option<referee::Program> {
    let mut d = lift(p, pr);
    let mut best = None;
    let mut len = pr.len();
    let mut check = |d: &Plan| {
        if let Some(q) = compile(p, d, len) {
            len = q.len();
            best = Some(q);
        }
    };
    windows(p, &mut d);
    check(&d);
    let h = crate::relations::Helpers::new(p, &d);
    affine(p, &mut d, &h);
    check(&d);
    for pass in 0..3 {
        let start = d.len();
        saturate(p, &mut d, 4);
        if pass == 0 || d.len() < start {
            windows(p, &mut d);
            crate::local::destroy(p, &mut d, hash(p.value_limit + pass));
        }
        check(&d);
        if start == d.len() {
            break;
        }
    }
    best
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn closure_avoids_circular_shortcuts() {
        let p = Puzzle {
            id: "local".into(),
            starting_values: vec![2, 3],
            targets: vec![5, 7, 10],
            value_limit: 100,
            family: None,
        };
        let mut d = vec![
            E::new(2, Add, 2),
            E::new(4, Add, 3),
            E::new(7, Sub, 2),
            E::new(5, Mul, 2),
        ];
        saturate(&p, &mut d, 2);
        assert_eq!(d.len(), 3);
        assert_eq!(compile(&p, &d, 4).unwrap().len(), 3);
    }
}
