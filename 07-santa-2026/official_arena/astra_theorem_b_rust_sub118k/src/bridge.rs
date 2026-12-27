//! Enumerate reversible identities linking a new helper to old classes.
//! Test all single omissions in parallel before pricing combinations.
use super::*;
#[derive(Default)]
struct Candidates {
    first: Map<Rule>,
    alternatives: Map<Vec<Rule>>,
}
impl Candidates {
    fn insert(&mut self, v: V, e: Rule, g: &Graph) {
        if g.ids.contains_key(&v) {
            return;
        }
        if let Some(&f) = self.first.get(&v) {
            self.alternatives
                .entry(v)
                .or_insert_with(|| vec![f])
                .push(e)
        } else {
            self.first.insert(v, e);
        }
    }
}
fn reverse(r: Rule, mut emit: impl FnMut(Rule)) {
    let Rule { a, b, z, op } = r;
    if a == b {
        return;
    }
    let mut add = |a, op, b, z| emit(Rule { a, b, z, op });
    match op {
        b'+' => {
            add(z, b'-', b, a);
            add(z, b'-', a, b)
        }
        b'-' => {
            add(z, b'+', b, a);
            add(a, b'-', z, b)
        }
        b'*' => {
            add(z, b'/', b, a);
            add(z, b'/', a, b)
        }
        b'/' => {
            add(z, b'*', b, a);
            add(a, b'/', z, b)
        }
        _ => unreachable!(),
    }
}
pub fn improve(
    p: &Puzzle,
    start: &Prog,
    rounds: usize,
    limit: usize,
    seed: V,
) -> (Prog, crate::lns::Counts) {
    let mut best = start.clone();
    let mut stats = crate::lns::Counts::default();
    for round in 0..rounds {
        let g = Graph::compact(p, &decode(p, &best).unwrap());
        let mut a = Arena::new(p, &g, &[], false);
        let mut candidates = Candidates::default();
        let n = g.s.len();
        let mut price = vec![0usize; n];
        for i in g.n..n {
            price[i] = g.cut(&[i]).saved.saturating_sub(1)
        }
        candidates.first.reserve(n * n * 2);
        for i in 0..n {
            for j in 0..=i {
                let (x, y) = (g.s[i].z, g.s[j].z);
                let (u, v) = if x >= y { (i, j) } else { (j, i) };
                let mut emit = |z, op| {
                    if z > 0 && z <= p.l {
                        candidates.insert(
                            z,
                            Rule {
                                a: u,
                                b: v,
                                op,
                                z: n,
                            },
                            &g,
                        );
                    }
                };
                emit(x + y, b'+');
                emit(x.abs_diff(y), b'-');
                emit(x.saturating_mul(y), b'*');
                if x.max(y) % x.min(y) == 0 {
                    emit(x.max(y) / x.min(y), b'/')
                }
            }
        }
        let mut list = Vec::new();
        for (v, edges) in candidates.alternatives {
            let mut possible = vec![];
            for &r in &edges {
                reverse(r, |e| {
                    if price[e.z] > 0 && !possible.contains(&e.z) {
                        possible.push(e.z)
                    }
                });
            }
            if possible.len() < 2 {
                continue;
            }
            // A successful bridge needs a way to enter from a surviving pair.
            // Rank by the second and later replacements, discounting single
            // large cones which an ordinary single-target search can visit.
            let sum = possible.iter().map(|&i| price[i].min(4)).sum::<usize>();
            let score = sum + 2 * possible.len() + edges.len().min(9);
            list.push((
                std::cmp::Reverse(score),
                mix(v ^ seed ^ round as V),
                v,
                edges,
            ));
        }
        list.sort_unstable_by_key(|r| (r.0, r.1));
        let base_len = a.rules.len();
        let before = best.len();
        let mut rare: Vec<V> = Vec::new();
        for (_, _, h, edges) in list.into_iter().take(limit) {
            a.values.truncate(n);
            a.rules.truncate(base_len);
            a.values.push(h);
            for r in edges {
                a.rules.push(r);
                reverse(r, |e| {
                    if e.z >= g.n {
                        a.rules.push(e)
                    }
                })
            }
            let mut free = a.removable(&g);
            if free.len() < 2 {
                continue;
            }
            stats.calls += 1;
            free.sort_unstable_by_key(|&i| std::cmp::Reverse((g.uses[i], price[i], i)));
            let mut ex = Extract {
                arena: &a,
                p,
                g: &g,
                best: None,
                limit: best.len(),
                spent: 0,
            };
            ex.branch(&free, &mut vec![false; n], 0);
            if let Some(v) = ex.best {
                stats.changes += 1;
                best = v;
                if before - best.len() >= 3 {
                    break;
                }
            } else if rare.len() < 10 {
                rare.push(h)
            }
        }
        // Some substitutions require two new helpers to be present together.
        // Generate all binary equations on the selected extension and repeat
        // the exclusion proof, always counting both new producers.
        if rare.len() >= 2 {
            let ext = rare
                .into_iter()
                .map(|z| Step {
                    z,
                    ..Default::default()
                })
                .collect::<Vec<_>>();
            let pool = Arena::new(p, &g, &[ext], true);
            let mut free = pool.removable(&g);
            free.sort_unstable_by_key(|&i| std::cmp::Reverse((price[i], i)));
            if !free.is_empty() {
                let mut ex = Extract {
                    arena: &pool,
                    p,
                    g: &g,
                    best: None,
                    limit: best.len(),
                    spent: 0,
                };
                ex.branch(&free, &mut vec![false; n], 0);
                if let Some(v) = ex.best {
                    best = v;
                    stats.changes += 1
                }
            }
        }
        if before == best.len() {
            break;
        }
    }
    (best, stats)
}
