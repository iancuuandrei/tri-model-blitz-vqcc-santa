//! Cross flat regions in the exact two-instruction neighborhood. An equal
//! length move can lower the use count of a second helper, so the next
//! move deletes both the helper and an otherwise private ancestor.
use super::*;
use crate::lns::Counts;
struct Move {
    rank: i32,
    t: V,
    patch: [Step; 3],
    n: usize,
    tag: V,
}
fn tag(s: Step) -> V {
    mix(s.z ^ mix(s.a) ^ mix(s.b).rotate_left(21) ^ s.op as V)
}
fn equivalent(a: Step, b: Step) -> bool {
    a == b || (a.op == b.op && (a.op == b'+' || a.op == b'*') && a.a == b.b && a.b == b.a)
}
fn spread(idx: &Index, x: V) -> i32 {
    let mut pos = idx.buckets[slot(x, idx.mask)];
    let mut k = 0;
    while pos != 0 {
        let r = idx.pairs[pos as usize - 1];
        if r.z == x {
            k += 1;
            if k >= 6 {
                break;
            }
        }
        pos = r.next;
    }
    k
}
fn candidates(
    p: &Puzzle,
    g: &Graph,
    idx: &Index,
    rng: &mut V,
    jump: bool,
    tabu: &Set,
    triples: bool,
) -> Vec<Move> {
    let mut out = Vec::new();
    let n = g.s.len();
    let mut order = (0..n).collect::<Vec<_>>();
    for j in 0..n {
        let k = (rnd(rng) as usize) % (j + 1);
        order.swap(k, j)
    }
    for &i in &order {
        if i < g.n {
            continue;
        }
        let c = g.cut(&[i]);
        let t = g.s[i].z;
        let mut pos = idx.buckets[slot(t, idx.mask)];
        while pos != 0 {
            let r = idx.pairs[pos as usize - 1];
            pos = r.next;
            let (a, b) = (r.a as usize, r.b as usize);
            if r.z != t || c.blocked[a] || c.blocked[b] {
                continue;
            }
            let e = Step::new(g.s[a].z, r.op, g.s[b].z, t);
            let key = tag(e);
            if equivalent(g.s[i], e) || tabu.contains(&key) {
                continue;
            }
            let rank = 1000 * (c.saved as i32 - 1) + (rnd(rng) % 64) as i32;
            out.push(Move {
                rank,
                t,
                n: 1,
                patch: [e, Step::default(), Step::default()],
                tag: key,
            });
        }
        if c.saved < 2 && (!jump || (rnd(rng) & 3) != 0) {
            continue;
        }
        let mut found = 0;
        for &a in &order {
            if c.blocked[a] {
                continue;
            }
            let Some([h, e]) = idx.inverse(g, &c, t, g.s[a].z, p.l) else {
                continue;
            };
            if g.ids.contains_key(&h.z) || equivalent(g.s[i], e) {
                continue;
            }
            let key = tag(e);
            if tabu.contains(&key) || tabu.contains(&mix(h.z)) {
                continue;
            }
            let reuse = spread(idx, h.z).saturating_sub(2).max(0);
            let rank = 1000 * (c.saved as i32 - 2) + 10 * reuse + (rnd(rng) % 64) as i32;
            out.push(Move {
                rank,
                t,
                n: 2,
                patch: [h, e, Step::default()],
                tag: key,
            });
            found += 1;
            if found == 5 {
                break;
            }
        }
        if triples && c.saved >= 3 {
            // The two branches share a cut but may use any surviving value.
            // Prefer a new intermediate that also occurs in other equations.
            let mut tried = 0;
            let mut add = |x: Step, y: Step, z: Step, k: V| {
                if tried >= 4
                    || g.ids.contains_key(&x.z)
                    || g.ids.contains_key(&y.z)
                    || equivalent(g.s[i], z)
                    || x.z == y.z
                    || tabu.contains(&tag(z))
                    || tabu.contains(&mix(x.z))
                {
                    return;
                }
                let reuse = (spread(idx, x.z) + spread(idx, y.z) - 4).max(0);
                let rank = 1000 * (c.saved as i32 - 3) + 10 * reuse + (k % 96) as i32;
                out.push(Move {
                    rank,
                    t,
                    n: 3,
                    patch: [x, y, z],
                    tag: tag(z),
                });
                tried += 1;
            };
            for &a in &order {
                if c.blocked[a] {
                    continue;
                }
                let m = g.s[a].z;
                if m < 2 || m >= t || t % m == 0 {
                    continue;
                }
                let rem = t % m;
                for (q, r) in [(t / m, rem), (t / m + 1, m - rem)] {
                    if q < 2 || m * q > p.l {
                        continue;
                    }
                    let z = Step::new(q * m, if q * m < t { b'+' } else { b'-' }, r, t);
                    let y = Step::new(m, b'*', q, m * q);
                    if let Some(&j) = g.ids.get(&r)
                        && !c.blocked[j]
                        && let Some(x) = idx.get(g, &c, q)
                    {
                        add(x, y, z, rnd(rng));
                    }
                    if let Some(&j) = g.ids.get(&q)
                        && !c.blocked[j]
                        && let Some(x) = idx.get(g, &c, r)
                    {
                        add(x, y, z, rnd(rng));
                    }
                }
            }
            let len = idx.pairs.len();
            if len > 0 {
                let offset = rnd(rng) as usize % len;
                let stride = (rnd(rng) as usize % len) | 1;
                for j in 0..(2 * n).min(len) {
                    let r = idx.pairs[(offset + j * stride) % len];
                    if c.blocked[r.a as usize] || c.blocked[r.b as usize] || r.z == t {
                        continue;
                    }
                    if let Some([y, z]) = idx.inverse(g, &c, t, r.z, p.l) {
                        add(
                            Step::new(g.s[r.a as usize].z, r.op, g.s[r.b as usize].z, r.z),
                            y,
                            z,
                            rnd(rng),
                        )
                    }
                }
            }
        }
    }
    out.sort_unstable_by_key(|m| std::cmp::Reverse(m.rank));
    out
}
pub fn run(p: &Puzzle, start: &Prog, rounds: usize, width: usize, seed: V) -> (Prog, Counts) {
    explore(p, start, rounds, width, seed, false)
}
pub fn explore(
    p: &Puzzle,
    start: &Prog,
    rounds: usize,
    width: usize,
    seed: V,
    triples: bool,
) -> (Prog, Counts) {
    let mut best = start.clone();
    let mut active = best.clone();
    let mut rng = mix(seed + p.idx as V);
    let mut g = Graph::compact(p, &decode(p, &best).unwrap());
    let mut stats = Counts::default();
    let mut tabu = Set::default();
    let mut stale = 0;
    for epoch in 0..rounds {
        if stale >= 6 || (epoch > 0 && epoch % 10 == 0) {
            g = Graph::compact(p, &decode(p, &best).unwrap());
            active = best.clone();
            stale = 0;
            if epoch % 20 == 0 {
                tabu.clear()
            }
        }
        let jump = stale >= 2 && epoch % 3 == 2 && epoch + 1 < rounds;
        let idx = Index::new(&g, p.l);
        let moves = candidates(p, &g, &idx, &mut rng, jump, &tabu, triples);
        let before = best.len();
        let mut sides = 0;
        let mut tried = 0;
        for m in moves {
            let Some(&j) = g.ids.get(&m.t) else { continue };
            if m.patch[..m.n - 1].iter().any(|e| g.ids.contains_key(&e.z)) {
                continue;
            }
            let cut = g.cut(&[j]);
            if cut.saved <= m.n {
                if epoch + 1 >= rounds || tried >= width * 3 || sides >= width {
                    continue;
                }
                if cut.saved < m.n && (!jump || active.len() > best.len()) {
                    continue;
                }
                tried += 1;
            }
            stats.calls += 1;
            let Some(h) = g.patch(p, &cut, &m.patch[..m.n]) else {
                continue;
            };
            let cap = (best.len() + usize::from(jump)).max(active.len());
            if h.len() > cap {
                continue;
            }
            let Some(prog) = h.allocate(48, h.len() < active.len(), cap) else {
                continue;
            };
            if prog.len() > active.len() {
                stats.jumps += 1
            }
            if prog.len() >= active.len() {
                sides += 1
            }
            tabu.insert(tag(g.s[j]));
            tabu.insert(m.tag);
            for e in &m.patch[..m.n - 1] {
                tabu.insert(mix(e.z));
            }
            active = prog;
            g = h;
            if active.len() < best.len() {
                best = active.clone();
                stats.changes += 1;
            }
        }
        if epoch % 4 == 3 || epoch + 1 == rounds {
            let v = crate::egraph::compress(p, &active, 1);
            if v.len() < active.len() {
                g = Graph::compact(p, &decode(p, &v).unwrap());
                active = v
            }
            if active.len() < best.len() {
                stats.changes += 1;
                best = active.clone()
            }
        }
        if best.len() < before {
            stale = 0
        } else {
            stale += 1
        }
    }
    (best, stats)
}
