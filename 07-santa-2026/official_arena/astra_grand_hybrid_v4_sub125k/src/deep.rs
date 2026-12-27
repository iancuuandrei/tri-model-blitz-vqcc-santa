//! Build multiple 2- and 3-instruction choices per displaced value,
//! including equal-cost alternatives. Two replacements can jointly
//! retire an old shared helper without ever sharing a *new* helper.
use super::*;
use crate::pivot;
fn append(
    g: &Graph,
    c: &Cut,
    d: &Dict,
    t: V,
    trail: &[Step],
    leaves: &[usize],
    out: &mut Vec<Vec<Step>>,
    limit: usize,
) {
    if out.len() >= limit {
        return;
    }
    let mut recipe = Vec::new();
    for &leaf in leaves {
        let w = d.values[leaf];
        if leaf < g.s.len() {
            if c.blocked[leaf] {
                return;
            }
        } else if c.blocked[w.prev as usize] || c.blocked[w.b as usize] {
            return;
        }
        d.emit(leaf, &mut recipe);
    }
    recipe.extend_from_slice(trail);
    if recipe.len() > 3
        || recipe.last().unwrap().z != t
        || recipe[..recipe.len() - 1]
            .iter()
            .all(|e| g.ids.contains_key(&e.z))
    {
        return;
    }
    if !out.contains(&recipe) {
        out.push(recipe)
    }
}
fn branches(g: &Graph, d: &Dict, i: usize, seed: V, width: usize) -> Vec<Vec<Step>> {
    let t = g.s[i].z;
    let c = g.cut(&[i]);
    let mut items = Vec::new();
    if c.saved == 1 && !g.goal[i] && g.uses[i] < 2 {
        return items;
    }
    let n = d.end1;
    let off = (mix(t ^ seed) as usize) % n;
    let extra = if c.saved == 1 { 3 } else { width + 2 };
    let mut k = 0;
    for z in 0..n {
        let a = if z < d.n {
            z
        } else {
            d.n + (z - d.n + off) % (n - d.n)
        };
        let m = d.values[a].z;
        if a < d.n && c.blocked[a] {
            continue;
        }
        if a >= d.n && (c.blocked[d.values[a].prev as usize] || c.blocked[d.values[a].b as usize]) {
            continue;
        }
        for v in [t.abs_diff(m), t + m] {
            if v == 0 {
                continue;
            }
            if let Some(b) = d.get(v) {
                let j = if v == t + m {
                    minus(v, m)
                } else if m > t {
                    minus(m, v)
                } else {
                    plus(v, m)
                };
                append(g, &c, d, t, &[j], &[a, b], &mut items, extra);
            }
        }
        if m > 1 && m < t && (a < d.n || c.saved >= 2) {
            for q in [t / m, t / m + 1] {
                if q < 2 || q * m > d.limit {
                    continue;
                }
                let Some(b) = d.get(q) else { continue };
                let r = t.abs_diff(q * m);
                if r == 0 {
                    append(g, &c, d, t, &[mul(m, q)], &[a, b], &mut items, extra)
                } else if let Some(f) = d.get(r)
                    && d.values[a].depth + d.values[b].depth + d.values[f].depth <= 1
                {
                    append(
                        g,
                        &c,
                        d,
                        t,
                        &[mul(m, q), shift(m * q, t as i64 - (m * q) as i64)],
                        &[a, b, f],
                        &mut items,
                        extra,
                    );
                }
            }
        }
        k += 1;
        if items.len() >= extra || c.saved == 1 && k >= d.n + 250 || c.saved == 2 && k >= d.n + 3000
        {
            break;
        }
    }
    items
}
fn grouped(
    p: &Puzzle,
    g: &Graph,
    start: &Prog,
    cuts: &[Vec<Vec<Step>>],
    s: &mut Counts,
    seed: V,
) -> Prog {
    let mut erase: Map<Vec<(usize, usize)>> = Map::default();
    let mut plans = vec![];
    for (i, opts) in cuts.iter().enumerate() {
        if opts.is_empty() {
            continue;
        }
        let c = g.cut(&[i]);
        let mut old = vec![];
        for j in g.n..g.s.len() {
            if !c.removed[j] {
                continue;
            }
            for h in g.input[j] {
                if h >= g.n && !g.goal[h] && !c.removed[h] && g.uses[h] <= 4 && !old.contains(&h) {
                    old.push(h)
                }
            }
        }
        for (k, seq) in opts.iter().enumerate() {
            if seq.len() < c.saved {
                plans.push((0, i, k, i, k))
            }
            if seq.len() > c.saved + 1 {
                continue;
            }
            for &h in &old {
                if !seq.iter().any(|e| e.a == g.s[h].z || e.b == g.s[h].z) {
                    erase.entry(h as V).or_default().push((i, k))
                }
            }
        }
    }
    for (v, alts) in erase {
        if alts.len() < 2 {
            continue;
        }
        for (idx, &(i, k)) in alts.iter().enumerate() {
            for &(j, h) in &alts[..idx] {
                if i == j {
                    continue;
                }
                let n = cuts[i][k].len() + cuts[j][h].len();
                let c = g.cut(&[i, j]);
                if c.saved > n && c.removed[v as usize] {
                    plans.push((
                        1 + mix(seed ^ i as V ^ (j as V * 4096) ^ k as V ^ h as V) % 99999,
                        i,
                        k,
                        j,
                        h,
                    ))
                }
            }
        }
    }
    plans.sort_unstable();
    let mut best = start.clone();
    let mut active = g.clone();
    for (_, i, k, j, h) in plans.into_iter().take(200) {
        let Some(&u) = active.ids.get(&g.s[i].z) else {
            continue;
        };
        let Some(&v) = active.ids.get(&g.s[j].z) else {
            continue;
        };
        let mut seq = cuts[i][k].clone();
        if u != v {
            seq.extend_from_slice(&cuts[j][h])
        }
        let cut = active.cut(&[u, v]);
        seq.retain(|e| active.ids.get(&e.z).is_none_or(|&b| cut.removed[b]));
        if seq.len() >= cut.saved {
            continue;
        }
        s.calls += 1;
        if let Some(t) = active.patch(p, &cut, &seq)
            && let Some(prog) = t.allocate(48, true, best.len() - 1)
            && decode(p, &prog).is_some()
        {
            best = prog;
            active = t;
            s.changes += 1;
        }
    }
    best
}
pub fn run(
    p: &Puzzle,
    start: &Prog,
    ds: &[Vec<Step>],
    s: &mut Counts,
    seed: V,
    width: usize,
    rounds: usize,
) -> Prog {
    if start.len() <= p.required() + 1 {
        return start.clone();
    }
    let g = Graph::compact(p, &decode(p, start).unwrap());
    let d = Dict::new(&g.s.iter().map(|e| e.z).collect::<Vec<_>>(), p.l, 1);
    let mut cuts: Vec<Vec<Vec<Step>>> = vec![vec![]; g.s.len()];
    let mut donors = ds.to_vec();
    for i in g.n..g.s.len() {
        cuts[i] = branches(&g, &d, i, seed, width);
        if cuts[i].len() > 0 {
            donors.extend(cuts[i].iter().take(4).cloned());
        }
    }
    let best = grouped(p, &g, start, &cuts, s, seed);
    pivot::explore(p, &best, &donors, s, seed, width, rounds)
}
