//! Search for a small reachable subset of a finite arithmetic hypergraph.
//! Unlike a cut of a fixed expression, removing a helper disables a *value*.
//! Surviving operations may all change their recipes, including their order.
use crate::{dag::Graph, data::*, lns::Counts};

#[derive(Clone, Copy, Debug, Default)]
struct Rule {
    a: usize,
    b: usize,
    z: usize,
    op: u8,
}
impl Rule {
    #[inline]
    fn ok(&self, live: &[bool]) -> bool {
        live[self.a] && live[self.b]
    }
}
struct Hyper {
    n: usize,
    vals: Vec<V>,
    recipes: Vec<Vec<Rule>>,
    targets: Vec<usize>,
    goal: Vec<bool>,
    original: Vec<Rule>,
}
impl Hyper {
    fn new(p: &Puzzle, g: &Graph, others: &[Vec<Step>], seed: V, width: usize) -> Self {
        let mut vals: Vec<_> = g.s.iter().map(|e| e.z).collect();
        let mut ids: Map<usize> = vals.iter().enumerate().map(|(i, &v)| (v, i)).collect();
        let mut add = |v: V| {
            if v > 0 && v <= p.l && !ids.contains_key(&v) {
                ids.insert(v, vals.len());
                vals.push(v)
            }
        };
        for d in others {
            for e in d {
                add(e.z)
            }
        }
        for v in 1..=64 {
            add(v)
        }
        // Rank bridges by the number of independent equations they form
        // with incumbent values. Every donor recipe is kept regardless.
        let mut votes: Map<u16> = Map::default();
        for (i, s) in g.s.iter().enumerate() {
            for t in &g.s[..=i] {
                let (x, y) = (s.z.max(t.z), s.z.min(t.z));
                for z in [
                    x + y,
                    x - y,
                    x.saturating_mul(y),
                    if x % y == 0 { x / y } else { 0 },
                ] {
                    if z > 0 && z <= p.l && !g.ids.contains_key(&z) {
                        *votes.entry(z).or_default() += 1;
                    }
                }
            }
        }
        let mut ranked: Vec<_> = votes.into_iter().filter(|&(_, v)| v >= 2).collect();
        ranked.sort_unstable_by_key(|&(z, v)| std::cmp::Reverse((v.min(7), mix(z ^ seed))));
        for (z, _) in ranked.into_iter().take(width * 90) {
            add(z)
        }
        let mut recipes = vec![Vec::<Rule>::new(); vals.len()];
        for (i, &x) in vals.iter().enumerate() {
            for (j, &y) in vals[..=i].iter().enumerate() {
                let (a, b, u, v) = if x >= y { (i, j, x, y) } else { (j, i, y, x) };
                let mut save = |w: V, op: u8| {
                    if let Some(&z) = ids.get(&w)
                        && z >= g.n
                        && z != a
                        && z != b
                    {
                        recipes[z].push(Rule { a, b, z, op })
                    }
                };
                save(u + v, b'+');
                if u > v {
                    save(u - v, b'-')
                }
                if v > 1
                    && let Some(z) = u.checked_mul(v)
                {
                    save(z, b'*')
                }
                if u % v == 0 {
                    save(u / v, b'/')
                }
            }
        }
        let original = (g.n..g.s.len())
            .map(|i| Rule {
                a: g.input[i][0],
                b: g.input[i][1],
                z: i,
                op: g.s[i].op,
            })
            .collect();
        let mut goal = vec![false; vals.len()];
        let targets = g.targets();
        for &i in &targets {
            goal[i] = true
        }
        Self {
            vals,
            recipes,
            n: g.n,
            original,
            targets,
            goal,
        }
    }
    fn publish(&self, p: &Puzzle, path: &[Rule], cap: usize) -> Option<Prog> {
        let s: Vec<_> = path
            .iter()
            .map(|e| Step::new(self.vals[e.a], e.op, self.vals[e.b], self.vals[e.z]))
            .collect();
        let h = Graph::compact(p, &s);
        let v = h.allocate(48, true, cap)?;
        decode(p, &v)?;
        Some(v)
    }
    #[inline]
    fn find(&self, z: usize, live: &[bool]) -> Option<Rule> {
        self.recipes[z].iter().copied().find(|r| r.ok(live))
    }
    // Compute the least fixed point from the inputs, always keeping a
    // concrete, topologically sorted proof. Cyclic alternatives cannot fire.
    fn propagate(&self, live: &mut [bool], out: &mut Vec<Rule>, missing: &mut Vec<Rule>) {
        loop {
            let n = missing.len();
            missing.retain(|&r| {
                let v = if r.ok(live) {
                    Some(r)
                } else {
                    self.find(r.z, live)
                };
                if let Some(e) = v {
                    live[e.z] = true;
                    out.push(e);
                    false
                } else {
                    true
                }
            });
            if missing.len() == n || missing.is_empty() {
                break;
            }
        }
    }
    // Try a two-instruction detour. The first case joins two
    // freshly made arguments, the second makes one through a new
    // intermediate. Both enter only from the actual reachable set.
    fn detour(
        &self,
        live: &[bool],
        banned: &[bool],
        missing: &[Rule],
        rng: &mut V,
    ) -> Option<[Rule; 2]> {
        let at = rnd(rng) as usize % missing.len();
        for j in 0..missing.len().min(7) {
            let t = missing[(at + j) % missing.len()].z;
            let opts = &self.recipes[t];
            if opts.is_empty() {
                continue;
            }
            let pos = rnd(rng) as usize % opts.len();
            for a in 0..opts.len().min(28) {
                let r = opts[(pos + a) % opts.len()];
                if banned[r.a] || banned[r.b] {
                    continue;
                }
                if !live[r.a] && !live[r.b] && r.a != r.b {
                    if let Some(u) = self.find(r.a, live)
                        && let Some(v) = self.find(r.b, live)
                    {
                        return Some([u, v]);
                    }
                } else if live[r.a] != live[r.b] {
                    let h = if live[r.a] { r.b } else { r.a };
                    let path = &self.recipes[h];
                    if path.is_empty() {
                        continue;
                    }
                    let k = rnd(rng) as usize % path.len();
                    for i in 0..path.len().min(14) {
                        let w = path[(k + i) % path.len()];
                        if live[w.a] == live[w.b] {
                            continue;
                        }
                        let x = if live[w.a] { w.b } else { w.a };
                        if !banned[x]
                            && x != t
                            && let Some(v) = self.find(x, live)
                        {
                            return Some([v, w]);
                        }
                    }
                }
            }
        }
        None
    }
    fn run(
        &self,
        p: &Puzzle,
        start: &Prog,
        s: &mut Counts,
        seed: V,
        epochs: usize,
        deep: bool,
    ) -> Prog {
        let mut rng = mix(seed ^ p.idx as V);
        let mut best = start.clone();
        let mut record = self.original.clone();
        let n = self.vals.len();
        let mut live = vec![false; n];
        let mut banned = vec![false; n];
        let mut used = vec![false; n];
        let mut out = Vec::with_capacity(n);
        let mut missing = Vec::with_capacity(n);
        let mut fixes = Vec::new();
        let mut pool = vec![0u32; n];
        let mut seen = vec![0usize; n];
        let mut tick = 0usize;
        let mut proof = vec![Rule::default(); n];
        let mut next = Vec::with_capacity(n);
        let mut path = record.clone();
        for epoch in 0..epochs {
            if epoch % 2 == 0 || path.len() > record.len() + 1 {
                path.clone_from(&record)
            }
            let its = (path.len() * 5).max(64);
            for it in 0..its {
                if path.is_empty() {
                    break;
                }
                live.fill(false);
                live[..self.n].fill(true);
                banned.fill(false);
                let pick = path[rnd(&mut rng) as usize % path.len()].z;
                if self.goal[pick] {
                    continue;
                }
                banned[pick] = true;
                let double = (rnd(&mut rng) & 7) == 0;
                if double {
                    let j = path[rnd(&mut rng) as usize % path.len()].z;
                    if !self.goal[j] {
                        banned[j] = true
                    }
                }
                out.clear();
                missing.clear();
                s.calls += 1;
                // Keep unaffected productions in their old order.
                for &e in &path {
                    if banned[e.z] {
                        continue;
                    }
                    if e.ok(&live) {
                        live[e.z] = true;
                        out.push(e)
                    } else {
                        missing.push(e)
                    }
                }
                self.propagate(&mut live, &mut out, &mut missing);
                let budget = if deep {
                    if double { 4 } else { 3 }
                } else if double {
                    3
                } else {
                    2
                };
                for k in 0..budget {
                    if missing.iter().all(|e| !self.goal[e.z]) {
                        break;
                    }
                    fixes.clear();
                    tick += 1;
                    // Look up a replacement that can enter from two already
                    // proved values and unlock several different consumers.
                    for e in &missing {
                        for r in &self.recipes[e.z] {
                            let (a, b) = (r.a, r.b);
                            if live[a] == live[b] {
                                continue;
                            }
                            let h = if live[a] { b } else { a };
                            if banned[h] {
                                continue;
                            }
                            if seen[h] != tick {
                                seen[h] = tick;
                                pool[h] = 0;
                                if let Some(v) = self.find(h, &live) {
                                    proof[h] = v;
                                    fixes.push(h);
                                    pool[h] = 1 + (rnd(&mut rng) % 512) as u32;
                                }
                            }
                            if pool[h] > 0 {
                                pool[h] += 256 + if self.goal[e.z] { 96 } else { 0 }
                            }
                        }
                    }
                    if deep
                        && k == 0
                        && (fixes.is_empty() || rnd(&mut rng) % 5 == 0)
                        && let Some([a, b]) = self.detour(&live, &banned, &missing, &mut rng)
                    {
                        live[a.z] = true;
                        live[b.z] = true;
                        out.push(a);
                        out.push(b);
                        missing.retain(|e| !live[e.z]);
                        self.propagate(&mut live, &mut out, &mut missing);
                        continue;
                    }
                    if fixes.is_empty() {
                        break;
                    }
                    let h = if k == 0 && rnd(&mut rng) % 5 != 0 {
                        *fixes.iter().max_by_key(|&&h| pool[h]).unwrap()
                    } else {
                        fixes[rnd(&mut rng) as usize % fixes.len()]
                    };
                    live[h] = true;
                    out.push(proof[h]);
                    missing.retain(|e| e.z != h);
                    self.propagate(&mut live, &mut out, &mut missing);
                }
                if self.targets.iter().any(|&v| !live[v]) {
                    continue;
                }
                used.copy_from_slice(&self.goal);
                next.clear();
                for &e in out.iter().rev() {
                    if used[e.z] {
                        next.push(e);
                        used[e.a] = true;
                        used[e.b] = true;
                    }
                }
                let cost = next.len();
                let heat = if it * 4 < its * 3 { 12 } else { 1 };
                if cost > path.len() && (cost > record.len() + 3 || rnd(&mut rng) % 100 >= heat) {
                    continue;
                }
                next.reverse();
                std::mem::swap(&mut next, &mut path);
                if cost < record.len()
                    && let Some(v) = self.publish(p, &path, best.len() - 1)
                {
                    best = v;
                    s.changes += 1;
                    record.clone_from(&path);
                } else if cost == record.len()
                    && rnd(&mut rng) % 4 == 0
                    && self.publish_direct(p, &path)
                {
                    record.clone_from(&path);
                }
            }
        }
        best
    }
    fn publish_direct(&self, p: &Puzzle, path: &[Rule]) -> bool {
        let steps: Vec<_> = path
            .iter()
            .map(|e| Step::new(self.vals[e.a], e.op, self.vals[e.b], self.vals[e.z]))
            .collect();
        Graph::from(p, &steps)
            .allocate(48, false, path.len())
            .is_some()
    }
}
pub fn improve(
    p: &Puzzle,
    start: &Prog,
    donors: &[Vec<Step>],
    s: &mut Counts,
    seed: V,
    width: usize,
    epochs: usize,
) -> Prog {
    optimize(p, start, donors, s, seed, width, epochs, false)
}
pub fn explore(
    p: &Puzzle,
    start: &Prog,
    donors: &[Vec<Step>],
    s: &mut Counts,
    seed: V,
    width: usize,
    epochs: usize,
) -> Prog {
    optimize(p, start, donors, s, seed, width, epochs, true)
}
fn optimize(
    p: &Puzzle,
    start: &Prog,
    donors: &[Vec<Step>],
    s: &mut Counts,
    seed: V,
    width: usize,
    epochs: usize,
    deep: bool,
) -> Prog {
    if start.len() <= p.required() + 1 {
        return start.clone();
    }
    let g = Graph::compact(p, &decode(p, start).unwrap());
    let h = Hyper::new(p, &g, donors, seed, width);
    let mut res = h.run(p, start, s, seed, epochs, deep);
    if res.len() < start.len() {
        res = crate::egraph::compress(p, &res, 3)
    }
    res
}
