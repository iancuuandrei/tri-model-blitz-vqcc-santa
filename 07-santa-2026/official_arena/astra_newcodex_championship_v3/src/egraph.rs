//! A finite arithmetic e-graph. Each integer names one class, and all legal
//! binary productions within a chosen universe are represented. Exact
//! deletion tests are separate from heuristic expansion of that universe.
use crate::{dag::*, data::*};
#[path = "bridge.rs"]
pub mod bridge;
#[derive(Clone, Copy, Debug)]
struct Rule {
    a: usize,
    b: usize,
    z: usize,
    op: u8,
}
struct Arena {
    values: Vec<V>,
    rules: Vec<Rule>,
    base: usize,
}
fn factoring(p: &Puzzle, g: &Graph, values: &mut Vec<V>) {
    for i in g.n..g.s.len() {
        let s = g.s[i];
        let [a, b] = g.input[i];
        let x = g.s[a];
        let y = g.s[b];
        let mut push = |v: Option<V>| {
            if let Some(q) = v {
                values.push(q)
            }
        };
        match s.op {
            b'+' | b'-' => {
                if x.op == b'*' && y.op == b'*' {
                    for (l, r) in [(x.a, x.b), (x.b, x.a)] {
                        if l == y.a {
                            push(arith(r, s.op, y.b, p.l))
                        }
                        if l == y.b {
                            push(arith(r, s.op, y.a, p.l))
                        }
                    }
                }
                if x.op == b'/' && y.op == b'/' && x.b == y.b {
                    push(arith(x.a, s.op, y.a, p.l))
                }
                if x.op == b'*' && (x.a == s.b || x.b == s.b) {
                    push(arith(x.z / s.b, s.op, 1, p.l));
                    push(Some(1))
                }
                if y.op == b'*' && s.op == b'+' && (y.a == s.a || y.b == s.a) {
                    push(arith(y.z / s.a, b'+', 1, p.l));
                    push(Some(1))
                }
            }
            b'*' | b'/' => {
                for (u, v) in [(x, s.b), (y, s.a)] {
                    if u.op == b'+' || u.op == b'-' {
                        if s.op == b'/' && u.z != s.a {
                            continue;
                        }
                        push(arith(u.a, s.op, v, p.l));
                        push(arith(u.b, s.op, v, p.l));
                    }
                }
            }
            _ => unreachable!(),
        }
    }
}
impl Arena {
    fn new(p: &Puzzle, g: &Graph, donors: &[Vec<Step>], extra: bool) -> Self {
        let mut values = g.s.iter().map(|x| x.z).collect::<Vec<_>>();
        let base = values.len();
        if extra {
            factoring(p, g, &mut values);
            for h in donors {
                values.extend(h.iter().map(|x| x.z))
            }
        }
        let mut ids = Map::default();
        values.retain(|&x| {
            let i = ids.len();
            if ids.contains_key(&x) {
                false
            } else {
                ids.insert(x, i);
                true
            }
        });
        let mut rules = Vec::new();
        // Keep incumbent recipes first to reduce unnecessary schedule changes.
        for i in g.n..base {
            let [a, b] = g.input[i];
            rules.push(Rule {
                a,
                b,
                z: i,
                op: g.s[i].op,
            })
        }
        let mut add = |a: usize, b: usize, op: u8, v: V| {
            if let Some(&z) = ids.get(&v)
                && z >= g.n
                && z != a
                && z != b
            {
                if z < base && g.s[z].op == op && (g.input[z] == [a, b] || g.input[z] == [b, a]) {
                    return;
                }
                rules.push(Rule { a, b, z, op })
            }
        };
        for (i, &x) in values.iter().enumerate() {
            for (j, &y) in values[..=i].iter().enumerate() {
                let (a, b, u, v) = if x >= y { (i, j, x, y) } else { (j, i, y, x) };
                if u + v <= p.l {
                    add(a, b, b'+', u + v)
                }
                if u > v {
                    add(a, b, b'-', u - v)
                }
                if v > 1 && u <= p.l / v {
                    add(a, b, b'*', u * v)
                }
                if (v > 1 || u == 1) && u % v == 0 {
                    add(a, b, b'/', u / v)
                }
            }
        }
        Self {
            values,
            rules,
            base,
        }
    }
    fn step(&self, e: Rule) -> Step {
        Step::new(self.values[e.a], e.op, self.values[e.b], self.values[e.z])
    }
    // In bit j, disable production of exactly one helper. Fixed-point
    // iteration computes all legal derivations, including reverse edges.
    fn removable(&self, g: &Graph) -> Vec<usize> {
        let mut answer = vec![];
        for offset in (g.n..self.base).step_by(64) {
            let mut allow = vec![!0u64; self.values.len()];
            for i in offset..(offset + 64).min(self.base) {
                allow[i] ^= 1 << (i - offset)
            }
            let mut live = vec![0u64; self.values.len()];
            live[..g.n].fill(!0);
            loop {
                let mut changed = false;
                for &Rule { a, b, z, .. } in &self.rules {
                    let add = live[a] & live[b] & allow[z] & !live[z];
                    if add != 0 {
                        live[z] |= add;
                        changed = true
                    }
                }
                if !changed {
                    break;
                }
            }
            let ok = g.targets().iter().fold(!0, |m, &j| m & live[j]);
            for i in offset..(offset + 64).min(self.base) {
                if ok & (1 << (i - offset)) != 0 {
                    answer.push(i)
                }
            }
        }
        answer
    }
    fn proof(&self, p: &Puzzle, g: &Graph, ban: &[bool]) -> Option<Graph> {
        let mut live = vec![false; self.values.len()];
        live[..g.n].fill(true);
        let mut s = vec![];
        loop {
            let before = s.len();
            for &r in &self.rules {
                if !live[r.z] && !ban.get(r.z).copied().unwrap_or(false) && live[r.a] && live[r.b] {
                    live[r.z] = true;
                    s.push(self.step(r))
                }
            }
            if s.len() == before {
                break;
            }
        }
        if g.targets().iter().all(|&i| live[i]) {
            Some(Graph::compact(p, &s))
        } else {
            None
        }
    }
    fn crossover(&self, p: &Puzzle, g: &Graph, idx: &[usize], slack: usize) -> Option<Graph> {
        let cut = g.cut(idx);
        if cut.saved <= 1 {
            return None;
        }
        let n = self.values.len();
        let max = (cut.saved + slack).min(26);
        let mut price = vec![usize::MAX; n];
        let mut seq: Vec<Vec<Step>> = vec![Vec::new(); n];
        for i in 0..self.base {
            if !cut.blocked[i] {
                price[i] = 0;
            }
        }
        let mut tmp: Vec<Step> = vec![];
        for _ in 0..max {
            let mut changed = false;
            for &r in &self.rules {
                if price[r.z] <= 1 || (r.z < self.base && cut.blocked[r.z] && !cut.removed[r.z]) {
                    continue;
                }
                let lb = price[r.a].max(price[r.b]);
                if lb >= max || lb + 1 >= price[r.z] {
                    continue;
                }
                tmp.clear();
                tmp.extend_from_slice(&seq[r.a]);
                if r.a != r.b {
                    for &e in &seq[r.b] {
                        if !tmp.iter().any(|x| x.z == e.z) {
                            tmp.push(e)
                        }
                    }
                }
                if tmp.len() >= max
                    || tmp.len() + 1 >= price[r.z]
                    || tmp.iter().any(|e| e.z == self.values[r.z])
                {
                    continue;
                }
                tmp.push(self.step(r));
                price[r.z] = tmp.len();
                std::mem::swap(&mut tmp, &mut seq[r.z]);
                changed = true;
            }
            if !changed {
                break;
            }
        }
        let mut patch = Vec::new();
        for &i in idx {
            if price[i] == usize::MAX {
                return None;
            }
            for &e in &seq[i] {
                if !patch.iter().any(|x: &Step| x.z == e.z) {
                    patch.push(e)
                }
            }
        }
        if patch.len() >= cut.saved + slack {
            return None;
        }
        g.patch(p, &cut, &patch)
    }
}
struct Extract<'a> {
    arena: &'a Arena,
    p: &'a Puzzle,
    g: &'a Graph,
    best: Option<Prog>,
    limit: usize,
    spent: usize,
}
impl Extract<'_> {
    // Any feasible omitted set is a subset of the individually removable
    // classes. An infeasible omission cannot be repaired by more omissions.
    fn branch(&mut self, candidates: &[usize], ban: &mut [bool], chosen: usize) {
        let cost = self.best.as_ref().map_or(self.limit, Vec::len);
        if candidates.is_empty()
            || self.spent >= 128
            || self.g.len().saturating_sub(chosen + candidates.len()) >= cost
        {
            return;
        }
        let i = candidates[0];
        ban[i] = true;
        self.spent += 1;
        if let Some(h) = self.arena.proof(self.p, self.g, ban) {
            if let Some(v) = h.allocate(48, true, cost - 1) {
                self.best = Some(v)
            }
            self.branch(&candidates[1..], ban, chosen + 1)
        }
        ban[i] = false;
        self.branch(&candidates[1..], ban, chosen)
    }
}
pub fn compress(p: &Puzzle, start: &Prog, rounds: usize) -> Prog {
    let mut best = start.clone();
    for _ in 0..rounds {
        let g = Graph::compact(p, &decode(p, &best).unwrap());
        if let Some(v) = g.allocate(48, true, best.len() - 1) {
            best = v
        }
        let a = Arena::new(p, &g, &[], false);
        let mut free = a.removable(&g);
        if free.is_empty() {
            break;
        }
        free.sort_unstable_by_key(|&i| std::cmp::Reverse((g.uses[i], i)));
        let mut ex = Extract {
            arena: &a,
            p,
            g: &g,
            best: None,
            limit: best.len(),
            spent: 0,
        };
        ex.branch(&free, &mut vec![false; g.s.len()], 0);
        if let Some(v) = ex.best {
            best = v
        } else {
            break;
        }
    }
    best
}
pub fn run(
    p: &Puzzle,
    start: &Prog,
    donors: &[Vec<Step>],
    rounds: usize,
    seed: V,
) -> (Prog, crate::lns::Counts) {
    let mut best = compress(p, start, 2);
    let mut rng = mix(seed + p.idx as V);
    let mut stats = crate::lns::Counts::default();
    for _ in 0..rounds {
        let mut g = Graph::compact(p, &decode(p, &best).unwrap());
        let arena = Arena::new(p, &g, donors, true);
        let mut cuts = Vec::new();
        let goals = g.targets();
        for i in g.n..g.s.len() {
            let c = g.cut(&[i]);
            if c.saved >= 2 && (g.goal[i] || g.uses[i] > 1 || c.saved >= 4) {
                cuts.push(vec![i])
            }
        }
        // Rotate the cut through adjacent targets and dispersed goals.
        for (j, &i) in goals.iter().enumerate() {
            let mut v = vec![i];
            let k = (2 + rnd(&mut rng) as usize % 5).min(goals.len());
            for l in 1..k {
                v.push(goals[(j + l) % goals.len()])
            }
            cuts.push(v);
            let mut v = goals.clone();
            v.sort_by_key(|&h| mix(h as V ^ rng));
            v.truncate(k);
            cuts.push(v);
        }
        let mut proposals = vec![];
        for idx in cuts {
            stats.calls += 1;
            if let Some(h) = arena.crossover(p, &g, &idx, 0)
                && h.len() < g.len()
            {
                let c = g.cut(&idx);
                let patch = h
                    .steps()
                    .iter()
                    .filter(|e| {
                        g.ids
                            .get(&e.z)
                            .is_none_or(|&i| c.removed[i] || g.s[i] != **e)
                    })
                    .copied()
                    .collect::<Vec<_>>();
                let roots = idx.iter().map(|&i| g.s[i].z).collect::<Vec<_>>();
                proposals.push((h.len(), roots, patch))
            }
        }
        proposals.sort_by_key(|v| v.0);
        let before = best.len();
        for (_, roots, patch) in proposals {
            let Some(ids) = roots
                .iter()
                .map(|x| g.ids.get(x).copied())
                .collect::<Option<Vec<_>>>()
            else {
                continue;
            };
            let c = g.cut(&ids);
            if let Some(h) = g.patch(p, &c, &patch)
                && let Some(v) = h.allocate(48, true, best.len() - 1)
            {
                best = v;
                g = h;
                stats.changes += 1;
                if roots.len() > 1 {
                    stats.accepted_hubs += 1
                }
            }
        }
        best = compress(p, &best, 2);
        if best.len() == before {
            break;
        }
    }
    (best, stats)
}
