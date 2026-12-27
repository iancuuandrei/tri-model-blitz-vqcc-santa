use crate::{
    bank::Bank,
    cover::{Map, pairs, simplify},
    machine::*,
    search::synth,
    solve::{Answer, values},
};
struct Surgery {
    stable: Prog,
    after: Prog,
    removed: usize,
}
// Cut a value and its private computation, protecting every goal and all
// co-parents of users downstream of the cut.
fn cut(p: &Puzzle, g: &[Step], x: V) -> Surgery {
    let mut need: Map<()> = Map::default();
    for &v in &p.goals {
        need.insert(v, ());
    }
    let mut stable = Vec::with_capacity(g.len());
    for &e in g.iter().rev() {
        if e.z != x && need.contains_key(&e.z) {
            need.insert(e.a, ());
            need.insert(e.b, ());
            stable.push(e)
        }
    }
    let removed = g.len() - stable.len();
    let mut after = vec![];
    let mut downstream = Map::default();
    downstream.insert(x, ());
    stable.reverse();
    stable.retain(|e| {
        if downstream.contains_key(&e.a) || downstream.contains_key(&e.b) {
            downstream.insert(e.z, ());
            after.push(*e);
            false
        } else {
            true
        }
    });
    Surgery {
        stable,
        after,
        removed,
    }
}
fn splice(p: &Puzzle, g: &[Step], x: V, c: &Surgery, path: &[Step]) -> Option<Compiled> {
    if path.len() >= c.removed {
        return None;
    }
    let mut need: Map<()> = Map::default();
    for &a in &p.init {
        need.insert(a, ());
    }
    for e in &c.stable {
        need.insert(e.z, ());
    }
    for e in path {
        if !need.contains_key(&e.a) || !need.contains_key(&e.b) {
            return None;
        }
        need.insert(e.z, ());
    }
    if !need.contains_key(&x) {
        return None;
    }
    // Place the patch just after its final external input. This avoids
    // unnecessarily holding the old constants to the end of the schedule.
    let mut h = Vec::with_capacity(g.len());
    let place = c
        .stable
        .iter()
        .rposition(|e| path.iter().any(|b| b.a == e.z || b.b == e.z))
        .map_or(0, |i| i + 1);
    h.extend_from_slice(&c.stable[..place]);
    h.extend_from_slice(path);
    h.extend_from_slice(&c.stable[place..]);
    h.extend_from_slice(&c.after);
    compile(p, prune(p, &h))
}
struct PairBank {
    one: Map<Step>,
}
impl PairBank {
    fn new(p: &Puzzle, g: &[Step]) -> Self {
        let mut v = p.init.clone();
        v.extend(g.iter().map(|e| e.z));
        let mut one = Map::default();
        one.reserve(v.len() * 2 * v.len());
        pairs(&v, p.limit, |e, _, _| {
            one.entry(e.z).or_insert(e);
        });
        Self { one }
    }
    fn short(&self, p: &Puzzle, c: &Surgery, x: V) -> Option<Prog> {
        let mut have = Map::default();
        let mut bases = p.init.clone();
        bases.extend(c.stable.iter().map(|e| e.z));
        for &v in &bases {
            have.insert(v, ());
        }
        let lookup = |z: V| {
            self.one
                .get(&z)
                .copied()
                .filter(|e| have.contains_key(&e.a) && have.contains_key(&e.b))
        };
        if let Some(e) = lookup(x) {
            return Some(vec![e]);
        }
        for &d in &bases {
            let q = x.abs_diff(d);
            if q != 0 && have.contains_key(&q) {
                return Some(vec![if x > d { add(d, q) } else { sub(d, q) }]);
            }
            if have.contains_key(&(x + d)) {
                return Some(vec![sub(x + d, d)]);
            }
            if d > 1 && x % d == 0 && have.contains_key(&(x / d)) {
                return Some(vec![mul(d, x / d)]);
            }
            if x <= p.limit / d && have.contains_key(&(x * d)) {
                return Some(vec![div(x * d, d)]);
            }
        }
        if c.removed < 3 {
            return None;
        }
        for &d in &bases {
            if let Some(e) = lookup(x.abs_diff(d)) {
                return Some(vec![e, if x > d { add(d, e.z) } else { sub(d, e.z) }]);
            }
            if let Some(e) = lookup(x + d) {
                return Some(vec![e, sub(e.z, d)]);
            }
            if d > 1
                && x % d == 0
                && let Some(e) = lookup(x / d)
            {
                return Some(vec![e, mul(e.z, d)]);
            }
            if x <= p.limit / d
                && let Some(e) = lookup(x * d)
            {
                return Some(vec![e, div(e.z, d)]);
            }
            if d % x == 0
                && let Some(e) = lookup(d / x)
            {
                return Some(vec![e, div(d, e.z)]);
            }
        }
        None
    }
}
fn transfer(p: &Puzzle, other: &[Step], c: &Surgery, t: V) -> Option<Prog> {
    if other.is_empty() {
        return None;
    }
    let mut got = Map::default();
    for &v in &p.init {
        got.insert(v, ());
    }
    for e in &c.stable {
        got.insert(e.z, ());
    }
    let mut need = Map::default();
    need.insert(t, ());
    let mut h = vec![];
    for &e in other.iter().rev() {
        if need.remove(&e.z).is_some() {
            if !got.contains_key(&e.a) {
                need.insert(e.a, ());
            }
            if !got.contains_key(&e.b) {
                need.insert(e.b, ());
            }
            h.push(e);
            if h.len() >= c.removed {
                return None;
            }
        }
    }
    if need.is_empty() {
        h.reverse();
        Some(h)
    } else {
        None
    }
}
pub fn improve(
    p: &Puzzle,
    b: &mut Bank,
    r: &mut Rng,
    ans: &mut Answer,
    other: &[Step],
    passes: usize,
    width: usize,
    cap: usize,
) {
    if ans.exact || passes == 0 {
        return;
    }
    for pass in 0..passes {
        let mut h = simplify(p, &ans.code.prog, r, 3);
        let short = PairBank::new(p, &h);
        let mut counts = Map::default();
        for e in &h {
            *counts.entry(e.a).or_insert(0) += 1;
            *counts.entry(e.b).or_insert(0) += 1;
        }
        let mut roots = h
            .iter()
            .filter(|e| p.goals.contains(&e.z) || counts.get(&e.z).copied().unwrap_or(0) > 1)
            .map(|e| e.z)
            .collect::<Vec<_>>();
        if pass % 2 == 1 {
            r.shuffle(&mut roots)
        } else {
            roots.reverse()
        }
        for x in roots {
            if !h.iter().any(|e| e.z == x) {
                continue;
            }
            let c = cut(p, &h, x);
            if c.removed < 2 {
                continue;
            }
            if let Some(g) = short.short(p, &c, x)
                && let Some(compiled) = splice(p, &h, x, &c, &g)
            {
                h = compiled.prog;
                continue;
            }
            if let Some(g) = transfer(p, other, &c, x)
                && let Some(compiled) = splice(p, &h, x, &c, &g)
            {
                h = compiled.prog;
                continue;
            }
            if c.removed <= 3 || (c.removed == 4 && x > 1 << 35) {
                continue;
            }
            let mut vs = values(p, &c.stable, x, cap);
            // A small number of atypical ancestors alter the residue classes
            // available to the following search.
            if pass != 0 && vs.len() >= 20 {
                let n = vs.len();
                for j in 1..=8 {
                    let e = c.stable[r.pick(c.stable.len())];
                    if !vs.contains(&e.z) {
                        vs[n - j] = e.z
                    }
                }
            }
            let mut transient = p.init.clone();
            transient.extend(c.stable.iter().map(|e| e.z));
            b.build_context(&vs, &transient, p.limit, 1 << 38);
            if let Some(g) = synth(b, x, width, c.removed, true)
                && let Some(compiled) = splice(p, &h, x, &c, &g)
            {
                h = compiled.prog
            }
        }
        let h = simplify(p, &h, r, 3);
        if let Some(c) = compile(p, h) {
            ans.update(c, &format!("dag{}", pass + 1))
        }
    }
}
