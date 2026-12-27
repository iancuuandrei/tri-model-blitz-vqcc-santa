//! Exact private-ancestor charges. Removing a root can make a whole chain
//! dead. A replacement may reconnect to any point along this chain, paying
//! the union of retained ancestors once even if two operands share them.
use super::*;
use crate::{
    lns::Counts,
    pool::{div, minus, mul, plus},
};
const FORBID: u64 = u64::MAX;

struct Price {
    keep: Vec<u64>,
    cap: u32,
}
impl Price {
    fn new(g: &Graph, i: usize) -> Option<Self> {
        let c = g.cut(&[i]);
        if !(2..=62).contains(&c.saved) {
            return None;
        }
        let mut keep = vec![0; g.s.len()];
        let mut bit = 1;
        for j in g.n..g.s.len() {
            let [a, b] = g.input[j];
            if j == i || keep[a] == FORBID || keep[b] == FORBID {
                keep[j] = FORBID
            } else if c.removed[j] {
                keep[j] = keep[a] | keep[b] | bit;
                bit <<= 1;
            }
        }
        Some(Self {
            keep,
            cap: c.saved as u32,
        })
    }
}
#[derive(Default, Clone, Copy)]
struct Proof {
    mask: u64,
    seq: [Step; 5],
    n: usize,
}
impl Proof {
    #[inline]
    fn cost(&self) -> u32 {
        self.n as u32 + self.mask.count_ones()
    }
    #[inline]
    fn push(mut self, z: Step) -> Self {
        self.seq[self.n] = z;
        self.n += 1;
        self
    }
}
struct Context<'a> {
    g: &'a Graph,
    idx: &'a Index,
    price: Price,
    t: V,
    limit: V,
    answer: Proof,
}
impl Context<'_> {
    /// If this value is already in the graph, distinguish keeping its old
    /// proof from constructing it using the cheaper surviving nodes.
    #[inline(always)]
    fn witness(&self, z: V, base: &Proof, limit: u32) -> Option<Proof> {
        if z == 0 || z == self.t || z > self.limit || base.cost() >= limit {
            return None;
        }
        let mut cap = limit;
        let mut best = None;
        if let Some(&j) = self.g.ids.get(&z) {
            let mut pay = *base;
            pay.mask |= self.price.keep[j];
            if pay.cost() < cap {
                cap = pay.cost();
                best = Some(pay);
                if cap <= base.cost() + 1 {
                    return best;
                }
            }
        }
        if base.cost() + 1 >= cap {
            return best;
        }
        let mut u = self.idx.buckets[slot(z, self.idx.mask)];
        while u != 0 {
            let d = self.idx.pairs[(u - 1) as usize];
            u = d.next;
            if d.z != z {
                continue;
            }
            let (a, b) = (d.a as usize, d.b as usize);
            let mut pay = *base;
            pay.mask |= self.price.keep[a] | self.price.keep[b];
            let cost = pay.cost() + 1;
            if cost < cap {
                let q = Step::new(self.g.s[a].z, d.op, self.g.s[b].z, z);
                best = Some(pay.push(q));
                cap = cost;
                if cost == base.cost() + 1 {
                    break;
                }
            }
        }
        best
    }
    #[inline(always)]
    fn save(&mut self, v: Proof) {
        if v.cost() < self.price.cap {
            self.price.cap = v.cost();
            self.answer = v
        }
    }
    #[inline(always)]
    fn one_more(&mut self, a: V, pre: &Proof) {
        let t = self.t;
        if a == t || pre.cost() + 1 >= self.price.cap {
            return;
        }
        let d = t.abs_diff(a);
        if let Some(x) = self.witness(d, pre, self.price.cap - 1) {
            self.save(x.push(if a > t { minus(a, d) } else { plus(a, d) }))
        }
        if let Some(x) = self.witness(t + a, pre, self.price.cap - 1) {
            self.save(x.push(minus(t + a, a)))
        }
        if a > 1
            && t % a == 0
            && let Some(x) = self.witness(t / a, pre, self.price.cap - 1)
        {
            self.save(x.push(mul(t / a, a)))
        }
        if a > t
            && a % t == 0
            && let Some(x) = self.witness(a / t, pre, self.price.cap - 1)
        {
            self.save(x.push(div(a, a / t)))
        }
    }
    #[inline(always)]
    fn product(&mut self, d: V, v: &Proof) {
        if d < 2 || d >= self.t || v.cost() + 2 >= self.price.cap {
            return;
        }
        let q = self.t / d;
        for y in [q, q + 1] {
            let z = d * y;
            if y <= 1 || z > self.limit || z == self.t {
                continue;
            }
            let a = z.abs_diff(self.t);
            // Branches that do not both require another materialization
            // can be admitted even when the remaining budget is only 3.
            let Some(first) = self.witness(a, v, self.price.cap - 2) else {
                continue;
            };
            let Some(qp) = self.witness(y, &first, self.price.cap - 2) else {
                continue;
            };
            let proof = qp
                .push(mul(y, d))
                .push(if z > self.t { minus(z, a) } else { plus(z, a) });
            self.save(proof)
        }
    }
    fn probe(&mut self, wide: bool) {
        let t = self.t;
        let nodes = &self.g.s;
        for (i, s) in nodes.iter().enumerate() {
            let mask = self.price.keep[i];
            if mask == FORBID {
                continue;
            }
            let v = Proof {
                mask,
                ..Proof::default()
            };
            self.one_more(s.z, &v);
            self.product(s.z, &v);
            if self.price.cap == 1 {
                return;
            }
        }
        if self.price.cap <= 3 {
            return;
        }
        // Price two successive inverse instructions. Handle non-nearest
        // shifts as well as divisors preceding a final signed correction.
        for (i, step) in nodes.iter().enumerate() {
            let a = step.z;
            let mask = self.price.keep[i];
            if mask.count_ones() + 3 >= self.price.cap {
                continue;
            }
            for z in [
                t.abs_diff(a),
                t + a,
                if a > 1 && t % a == 0 { t / a } else { 0 },
            ] {
                if z == 0 || z > self.limit || z == t {
                    continue;
                }
                let last = if z == t + a {
                    minus(z, a)
                } else if z == t.abs_diff(a) {
                    if t > a { plus(z, a) } else { minus(a, z) }
                } else {
                    mul(z, a)
                };
                for (j, e) in nodes.iter().enumerate() {
                    let d = e.z;
                    if d < 2 || d >= z || z % d != 0 {
                        continue;
                    }
                    let pre = Proof {
                        mask: mask | self.price.keep[j],
                        ..Proof::default()
                    };
                    if let Some(proof) = self.witness(z / d, &pre, self.price.cap - 2) {
                        self.save(proof.push(mul(z / d, d)).push(last))
                    }
                }
            }
        }
        if !wide || self.price.cap <= 3 {
            return;
        }
        for e in &self.idx.pairs {
            let z = e.z;
            if z == t || z < 2 {
                continue;
            }
            let (a, b) = (e.a as usize, e.b as usize);
            let mask = self.price.keep[a] | self.price.keep[b];
            if mask.count_ones() + 3 >= self.price.cap {
                continue;
            }
            let p = Proof {
                mask,
                ..Proof::default()
            }
            .push(Step::new(nodes[a].z, e.op, nodes[b].z, z));
            if self.price.cap > 3 {
                self.one_more(z, &p)
            }
            if z >= 64 && z <= 1 << 28 && z < t {
                self.product(z, &p)
            }
        }
    }
}

pub fn run(p: &Puzzle, start: &Prog, s: &mut Counts, seed: V, width: usize, rounds: usize) -> Prog {
    if start.len() <= p.required() {
        return start.clone();
    }
    let mut best = start.clone();
    for r in 0..rounds {
        let mut g = Graph::compact(p, &decode(p, &best).unwrap());
        let index = Index::new(&g, p.l);
        let mut jobs = vec![];
        let mut wide_budget = width;
        for i in g.n..g.s.len() {
            let c = g.cut(&[i]);
            if c.saved < 2 {
                continue;
            }
            let x = g.s[i].z;
            let merit = (c.saved as i32 * 6 - bits(x) as i32) * 4
                + ((mix(x ^ seed ^ r as u64) % 25) as i32);
            jobs.push((std::cmp::Reverse(merit), i));
        }
        jobs.sort_unstable();
        let mut moves = vec![];
        for (_, i) in jobs {
            let Some(price) = Price::new(&g, i) else {
                continue;
            };
            let t = g.s[i].z;
            let orig = price.cap;
            let mut ctx = Context {
                g: &g,
                idx: &index,
                price,
                t,
                limit: p.l,
                answer: Proof::default(),
            };
            let wide = wide_budget > 0 && orig > 3;
            if wide {
                wide_budget -= 1
            }
            ctx.probe(wide);
            if ctx.price.cap < orig {
                moves.push((std::cmp::Reverse(orig - ctx.price.cap), t, ctx.answer))
            }
            s.calls += 1;
        }
        moves.sort_unstable_by_key(|x| (x.0, x.1));
        let before = best.len();
        for (_, t, v) in moves {
            let Some(&j) = g.ids.get(&t) else { continue };
            let mut c = g.cut(&[j]);
            // Recompute liveness after replacement instead of deleting all
            // private ancestors up front. Graph::patch also rejects cycles.
            c.removed.fill(false);
            c.removed[j] = true;
            if let Some(h) = g.patch(p, &c, &v.seq[..v.n])
                && let Some(q) = h.allocate(48, true, best.len() - 1)
                && decode(p, &q).is_some()
            {
                g = h;
                best = q;
                s.changes += 1
            }
        }
        if before == best.len() {
            break;
        }
    }
    best
}
#[test]
fn shared_ancestors_charged_once() {
    use crate::pool::*;
    let p = Puzzle {
        id: String::new(),
        start: vec![2, 3],
        t: vec![25],
        l: 1000,
        family: String::new(),
        idx: 0,
    };
    let g = Graph::compact(&p, &[plus(2, 3), mul(5, 2), mul(5, 3), plus(10, 15)]);
    let a = Price::new(&g, g.ids[&25]).unwrap();
    assert_eq!(a.cap, 4);
    assert_eq!((a.keep[g.ids[&10]] | a.keep[g.ids[&15]]).count_ones(), 3);
    assert_eq!(a.keep[g.ids[&25]], FORBID);
}
