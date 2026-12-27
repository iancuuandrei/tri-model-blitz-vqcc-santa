use crate::{bank::*, machine::*};
// Path edges run backwards. The first step may be absent, the second is the result.
#[derive(Clone, Copy, Debug, Default)]
struct Arc {
    a: Step,
    b: Step,
}
impl Arc {
    #[inline(always)]
    fn single(e: Step) -> Self {
        Self {
            a: Step::default(),
            b: e,
        }
    }
}
#[derive(Clone, Copy, Default)]
struct Node {
    v: V,
    par: usize,
    edge: Arc,
}
struct Search<'a> {
    b: &'a Bank,
    width: usize,
    buckets: Vec<Vec<Node>>,
    closed: Vec<Node>,
    best: usize,
    solution: Vec<Step>,
    cost: usize,
    par: usize,
    v: V,
    exhaust: bool,
}
impl Search<'_> {
    fn finish(&mut self, mut n: Node, total: usize) {
        self.solution.clear();
        self.b.append(n.v, &mut self.solution);
        while n.edge.b.z != 0 {
            for (idx, e) in [n.edge.a, n.edge.b].into_iter().enumerate() {
                if e.z == 0 {
                    continue;
                }
                if e.a != n.v && (idx == 0 || e.a != n.edge.a.z) {
                    self.b.append(e.a, &mut self.solution)
                }
                if e.b != n.v && (idx == 0 || e.b != n.edge.a.z) && e.b != e.a {
                    self.b.append(e.b, &mut self.solution)
                }
                self.solution.push(e);
            }
            n = self.closed[n.par];
        }
        debug_assert!(self.solution.len() <= total);
        self.best = self.solution.len();
    }
    #[inline(always)]
    fn offer(&mut self, v: V, c: u8, x: u8, edge: Arc) {
        let k = self.cost + c as usize;
        if k >= self.best {
            return;
        }
        let n = Node {
            v,
            par: self.par,
            edge,
        };
        if x <= 2 {
            if k + (x as usize) < self.best {
                self.finish(n, k + x as usize)
            }
        } else if k + 3 < self.best && v < self.v {
            let q = &mut self.buckets[k];
            if q.len() == self.width && q.last().unwrap().v <= v {
                return;
            }
            let at = q.partition_point(|a| a.v < v);
            if at < q.len() && q[at].v == v {
                return;
            }
            if q.len() == self.width {
                q.pop();
            }
            q.insert(at, n);
        }
    }
    #[inline(always)]
    fn shift(&mut self, t: V, d: V, c: u8) {
        if t != d {
            let v = t.abs_diff(d);
            let k = self.b.cost(v);
            if k <= 2 || v < t {
                let e = if d < t { add(v, d) } else { sub(d, v) };
                self.offer(v, c + 1, k, Arc::single(e));
            }
        }
        if t + d <= self.b.limit {
            let v = t + d;
            let k = self.b.cost(v);
            if k <= 2 {
                self.offer(v, c + 1, k, Arc::single(sub(v, d)))
            }
        }
        if d > 1 && t <= self.b.limit / d {
            let v = t * d;
            let k = self.b.cost(v);
            if k <= 2 {
                self.offer(v, c + 1, k, Arc::single(div(v, d)))
            }
        }
    }
    #[inline(always)]
    fn split(&mut self, d: V, c: u8, q: V, r: V, up: bool) {
        let kc = self.cost + c as usize + 2;
        if kc >= self.best {
            return;
        }
        let a = self.b.cost(q);
        let b = self.b.cost(r);
        if b > 2 && a > 2 {
            return;
        }
        let p = mul(d, q);
        let z = if up { sub(p.z, r) } else { add(p.z, r) };
        let edge = Arc { a: p, b: z };
        if b <= 2 {
            self.offer(q, c + 2 + b, a, edge)
        } else if a <= 2 {
            self.offer(r, c + 2 + a, b, edge)
        }
    }
    fn expand(&mut self) {
        let t = self.v;
        let bank = self.b;
        let limit = bank.limit;
        let max_c = if self.exhaust {
            V::MAX
        } else {
            (t / 2).max(1 << 24)
        };
        // A square can use its recursively synthesized operand twice.
        let x = t.isqrt();
        for u in [x, x + 1] {
            let sq = u * u;
            if sq > limit {
                continue;
            }
            if sq == t {
                self.offer(u, 1, bank.cost(u), Arc::single(mul(u, u)));
            } else {
                let d = t.abs_diff(sq);
                let c = bank.cost(d);
                if c <= 2 {
                    let b = if t > sq { add(sq, d) } else { sub(sq, d) };
                    self.offer(u, c + 2, bank.cost(u), Arc { a: mul(u, u), b });
                }
            }
        }
        // Search the affine closure. A quotient and signed remainder can swap
        // roles, allowing a very large previous target to be the anchor.
        for &Term { v: d, cost: c } in &bank.ts {
            if self.cost + 3 >= self.best {
                return;
            }
            if c == 0 || d < t.saturating_mul(2) || t < 1 << 29 {
                self.shift(t, d, c)
            }
            if d < 2 || d >= t || d > max_c {
                continue;
            }
            let q = t / d;
            let r = t % d;
            if r == 0 {
                self.offer(q, c + 1, bank.cost(q), Arc::single(mul(d, q)));
            } else {
                self.split(d, c, q, r, false);
                if t + (d - r) <= limit {
                    self.split(d, c, q + 1, d - r, true)
                }
            }
        }
        // Noncanonical digits, exact division ladders, and shifted products.
        for &d in &bank.bases {
            if self.cost + 3 >= self.best {
                return;
            }
            if d <= 1 || d >= t {
                continue;
            }
            for &r in &bank.bases {
                if r < d {
                    continue;
                }
                if t > r && (t - r) % d == 0 {
                    let q = (t - r) / d;
                    self.offer(
                        q,
                        2,
                        bank.cost(q),
                        Arc {
                            a: mul(d, q),
                            b: add(t - r, r),
                        },
                    );
                }
                if t + r <= limit && (t + r) % d == 0 {
                    let q = (t + r) / d;
                    self.offer(
                        q,
                        2,
                        bank.cost(q),
                        Arc {
                            a: mul(d, q),
                            b: sub(t + r, r),
                        },
                    );
                }
                if r > t && (r - t) % d == 0 {
                    let q = (r - t) / d;
                    self.offer(
                        q,
                        2,
                        bank.cost(q),
                        Arc {
                            a: mul(d, q),
                            b: sub(r, r - t),
                        },
                    );
                }
            }
            if t <= limit / d {
                let x = t * d;
                let at = bank.sorted.partition_point(|a| a.v < x);
                for &Term { v: u, cost: c } in
                    &bank.sorted[at.saturating_sub(2)..(at + 2).min(bank.sorted.len())]
                {
                    if u == x {
                        continue;
                    }
                    let v = u.abs_diff(x);
                    let a = if u > x { sub(u, v) } else { add(u, v) };
                    self.offer(v, 2 + c, bank.cost(v), Arc { a, b: div(x, d) });
                }
            }
        }
    }
}
pub fn synth(b: &Bank, target: V, width: usize, cutoff: usize, exhaust: bool) -> Option<Prog> {
    if b.cost(target) <= 2 {
        let mut g = vec![];
        b.append(target, &mut g);
        return (g.len() < cutoff).then_some(g);
    }
    let bound = cutoff.min(140);
    let mut s = Search {
        b,
        width,
        buckets: (0..bound).map(|_| vec![]).collect(),
        closed: vec![],
        best: bound,
        solution: vec![],
        cost: 0,
        par: 0,
        v: target,
        exhaust,
    };
    if bound <= 3 {
        return None;
    }
    s.buckets[0].push(Node {
        v: target,
        ..Node::default()
    });
    // A bit-cost estimate only orders / truncates the beam; terminal hits
    // always use represented costs and exact checked values.
    let rate = (b.n as f32).log2() + if exhaust { 1.4 } else { 0.8 };
    for k in 0..bound {
        if k + 3 >= s.best {
            break;
        }
        s.cost = k;
        for i in 0..s.buckets[k].len() {
            let n = s.buckets[k][i];
            if k + 3 >= s.best {
                break;
            }
            if k > 0 && n.v.ilog2() as f32 > (s.best - k) as f32 * rate + 6.0 {
                break;
            }
            if s.closed.iter().any(|a| a.v == n.v) {
                continue;
            }
            s.v = n.v;
            s.par = s.closed.len();
            s.closed.push(n);
            s.expand();
        }
    }
    (s.best < bound).then_some(s.solution)
}
