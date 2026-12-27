//! A second, integer-cost beam. In contrast with the learned search it
//! enumerates every live one-operation radix at the root. The packed F2
//! direct map may miss collisions, never accept an inexact key.
use crate::{dag::*, data::*, lns::Counts};
const DIRECT: usize = 65536;
const SPAN: usize = 1 << 20;
const FAIL: u32 = u32::MAX;
const TWO: u32 = 1 << 31;
const MAGIC: u64 = 0x9e3779b97f4a7c15;
#[inline(always)]
fn slot(v: V) -> usize {
    if v < DIRECT as V {
        v as usize
    } else {
        DIRECT + ((v.wrapping_mul(MAGIC) >> 44) as usize)
    }
}
#[derive(Clone, Copy)]
struct Term {
    v: V,
    mask: V,
    recipe: u32,
}
struct Bank {
    t: Vec<Term>,
    first: Vec<u32>,
    second: Vec<V>,
    raw: usize,
    limit: V,
}
#[inline]
fn make(a: V, b: V, z: V, op: u32) -> Step {
    match op {
        0 => Step::new(a, b'+', b, z),
        1 => Step::new(a, b'-', b, z),
        2 => Step::new(b, b'-', a, z),
        3 => Step::new(a, b'*', b, z),
        4 => Step::new(a, b'/', b, z),
        5 => Step::new(b, b'/', a, z),
        _ => unreachable!(),
    }
}
#[inline(always)]
fn enumerate(a: V, b: V, lim: V, mut emit: impl FnMut(V, u32)) {
    if a + b <= lim {
        emit(a + b, 0)
    }
    if a > b {
        if a - b <= lim {
            emit(a - b, 1)
        }
        if b > 1 && a % b == 0 && a / b <= lim {
            emit(a / b, 4)
        }
    } else if a < b {
        if b - a <= lim {
            emit(b - a, 2)
        }
        if a > 1 && b % a == 0 && b / a <= lim {
            emit(b / a, 5)
        }
    } else {
        emit(1, 4)
    }
    if let Some(v) = a.checked_mul(b).filter(|&v| v <= lim) {
        emit(v, 3)
    }
}
impl Bank {
    fn build(p: &Puzzle, g: &Graph, idx: &[usize]) -> Self {
        let n = g.s.len();
        assert!(n < 512);
        let mut masks = vec![0u64; n];
        for (i, &j) in idx.iter().enumerate() {
            let c = g.cut(&[j]);
            for (m, &blocked) in masks.iter_mut().zip(&c.blocked) {
                if blocked {
                    *m |= 1u64 << i
                }
            }
        }
        let mut b = Self {
            t: Vec::with_capacity(n * n * 2),
            first: vec![FAIL; (4 * n * n + 1).next_power_of_two()],
            second: vec![0; SPAN + DIRECT],
            raw: n,
            limit: p.l,
        };
        for (i, s) in g.s.iter().enumerate() {
            b.insert(Term {
                v: s.z,
                mask: masks[i],
                recipe: 0,
            });
        }
        for i in 0..n {
            for j in 0..=i {
                let base = ((i as u32) << 12) | ((j as u32) << 3);
                let mask = masks[i] | masks[j];
                enumerate(g.s[i].z, g.s[j].z, p.l, |v, op| {
                    b.insert(Term {
                        v,
                        mask,
                        recipe: base | op,
                    })
                })
            }
        }
        let lim = p.l.min(u32::MAX as V);
        let mut small: Vec<_> = (0..n).filter(|&j| b.t[j].v <= lim).collect();
        small
            .sort_unstable_by_key(|&j| (b.t[j].mask.count_ones(), std::cmp::Reverse(g.uses[j]), j));
        for i in n..b.t.len() {
            let a = b.t[i].v;
            if a > lim {
                continue;
            }
            let hi = TWO | ((i as u32) << 12);
            for &j in &small {
                let key = hi | ((j as u32) << 3);
                let x = b.t[j].v;
                enumerate(a, x, lim, |z, op| {
                    let cell = &mut b.second[slot(z)];
                    if *cell == 0 {
                        *cell = ((key | op) as V) << 32 | z;
                    }
                })
            }
        }
        b
    }
    fn insert(&mut self, t: Term) {
        let mask = self.first.len() - 1;
        let mut pos = mix(t.v) as usize & mask;
        loop {
            let k = self.first[pos] as usize;
            if k == FAIL as usize {
                self.first[pos] = self.t.len() as u32;
                self.t.push(t);
                return;
            }
            if self.t[k].v == t.v {
                if k >= self.raw && t.mask.count_ones() < self.t[k].mask.count_ones() {
                    self.t[k] = t
                }
                return;
            }
            pos = (pos + 1) & mask;
        }
    }
    #[inline(always)]
    fn find(&self, v: V, forbid: V) -> u32 {
        if v == 0 || v > self.limit {
            return FAIL;
        }
        let mask = self.first.len() - 1;
        let mut pos = mix(v) as usize & mask;
        loop {
            let id = self.first[pos];
            if id == FAIL {
                break;
            }
            let a = self.t[id as usize];
            if a.v == v {
                if a.mask & forbid == 0 {
                    return id;
                }
                break;
            }
            pos = (pos + 1) & mask;
        }
        if v <= u32::MAX as V {
            let code = self.second[slot(v)];
            if code as u32 == v as u32 {
                let key = (code >> 32) as u32;
                let x = ((key & !TWO) >> 12) as usize;
                let y = ((key >> 3) & 511) as usize;
                if (self.t[x].mask | self.t[y].mask) & forbid == 0 {
                    return key;
                }
            }
        }
        FAIL
    }
    #[inline(always)]
    fn cost(&self, id: u32) -> usize {
        if id == FAIL {
            99
        } else if id & TWO != 0 {
            2
        } else {
            (id as usize >= self.raw) as usize
        }
    }
    fn emit(&self, v: V, id: u32, out: &mut Vec<Step>) {
        if (id as usize) < self.raw {
            return;
        }
        let code = if id & TWO != 0 {
            id & !TWO
        } else {
            self.t[id as usize].recipe
        };
        let (i, j) = ((code >> 12) as usize, ((code >> 3) & 511) as usize);
        let a = self.t[i].v;
        let b = self.t[j].v;
        if id & TWO != 0 {
            self.emit(a, i as u32, out)
        }
        out.push(make(a, b, v, code & 7))
    }
}
#[derive(Clone, Copy, Default)]
struct Arc {
    m: u32,
    c: u32,
    op: u8,
}
#[derive(Clone, Copy)]
struct Node {
    v: V,
    edge: Arc,
    parent: usize,
}
struct Walker<'a> {
    bank: &'a Bank,
    bit: V,
    width: usize,
    cap: usize,
    buckets: Vec<Vec<Node>>,
    seen: Vec<Node>,
    best: Vec<Step>,
    cost: usize,
    par: usize,
}
impl Walker<'_> {
    fn finish(&mut self, mut node: Node, id: u32) {
        let b = self.bank;
        self.best.clear();
        b.emit(node.v, id, &mut self.best);
        while node.edge.op != 0 {
            let x = node.v;
            let e = node.edge;
            node = self.seen[node.parent];
            let t = node.v;
            let m = b.t[e.m as usize].v;
            b.emit(m, e.m, &mut self.best);
            if e.op == b'p' || e.op == b'r' {
                let (q, r) = if e.op == b'p' {
                    (x, t.abs_diff(x * m))
                } else {
                    (if t % m == x { t / m } else { t / m + 1 }, x)
                };
                let aux = if e.op == b'p' { r } else { q };
                b.emit(aux, e.c, &mut self.best);
                self.best.push(Step::new(m, b'*', q, m * q));
                self.best
                    .push(Step::new(m * q, if m * q < t { b'+' } else { b'-' }, r, t));
            } else if e.op == b'R' {
                self.best.push(Step::new(m, b'-', x, t));
            } else {
                self.best.push(Step::new(x, e.op, m, t));
            }
        }
        self.cap = self.best.len()
    }
    #[inline(always)]
    fn offer(&mut self, v: V, key: u32, cost: usize, edge: Arc) {
        let k = self.cost + cost;
        if k >= self.cap {
            return;
        }
        if key != FAIL {
            if k + self.bank.cost(key) < self.cap {
                self.finish(
                    Node {
                        v,
                        edge,
                        parent: self.par,
                    },
                    key,
                )
            }
            return;
        }
        if k + 3 >= self.cap || v == 0 || v >= self.seen[self.par].v {
            return;
        }
        let q = &mut self.buckets[k];
        if q.len() == self.width && q.last().unwrap().v <= v {
            return;
        }
        let j = q.partition_point(|a| a.v < v);
        if j < q.len() && q[j].v == v {
            return;
        }
        if q.len() == self.width {
            q.pop();
        }
        q.insert(
            j,
            Node {
                v,
                edge,
                parent: self.par,
            },
        )
    }
    #[inline(always)]
    fn split(&mut self, t: V, d: V, m: u32, q: V, r: V, charge: usize) {
        if self.cost + charge + 2 >= self.cap || q < 2 || r == 0 {
            return;
        }
        let b = self.bank;
        let qid = b.find(q, self.bit);
        let rid = b.find(r, self.bit);
        if rid != FAIL {
            self.offer(
                q,
                qid,
                charge + 2 + b.cost(rid),
                Arc {
                    m,
                    c: rid,
                    op: b'p',
                },
            );
        } else if qid != FAIL && (t % d == r || r != d / 2) {
            self.offer(
                r,
                rid,
                charge + 2 + b.cost(qid),
                Arc {
                    m,
                    c: qid,
                    op: b'r',
                },
            );
        }
    }
    fn expand(&mut self, t: V) {
        let b = self.bank;
        let size = if self.cost == 0 { b.t.len() } else { b.raw };
        for i in 0..size {
            let term = b.t[i];
            let d = term.v;
            let m = i as u32;
            let charge = (i >= b.raw) as usize;
            if self.cost + charge + 1 >= self.cap {
                break;
            }
            if term.mask & self.bit != 0 || t == d {
                continue;
            }
            if charge == 0 || self.cost + 3 < self.cap {
                let v = t.abs_diff(d);
                let id = b.find(v, self.bit);
                self.offer(
                    v,
                    id,
                    charge + 1,
                    Arc {
                        m,
                        c: 0,
                        op: if d < t { b'+' } else { b'R' },
                    },
                );
                if t + d <= b.limit {
                    let k = b.find(t + d, self.bit);
                    if k != FAIL {
                        self.offer(t + d, k, charge + 1, Arc { m, c: 0, op: b'-' })
                    }
                }
            }
            if d < 2 {
                continue;
            }
            if d < t {
                let q = t / d;
                let r = t % d;
                if r == 0 {
                    self.offer(
                        q,
                        b.find(q, self.bit),
                        charge + 1,
                        Arc { m, c: 0, op: b'*' },
                    )
                } else if self.cost + charge + 2 < self.cap {
                    self.split(t, d, m, q, r, charge);
                    if t + (d - r) <= b.limit && r != d - r {
                        self.split(t, d, m, q + 1, d - r, charge);
                    }
                }
            }
            if d <= b.limit / t {
                let v = t * d;
                let id = b.find(v, self.bit);
                if id != FAIL {
                    self.offer(v, id, charge + 1, Arc { m, c: 0, op: b'/' })
                }
            }
        }
    }
    fn attempt(bank: &Bank, t: V, bit: V, cap: usize, width: usize) -> Vec<Step> {
        let mut w = Walker {
            bank,
            bit,
            width,
            cap,
            buckets: vec![vec![]; cap],
            seen: vec![],
            best: vec![],
            cost: 0,
            par: 0,
        };
        let id = bank.find(t, bit);
        if bank.cost(id) < cap {
            bank.emit(t, id, &mut w.best);
            return w.best;
        }
        w.buckets[0].push(Node {
            v: t,
            edge: Arc::default(),
            parent: 0,
        });
        for k in 0..cap {
            if k + 3 >= w.cap {
                break;
            }
            w.cost = k;
            for j in 0..w.buckets[k].len() {
                if k + 3 >= w.cap {
                    break;
                }
                let state = w.buckets[k][j];
                if w.seen.iter().any(|a| a.v == state.v) {
                    continue;
                }
                w.par = w.seen.len();
                w.seen.push(state);
                w.expand(state.v)
            }
        }
        w.best
    }
}
pub fn run(p: &Puzzle, start: &Prog, width: usize, rounds: usize) -> (Prog, Counts) {
    let mut best = start.clone();
    let mut stats = Counts::default();
    for _ in 0..rounds {
        let mut g = Graph::compact(p, &decode(p, &best).unwrap());
        if g.s.len() >= 512 {
            break;
        }
        let mut candidates = (g.n..g.s.len())
            .map(|i| (i, g.cut(&[i]).saved))
            .filter(|&(_, n)| n >= 4)
            .collect::<Vec<_>>();
        candidates.sort_unstable_by_key(|&(i, n)| std::cmp::Reverse((g.goal[i], n, g.uses[i], i)));
        candidates.truncate(64);
        let roots = candidates.iter().map(|x| x.0).collect::<Vec<_>>();
        if roots.is_empty() {
            break;
        }
        let b = Bank::build(p, &g, &roots);
        stats.peak = stats.peak.max(b.second.iter().filter(|&&c| c != 0).count());
        let mut proposals = vec![];
        for (j, &(i, n)) in candidates.iter().enumerate() {
            let t = g.s[i].z;
            stats.calls += 1;
            let patch = Walker::attempt(&b, t, 1 << j, n, width);
            if !patch.is_empty() {
                assert!(
                    patch
                        .iter()
                        .all(|e| arith(e.a, e.op, e.b, p.l) == Some(e.z))
                );
                proposals.push((n - patch.len(), t, patch))
            }
        }
        proposals.sort_by_key(|a| std::cmp::Reverse(a.0));
        let before = best.len();
        for (_, t, v) in proposals {
            if let Some(&j) = g.ids.get(&t)
                && let Some(h) = g.patch(p, &g.cut(&[j]), &v)
                && let Some(prog) = h.allocate(48, true, best.len() - 1)
            {
                best = prog;
                g = h;
                stats.changes += 1
            }
        }
        if best.len() == before {
            break;
        }
    }
    (best, stats)
}
