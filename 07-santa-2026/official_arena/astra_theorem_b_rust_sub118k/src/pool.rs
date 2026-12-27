//! Live bank and exact witnesses. A P1 value has one recorded instruction.
//! P2 is queried lazily, so the bank changes after every accepted repair.
use crate::{data::*, theorem::nearest};
#[derive(Clone)]
pub struct Pool {
    pub limit: V,
    pub live: Vec<V>,
    pub set: Set,
    pub one: Map<Step>,
    pub val: Vec<V>,
}
#[inline]
pub fn plus(a: V, b: V) -> Step {
    Step::new(a, b'+', b, a + b)
}
#[inline]
pub fn minus(a: V, b: V) -> Step {
    Step::new(a, b'-', b, a - b)
}
#[inline]
pub fn mul(a: V, b: V) -> Step {
    Step::new(a, b'*', b, a * b)
}
#[inline]
pub fn div(a: V, b: V) -> Step {
    Step::new(a, b'/', b, a / b)
}
pub fn shift(a: V, d: i64) -> Step {
    if d >= 0 {
        plus(a, d as V)
    } else {
        minus(a, d.unsigned_abs())
    }
}
pub fn adjust(a: V, d: i64, l: V) -> Option<V> {
    a.checked_add_signed(d).filter(|&v| v > 0 && v <= l)
}
#[inline]
fn offer(s: Step, set: &Set, m: &mut Map<Step>, val: &mut Vec<V>) {
    if set.contains(&s.z) {
        return;
    }
    if let std::collections::hash_map::Entry::Vacant(e) = m.entry(s.z) {
        val.push(s.z);
        e.insert(s);
    }
}
impl Pool {
    pub fn from(v: &[V], limit: V) -> Self {
        let mut b = Self {
            limit,
            live: Vec::new(),
            set: Set::default(),
            one: Map::default(),
            val: vec![],
        };
        b.one.reserve(v.len() * v.len() * 2);
        for &x in v {
            b.add(x)
        }
        b
    }
    pub fn add(&mut self, x: V) {
        if !self.set.insert(x) {
            return;
        }
        self.live.push(x);
        self.one.remove(&x);
        for &y in &self.live {
            let (a, b) = (x.max(y), x.min(y));
            let mut save = |s| offer(s, &self.set, &mut self.one, &mut self.val);
            if a + b <= self.limit {
                save(plus(a, b))
            }
            if a > b {
                save(minus(a, b))
            }
            if (a as u128 * b as u128) <= self.limit as u128 {
                save(mul(a, b))
            }
            if a % b == 0 {
                save(div(a, b))
            }
        }
    }
    #[inline]
    pub fn cost(&self, t: V) -> usize {
        if self.set.contains(&t) {
            0
        } else if self.one.contains_key(&t) {
            1
        } else {
            2
        }
    }
    #[inline]
    pub fn emit(&self, v: V, p: &mut Vec<Step>) -> bool {
        if self.set.contains(&v) {
            true
        } else if let Some(&e) = self.one.get(&v) {
            p.push(e);
            true
        } else {
            false
        }
    }
    pub fn cheap(&self, t: V) -> Option<Vec<Step>> {
        let mut out = vec![];
        if self.emit(t, &mut out) {
            Some(out)
        } else {
            None
        }
    }
    fn inverse(&self, t: V, b: V) -> Option<(Step, Step)> {
        if t != b
            && let Some(&e) = self.one.get(&t.abs_diff(b))
        {
            return Some((e, if t > b { plus(e.z, b) } else { minus(b, e.z) }));
        }
        if t + b <= self.limit
            && let Some(&e) = self.one.get(&(t + b))
        {
            return Some((e, minus(e.z, b)));
        }
        if b > 1
            && t % b == 0
            && let Some(&e) = self.one.get(&(t / b))
        {
            return Some((e, mul(e.z, b)));
        }
        if b > t
            && b % t == 0
            && let Some(&e) = self.one.get(&(b / t))
        {
            return Some((e, div(b, e.z)));
        }
        None
    }
    pub fn two(&self, t: V) -> Option<Vec<Step>> {
        if let Some(v) = self.cheap(t) {
            return Some(v);
        }
        for &b in &self.live {
            if let Some((x, y)) = self.inverse(t, b) {
                return Some(vec![x, y]);
            }
        }
        let s = t.isqrt();
        if s * s == t
            && let Some(&e) = self.one.get(&s)
        {
            return Some(vec![e, mul(s, s)]);
        }
        None
    }
    pub fn three(&self, t: V) -> Option<Vec<Step>> {
        if let Some(v) = self.two(t) {
            return Some(v);
        }
        for &b in &self.val {
            if let Some((e, f)) = self.inverse(t, b)
                && let Some(&s) = self.one.get(&b)
            {
                return Some(vec![s, e, f]);
            }
        }
        // (a*b +/- c)*d, (a*b)*c +/- d and the corresponding sums.
        for &a in &self.live {
            if a > 1
                && t % a == 0
                && let Some(mut q) = self.two(t / a)
            {
                q.push(mul(t / a, a));
                return Some(q);
            }
            for y in [t.abs_diff(a), t + a] {
                if y == 0 || y > self.limit {
                    continue;
                }
                for &d in &self.live {
                    if d > 1
                        && y % d == 0
                        && let Some(&s) = self.one.get(&(y / d))
                    {
                        return Some(vec![
                            s,
                            mul(s.z, d),
                            if y == t + a {
                                minus(y, a)
                            } else if a > t {
                                minus(a, y)
                            } else {
                                plus(y, a)
                            },
                        ]);
                    }
                }
            }
        }
        None
    }
    pub fn four(&self, t: V) -> Option<Vec<Step>> {
        if let Some(v) = self.three(t) {
            return Some(v);
        }
        for &d in self.live.iter().chain(self.val.iter()) {
            if d < 2 || d >= t {
                continue;
            }
            let q = nearest(t, d);
            let r = t.abs_diff(q * d);
            if q < 2 || q * d > self.limit {
                continue;
            }
            if r == 0 {
                if let Some(mut w) = self.two(q) {
                    self.emit(d, &mut w);
                    w.push(mul(q, d));
                    return Some(w);
                }
            } else if self.cost(r) < 2
                && self.cost(q) < 2
                && self.cost(q) + self.cost(d) + self.cost(r) <= 2
            {
                let mut w = vec![];
                self.emit(q, &mut w);
                self.emit(d, &mut w);
                w.push(mul(q, d));
                self.emit(r, &mut w);
                w.push(shift(q * d, t as i64 - (q * d) as i64));
                return Some(w);
            }
        }
        None
    }
}
/// Track the entire value DAG separately from the bank chosen for cheaply
/// materializing constants. Unused prebuilt helpers vanish during compaction.
pub struct Builder {
    pub b: Pool,
    pub have: Set,
    pub ops: Vec<Step>,
    pub limit: V,
    pub wanted: Map<i32>,
}
impl Builder {
    pub fn new(p: &Puzzle) -> Self {
        Self {
            b: Pool::from(&p.start, p.l),
            have: p.start.iter().copied().collect(),
            ops: vec![],
            limit: p.l,
            wanted: Map::default(),
        }
    }
    pub fn put(&mut self, s: Step) {
        if self.have.contains(&s.z) {
            return;
        }
        assert!(
            self.have.contains(&s.a)
                && self.have.contains(&s.b)
                && arith(s.a, s.op, s.b, self.limit) == Some(s.z),
            "invalid {s:?}"
        );
        self.have.insert(s.z);
        self.ops.push(s);
        if s.z <= 16_777_216 && self.b.live.len() < 112 {
            self.b.add(s.z)
        }
    }
    pub fn extend(&mut self, steps: &[Step]) {
        for &s in steps {
            self.put(s)
        }
    }
    pub fn materialize(&mut self, t: V) {
        if self.have.contains(&t) {
            return;
        }
        assert!(t > 0 && t <= self.limit);
        if let Some(v) = self.b.four(t) {
            self.extend(&v);
            return;
        }
        if !self.have.contains(&1) {
            let v = self.b.live[0];
            self.put(div(v, v))
        }
        if t == 1 {
            return;
        }
        if !self.have.contains(&2) {
            self.put(plus(1, 1))
        }
        if t == 2 {
            return;
        }
        let mut best = (u32::MAX, 2, t / 2, 0);
        for &d in self.b.live.iter().chain(self.b.val.iter()) {
            if d < 2 || d >= t {
                continue;
            }
            let dc = self.b.cost(d) as u32;
            for q in [t / d, t / d + 1] {
                if q < 2 || q >= t || q * d > self.limit {
                    continue;
                }
                let r = t as i64 - (q * d) as i64;
                let a = r.unsigned_abs();
                let rc = if a == 0 {
                    0
                } else {
                    match self.b.cost(a) {
                        0 => 10,
                        1 => 20,
                        _ => 25 + 2 * bits(a),
                    }
                };
                let qc = match self.b.cost(q) {
                    0 => 0,
                    1 => 10,
                    _ => 12 + 2 * bits(q),
                };
                let score = 10 * dc + rc + qc;
                if score < best.0 {
                    best = (score, d, q, r)
                }
            }
        }
        let (_, d, q, r) = best;
        if d * q > t && d * q > self.limit || d * q != t && r == 0 {
            self.materialize(t / 2);
            self.put(plus(t / 2, t / 2));
            if t % 2 != 0 {
                self.put(plus(t - 1, 1))
            }
            return;
        }
        self.materialize(d);
        self.materialize(q);
        self.put(mul(d, q));
        if r != 0 {
            self.materialize(r.unsigned_abs());
            self.put(shift(d * q, r))
        }
    }
}
