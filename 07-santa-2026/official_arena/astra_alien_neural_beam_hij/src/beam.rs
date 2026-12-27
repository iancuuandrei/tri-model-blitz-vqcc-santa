//! Backward beam over exact RPN suffixes. The suffix always consumes one positive residual.
use crate::{data::*, dict::*, learn::*};
use std::cmp::Ordering;

#[derive(Clone, Copy, Debug, Default)]
pub struct Edge {
    // t = (m*q +/- c)/d or (c - m*q)/d. 0 means no multiplier, addend or divisor.
    pub m: Atom,
    pub q: Atom,
    pub c: Atom,
    pub d: Atom,
    pub t: V,
    pub join: u8,
}
#[inline]
pub fn lit(v: V) -> Atom {
    Atom { v, key: 0 }
}
impl Edge {
    #[inline]
    pub fn new(t: V, m: Atom, q: Atom, c: Atom, d: Atom) -> Self {
        Self {
            t,
            m,
            q,
            c,
            d,
            join: b'*',
        }
    }
    #[inline]
    pub fn cost(self) -> usize {
        self.m.cost()
            + self.q.cost()
            + self.c.cost()
            + self.d.cost()
            + (self.m.v != 0) as usize
            + (self.c.v != 0) as usize
            + (self.d.v != 0) as usize
    }
    pub fn emit(&self, d: &Dict, out: &mut Vec<Step>) -> bool {
        for a in [self.m, self.q, self.c, self.d] {
            d.emit(a, out)
        }
        let mut v = self.q.v;
        if self.m.v != 0 {
            let Some(z) = arith(self.m.v, self.join, v, d.l) else {
                return false;
            };
            if z > d.l {
                return false;
            }
            out.push(Step::new(self.m.v, self.join, v, z));
            v = z;
        }
        let z = self.t.saturating_mul(self.d.v.max(1));
        if z > d.l {
            return false;
        }
        let c = self.c.v;
        if c != 0 {
            if v + c == z {
                out.push(Step::new(v, b'+', c, z))
            } else if v > c && v - c == z {
                out.push(Step::new(v, b'-', c, z))
            } else if c > v && c - v == z {
                out.push(Step::new(c, b'-', v, z))
            } else {
                return false;
            }
        } else if v != z {
            return false;
        }
        if self.d.v != 0 {
            out.push(Step::new(z, b'/', self.d.v, self.t))
        }
        true
    }
}
#[derive(Clone)]
struct State {
    r: V,
    path: Vec<Step>,
}
#[derive(Clone, Copy)]
struct Choice {
    r: V,
    parent: usize,
    edge: Edge,
    g: usize,
    key: f64,
}
fn cmp(a: &Choice, b: &Choice) -> Ordering {
    a.key
        .total_cmp(&b.key)
        .then(a.g.cmp(&b.g))
        .then(a.r.cmp(&b.r))
}
pub struct Ctx<'a> {
    pub lookahead: bool,
    pub cache: &'a FeatureCache,
    pub d: &'a Dict,
    pub full: &'a Map<V>,
    pub gravity: &'a Map<V>,
    pub model: Option<&'a Model>,
    pub freq: &'a Map<u16>,
    pub jumping: bool,
    pub width: usize,
    pub mask: V,
    pub alpha: f64,
    pub scan: usize,
}
impl Ctx<'_> {
    #[inline(always)]
    pub fn available(&self, x: V) -> bool {
        self.full.get(&x).is_some_and(|m| m & self.mask == 0)
    }
    #[inline(always)]
    pub fn find(&self, x: V) -> Option<Atom> {
        if self.available(x) {
            return Some(lit(x));
        }
        if let Some(a) = self.d.wide_find(x, self.mask) {
            return Some(a);
        }
        self.d.two.find(x).filter(|a| self.d.valid(*a, self.mask))
    }
    #[inline]
    fn near_score(&self, x: V) -> f64 {
        let n = self
            .gravity
            .get(&x)
            .map_or(0, |m| (m & !self.mask).count_ones());
        let mut h = match self.model {
            Some(m) => m.dot(&self.cache.get(x, self.d, n)).clamp(2.05, 16.),
            None => self.alpha * log(x),
        };
        if self.lookahead {
            // Bound extrapolation with an analytic prior and a one-step Bellman probe.
            // The nonterminal states have already missed every stored <=2-op witness.
            h = (0.8 * self.alpha * log(x) + 0.2 * h).max(3.25);
            let d = self.d;
            let mut short = false;
            for (i, &a) in d.b.iter().enumerate() {
                if a < 2 || a >= x || d.blocked[i] & self.mask != 0 {
                    continue;
                }
                if x % a == 0 {
                    if self.find(x / a).is_some() {
                        short = true;
                        break;
                    }
                    h = h.min(1.0 + (self.alpha * log(x / a)).max(3.0));
                }
            }
            if !short && x < (1 << 32) {
                let i = d.two.lower(x);
                for a in &d.two.e[i.saturating_sub(3)..(i + 3).min(d.two.e.len())] {
                    if self.available(x.abs_diff(a.v)) && d.valid(*a, self.mask) {
                        short = true;
                        break;
                    }
                }
            }
            if short {
                h = 3.0
            }
        }
        h - 0.18 * (n.min(5).pow(2) as f64)
            + if self.jumping {
                0.25 * self.freq.get(&mix(x)).copied().unwrap_or(0).min(8) as f64
            } else {
                0.
            }
    }
}
struct Expand<'a, 'b> {
    c: &'a Ctx<'b>,
    fr: &'a [State],
    parent: usize,
    best: &'a mut Option<Vec<Step>>,
    bound: usize,
    next: &'a mut Vec<Choice>,
    g: usize,
}
impl Expand<'_, '_> {
    #[inline(always)]
    fn offer(&mut self, r: V, e: Edge) {
        let g = self.g + e.cost();
        if g >= self.bound || r == 0 || r > self.c.d.l || r == e.t {
            return;
        }
        if let Some(a) = self.c.find(r) {
            if g + a.cost() >= self.bound {
                return;
            }
            let mut path = Vec::with_capacity(g + a.cost());
            self.c.d.emit(a, &mut path);
            if !e.emit(self.c.d, &mut path) {
                return;
            }
            path.extend_from_slice(&self.fr[self.parent].path);
            self.bound = path.len();
            *self.best = Some(path);
            return;
        }
        if g + 3 >= self.bound || (r >= e.t && (self.g > 0 || g > 1)) {
            return;
        }
        let b = bits(r);
        let k = g as f64 + self.c.alpha * (b as f64 + (r >> b.saturating_sub(6)) as f64 / 64.);
        self.next.push(Choice {
            r,
            parent: self.parent,
            edge: e,
            g,
            key: k,
        });
    }
    #[inline]
    fn close_product(&mut self, t: V, m: Atom, q: Atom, d: Atom) {
        if q.v <= 1 || m.v < 2 {
            return;
        }
        let z = m.v.saturating_mul(q.v);
        if z > self.c.d.l {
            return;
        }
        let c = z.abs_diff(t * d.v.max(1));
        if c == 0 {
            self.offer(q.v, Edge::new(t, m, lit(q.v), lit(0), d))
        } else {
            self.offer(c, Edge::new(t, m, q, lit(c), d))
        }
    }
    #[inline]
    fn quotient(&mut self, t: V, m: Atom, d: Atom) {
        let b = t * d.v.max(1);
        let q = b / m.v;
        let r = b % m.v;
        if q == 0 {
            return;
        }
        for (u, v) in [(q, r), (q + 1, m.v - r)] {
            if u < 2 || u.saturating_mul(m.v) > self.c.d.l {
                continue;
            }
            if v == 0 {
                self.offer(u, Edge::new(t, m, lit(u), lit(0), d));
                continue;
            }
            if let Some(c) = self.c.find(v) {
                self.offer(u, Edge::new(t, m, lit(u), c, d));
            }
            if let Some(a) = self.c.find(u) {
                self.offer(v, Edge::new(t, m, a, lit(v), d));
            }
        }
    }
    fn near(&mut self, t: V, m: Atom, layer: &Layer, n: usize) {
        let y = t / m.v.max(1);
        if y <= 1 {
            return;
        }
        let pos = layer.lower(y);
        for ix in pos.saturating_sub(n)..(pos + n + 1).min(layer.e.len()) {
            let a = layer.e[ix];
            if a.v == t || !self.c.d.valid(a, self.c.mask) {
                continue;
            }
            if m.v == 0 {
                self.offer(
                    t.abs_diff(a.v),
                    Edge::new(t, m, a, lit(t.abs_diff(a.v)), lit(0)),
                );
            } else {
                self.close_product(t, m, a, lit(0))
            }
        }
    }
    // Two sorted F1 fronts meet near t, in linear time instead of a Cartesian product.
    // Recover exact products and near-products and leave only the signed discrepancy.
    fn join(&mut self, t: V) {
        let d = self.c.d;
        let m = self.c.mask;
        if d.halo.e.is_empty() {
            return;
        }
        let a = &d.halo.e;
        let end = d.halo.lower(t.min(d.l)).min(a.len());
        if end == 0 {
            return;
        }
        for op in [b'*', b'+', b'-'] {
            let mut u = 0usize;
            let mut v = if op == b'-' { end } else { end - 1 };
            let mut min = t;
            while u < end && v < a.len() && (op == b'-' || u <= v) {
                let x = a[u];
                let y = a[v];
                if !d.valid(x, m) {
                    u += 1;
                    continue;
                }
                if !d.valid(y, m) {
                    if op == b'-' {
                        v += 1
                    } else if v > 0 {
                        v -= 1
                    } else {
                        break;
                    }
                    continue;
                }
                let z = match op {
                    b'*' => x.v.saturating_mul(y.v),
                    b'+' => x.v + y.v,
                    _ => y.v - x.v,
                };
                let r = z.abs_diff(t);
                if z > 0 && z <= d.l && r <= min {
                    min = r;
                    let mut e = Edge::new(t, y, x, lit(r), lit(0));
                    e.join = op;
                    if r == 0 {
                        self.offer(x.v, Edge { q: lit(x.v), ..e });
                        break;
                    }
                    self.offer(r, e);
                }
                if op == b'-' {
                    if z > t { u += 1 } else { v += 1 }
                } else if z < t {
                    u += 1
                } else if v > 0 {
                    v -= 1
                } else {
                    break;
                }
            }
        }
    }
    fn residue_join(&mut self, t: V) {
        let d = self.c.d;
        for (i, &a) in d.b.iter().enumerate() {
            if a < 32 || a >= t || d.blocked[i] & self.c.mask != 0 {
                continue;
            }
            let need = t % a;
            for (j, &x) in d.raw.iter().enumerate() {
                if x <= a || d.unavailable[j] & self.c.mask != 0 {
                    continue;
                }
                let rem = x % a;
                if rem == need && x < t {
                    let q = (t - x) / a;
                    if q > 1 {
                        self.offer(q, Edge::new(t, lit(a), lit(q), lit(x), lit(0)));
                    }
                }
                if (rem + need == a || rem + need == 0) && x + t <= d.l {
                    self.offer(
                        (t + x) / a,
                        Edge::new(t, lit(a), lit((t + x) / a), lit(x), lit(0)),
                    );
                }
            }
        }
    }
    fn expand(&mut self, t: V) {
        let d = self.c.d;
        let z = lit(0);
        let first = self.g == 0;
        self.near(t, z, &d.one, if first { 8 } else { 2 });
        self.near(t, z, &d.two, if first { 6 } else { 1 });
        if !d.halo.e.is_empty() {
            self.near(t, z, &d.halo, if first { 6 } else { 2 })
        }
        let rt = t.isqrt();
        if rt > 1 && rt * rt == t {
            self.offer(rt, Edge::new(t, lit(rt), lit(rt), z, z));
        }
        for (i, &a) in d.b.iter().enumerate() {
            if d.blocked[i] & self.c.mask != 0 {
                continue;
            }
            let x = lit(a);
            let r = t.abs_diff(a);
            if r > 0 {
                self.offer(r, Edge::new(t, z, x, lit(r), z));
            }
            if first && t + a <= d.l {
                self.offer(t + a, Edge::new(t, z, lit(t + a), x, z))
            }
            if a <= 1 || a > t {
                continue;
            }
            self.quotient(t, x, z);
            if self.g + 3 < self.bound {
                self.near(t, x, &d.one, 1);
                if !d.halo.e.is_empty() {
                    self.near(t, x, &d.halo, 1)
                }
                if first && self.g + 4 < self.bound {
                    self.near(t, x, &d.two, 1)
                }
            }
            if first && a <= 12 && t <= d.l / a {
                self.offer(t * a, Edge::new(t, z, lit(t * a), z, x));
                // Exact division by a after a product with a known numerator residue.
                for (j, &y) in d.b.iter().enumerate() {
                    if y > 1 && y != a && d.blocked[j] & self.c.mask == 0 {
                        self.quotient(t, lit(y), x)
                    }
                }
            }
        }
        if !first || self.bound <= 3 {
            return;
        }
        if !d.raw.is_empty() {
            self.residue_join(t);
            if self.c.scan <= 2 && self.bound >= 5 {
                self.join(t)
            }
        }
        // Extended Euclidean reductions give d*t = a*q +/- c, with the original limit on both sides.
        for (&a, &mask) in self.c.full {
            if mask & self.c.mask != 0 {
                continue;
            }
            if !d.lookup.contains_key(&a) {
                let r = t.abs_diff(a);
                self.offer(r, Edge::new(t, z, lit(a), lit(r), z));
                if a > 1 && a <= t {
                    self.quotient(t, lit(a), z);
                    self.near(t, lit(a), &d.one, 1);
                    if self.bound > 4 {
                        self.near(t, lit(a), &d.two, 1)
                    }
                }
            }
            if a < 3 || t > d.l / 2 {
                continue;
            }
            let (mut u, mut v) = (a, t % a);
            let (mut h, mut k) = (0u64, 1u64);
            for _ in 0..6 {
                if v == 0 {
                    break;
                }
                let f = u / v;
                (u, v) = (v, u % v);
                (h, k) = (k, k.saturating_mul(f).saturating_add(h));
                if k > d.l / t {
                    break;
                }
                if k > 1
                    && let Some(div) = self.c.find(k)
                {
                    self.quotient(t, lit(a), div);
                }
            }
        }
        if self.bound <= 3 {
            return;
        }
        // Meet F1 against F2, including both exact products and signed differences.
        let stride = self.c.scan.max(1);
        for &a in d.one.e.iter().step_by(stride) {
            if a.key == 0 || a.v == t || !d.valid(a, self.c.mask) {
                continue;
            }
            let r = t.abs_diff(a.v);
            if let Some(b) = self.c.find(r)
                && b.cost() + 2 < self.bound
            {
                self.offer(r, Edge::new(t, z, a, lit(r), z))
            }
            if a.v + t <= d.l
                && let Some(b) = self.c.find(t + a.v)
                && b.cost() + 2 < self.bound
            {
                self.offer(b.v, Edge::new(t, z, lit(b.v), a, z))
            }
            if a.v <= 1 || a.v >= t {
                continue;
            }
            if self.bound > 4 || t % a.v == 0 {
                self.quotient(t, a, z)
            }
            if self.bound > 5 && self.c.scan == 1 && bits(a.v) > 8 {
                self.near(t, a, &d.one, 1);
            }
        }
    }
}
pub fn solve(c: &Ctx, t: V, cap: usize) -> Option<Vec<Step>> {
    if let Some(a) = c.find(t)
        && a.cost() <= cap
    {
        let mut path = vec![];
        c.d.emit(a, &mut path);
        return Some(path);
    }
    if cap < 3 {
        return None;
    }
    let mut best: Option<Vec<Step>> = None;
    let mut front = vec![State { r: t, path: vec![] }];
    let mut seen: Map<usize> = Map::default();
    seen.insert(t, 0);
    let mut choices = Vec::with_capacity(512);
    for _ in 0..8 {
        choices.clear();
        for (j, v) in front.iter().enumerate() {
            let limit = best.as_ref().map_or(cap + 1, Vec::len);
            if v.path.len() + 3 >= limit {
                continue;
            }
            let mut ex = Expand {
                c,
                fr: &front,
                parent: j,
                best: &mut best,
                bound: limit,
                next: &mut choices,
                g: v.path.len(),
            };
            ex.expand(v.r)
        }
        let end = best.as_ref().map_or(cap + 1, Vec::len);
        choices.retain(|v| v.g + 3 < end && seen.get(&v.r).is_none_or(|&b| v.g < b));
        if choices.is_empty() {
            break;
        }
        let keep = (c.width * 14).max(28);
        if choices.len() > keep {
            choices.select_nth_unstable_by(keep, cmp);
            choices.truncate(keep)
        }
        for a in &mut choices {
            a.key = a.g as f64 + c.near_score(a.r);
            if c.jumping {
                for e in [a.edge.m, a.edge.q, a.edge.c, a.edge.d] {
                    if e.v != 0 && e.v != a.r {
                        a.key += 0.12 * c.freq.get(&mix(e.v)).copied().unwrap_or(0).min(6) as f64
                    }
                }
            }
        }
        choices.sort_unstable_by(cmp);
        let mut next = Vec::with_capacity(c.width);
        for a in &choices {
            if seen.get(&a.r).is_some_and(|&g| g <= a.g) {
                continue;
            }
            let mut path = Vec::with_capacity(a.g);
            if !a.edge.emit(c.d, &mut path) {
                continue;
            }
            path.extend_from_slice(&front[a.parent].path);
            seen.insert(a.r, a.g);
            next.push(State { r: a.r, path });
            if next.len() >= c.width {
                break;
            }
        }
        if next.is_empty() {
            break;
        }
        front = next;
    }
    best
}
