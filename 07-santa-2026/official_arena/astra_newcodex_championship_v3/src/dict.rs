//! Enumerate B, B op B, then F1 op B and F1 op itself, with exact witnesses.
use crate::dag::*;
use crate::data::*;
#[derive(Clone, Copy, Debug, Default)]
pub struct Atom {
    pub v: V,
    pub key: u32,
}
pub const TWO: u32 = 1 << 31;
pub const WIDE: u32 = 1 << 30;
const EXTRA: u32 = 1 << 29;
impl Atom {
    #[inline]
    pub fn cost(self) -> usize {
        if self.key == 0 {
            0
        } else if self.key & (TWO | WIDE | EXTRA) == EXTRA {
            ((self.key >> 20) & 255) as usize
        } else if self.key < TWO {
            1
        } else {
            2
        }
    }
}
#[inline]
fn enc(i: usize, j: usize, op: u32) -> u32 {
    ((i as u32) << 12) | ((j as u32) << 4) | op
}
#[inline]
fn unpack(k: u32) -> (usize, usize, u32) {
    (
        ((k & !TWO) >> 12) as usize,
        ((k >> 4) & 255) as usize,
        k & 15,
    )
}
#[inline]
fn step(a: V, b: V, op: u32, z: V) -> Step {
    match op {
        1 => Step::new(a, b'+', b, z),
        2 => Step::new(a, b'-', b, z),
        3 => Step::new(b, b'-', a, z),
        4 => Step::new(a, b'*', b, z),
        5 => Step::new(a, b'/', b, z),
        6 => Step::new(b, b'/', a, z),
        _ => unreachable!(),
    }
}
#[inline(always)]
fn extend(out: &mut Vec<Atom>, a: V, b: V, l: V, k: u32) {
    let mut add = |op, v| out.push(Atom { v, key: k | op });
    if a + b <= l {
        add(1, a + b)
    }
    if a > b {
        add(2, a - b);
        if b > 1 && a % b == 0 {
            add(5, a / b)
        }
    } else if a < b {
        add(3, b - a);
        if a > 1 && b % a == 0 {
            add(6, b / a)
        }
    } else {
        add(5, 1)
    }
    if let Some(v) = a.checked_mul(b).filter(|&v| v <= l) {
        add(4, v)
    }
}
#[inline(always)]
fn bin(v: V, precision: u32) -> usize {
    let b = bits(v);
    let hi = v >> b.saturating_sub(precision);
    ((b as usize) << precision) + hi as usize
}
#[derive(Default)]
pub struct Layer {
    pub e: Vec<Atom>,
    ix: Vec<u32>,
    precision: u32,
}
impl Layer {
    pub fn from(mut e: Vec<Atom>, precision: u32) -> Self {
        e.sort_unstable_by_key(|x| (x.v, x.key));
        e.dedup_by_key(|x| x.v);
        let mut ix = vec![0; (65 << precision) + 1];
        let mut j = 0;
        for (i, x) in e.iter().enumerate() {
            let b = bin(x.v, precision);
            while j <= b {
                ix[j] = i as u32;
                j += 1
            }
        }
        ix[j..].fill(e.len() as u32);
        Self { e, ix, precision }
    }
    #[inline(always)]
    pub fn lower(&self, v: V) -> usize {
        let k = bin(v, self.precision);
        let i = self.ix[k] as usize;
        let j = self.ix[k + 1] as usize;
        i + self.e[i..j].partition_point(|x| x.v < v)
    }
    #[inline(always)]
    pub fn find(&self, v: V) -> Option<Atom> {
        let i = self.lower(v);
        self.e.get(i).copied().filter(|x| x.v == v)
    }
    #[inline(always)]
    pub fn dist(&self, v: V) -> V {
        let i = self.lower(v);
        let mut d = V::MAX;
        if i < self.e.len() {
            d = self.e[i].v - v
        }
        if i > 0 {
            d = d.min(v - self.e[i - 1].v)
        }
        d
    }
}
pub struct Dict {
    pub b: Vec<V>,
    pub one: Layer,
    pub two: Layer,
    pub powers: Vec<V>,
    pub recip: Vec<(V, V)>,
    pub l: V,
    pub blocked: Vec<u64>,
    pub lookup: Map<usize>,
    pub halo: Layer,
    pub raw: Vec<V>,
    pub unavailable: Vec<V>,
    ht: Vec<u32>,
    pub anchors: Map<Atom>,
    pub cheap: Vec<Atom>,
    proofs: Vec<(V, Vec<Step>)>,
}
impl Dict {
    pub fn build(mut base: Vec<V>, l: V, blocks: &Map<V>) -> Self {
        base.sort_unstable();
        base.dedup();
        let n = base.len();
        assert!(n < 255 && n > 0);
        let blocked = base
            .iter()
            .map(|x| blocks.get(x).copied().unwrap_or(0))
            .collect();
        let lookup = base.iter().enumerate().map(|(i, &x)| (x, i)).collect();
        let mut a = Vec::with_capacity(n * n * 2);
        for (i, &x) in base.iter().enumerate() {
            a.push(Atom { v: x, key: 0 });
            for j in 0..=i {
                extend(&mut a, x, base[j], l, enc(i, j, 0))
            }
        }
        let one = Layer::from(a, 5);
        let mut b = Vec::with_capacity(one.e.len() * (n * 3 + 5));
        b.extend_from_slice(&one.e);
        for (i, &x) in one.e.iter().enumerate() {
            if x.key == 0 {
                continue;
            }
            for (j, &y) in base.iter().enumerate() {
                extend(&mut b, x.v, y, l, TWO | enc(i, j, 0))
            }
            extend(&mut b, x.v, x.v, l, TWO | enc(i, 255, 0));
        }
        let two = Layer::from(b, 9);
        let mut powers = vec![1];
        for &v in base.iter().chain(&[2, 3, 5, 10]) {
            if v < 2 {
                continue;
            }
            let mut k = v;
            while k <= l {
                powers.push(k);
                k = k.saturating_mul(v);
            }
        }
        powers.sort_unstable();
        powers.dedup();
        let recip = base
            .iter()
            .filter(|&&a| a > 1)
            .map(|&a| (a, (V::MAX / a) + u64::from(a.is_power_of_two())))
            .collect();
        Self {
            b: base,
            one,
            two,
            powers,
            l,
            blocked,
            lookup,
            recip,
            halo: Layer::default(),
            raw: vec![],
            unavailable: vec![],
            ht: vec![],
            anchors: Map::default(),
            cheap: Vec::new(),
            proofs: vec![],
        }
    }
    // Keep an explicit witness for each donor-only value. Its cost includes
    // every distinct non-bank instruction in that donor cone. A masked proof
    // can never turn its own output or descendants into free operands.
    pub fn inject(&mut self, donors: &[Vec<Step>], full: &Map<V>) {
        for donor in donors {
            let mut proof: Map<(V, Vec<Step>)> = Map::default();
            for &s in donor {
                if full.contains_key(&s.z) || proof.contains_key(&s.z) {
                    continue;
                }
                let mut mask = 0;
                let mut seq = Vec::new();
                for x in [s.a, s.b] {
                    if let Some(&m) = full.get(&x) {
                        mask |= m
                    } else if let Some((m, a)) = proof.get(&x) {
                        mask |= *m;
                        for &e in a {
                            if !seq.iter().any(|v: &Step| v.z == e.z) {
                                seq.push(e)
                            }
                        }
                    } else {
                        unreachable!("non-topological donor")
                    }
                }
                seq.push(s);
                if seq.len() <= 255 {
                    let old = self.anchors.get(&s.z);
                    if old.is_none_or(|a| {
                        (a.cost(), self.mask(*a).count_ones()) > (seq.len(), mask.count_ones())
                    }) {
                        assert!(self.proofs.len() < 1 << 20);
                        let k = EXTRA | ((seq.len() as u32) << 20) | self.proofs.len() as u32;
                        self.anchors.insert(s.z, Atom { v: s.z, key: k });
                        self.proofs.push((mask, seq.clone()));
                    }
                }
                proof.insert(s.z, (mask, seq));
            }
        }
        self.cheap = self
            .anchors
            .values()
            .copied()
            .filter(|a| a.cost() <= 3)
            .collect();
        self.cheap.sort_unstable_by_key(|a| (a.cost(), a.v));
    }
    // The full SSA bank is too large to square twice. Materialize its one-operation
    // witnesses as a second level of context that is cheap to scan for dense joins.
    pub fn widen(&mut self, g: &Graph, blocks: &Map<V>) {
        let n = g.s.len();
        assert!(n < 4096);
        let mut v = Vec::with_capacity(n * n * 2);
        self.raw = g.s.iter().map(|s| s.z).collect();
        self.unavailable = self.raw.iter().map(|x| blocks[x]).collect();
        for i in 0..n {
            for j in 0..=i {
                extend(
                    &mut v,
                    self.raw[i],
                    self.raw[j],
                    self.l,
                    WIDE | ((i as u32) << 16) | ((j as u32) << 4),
                );
            }
        }
        self.halo = Layer::from(v, 7);
        self.ht = vec![0; (self.halo.e.len() * 2 + 1).next_power_of_two()];
        let mask = self.ht.len() - 1;
        for (i, &e) in self.halo.e.iter().enumerate() {
            let mut j = mix(e.v) as usize & mask;
            while self.ht[j] != 0 {
                j = (j + 1) & mask
            }
            self.ht[j] = i as u32 + 1;
        }
    }
    #[inline]
    pub fn wide_find(&self, v: V, mask: V) -> Option<Atom> {
        if self.ht.is_empty() {
            return None;
        }
        let h = self.ht.len() - 1;
        let mut j = mix(v) as usize & h;
        loop {
            let i = self.ht[j];
            if i == 0 {
                return None;
            }
            let x = self.halo.e[(i - 1) as usize];
            if x.v == v {
                return self.valid(x, mask).then_some(x);
            }
            j = (j + 1) & h;
        }
    }
    #[inline]
    pub fn mask(&self, a: Atom) -> V {
        if a.key & (TWO | WIDE | EXTRA) == EXTRA {
            return self.proofs[(a.key & 0xfffff) as usize].0;
        }
        if a.key == 0 {
            return self.blocked[self.lookup[&a.v]];
        }
        if a.key & WIDE != 0 {
            return self.unavailable[(a.key as usize >> 16) & 4095]
                | self.unavailable[(a.key as usize >> 4) & 4095];
        }
        let (i, j, _) = unpack(a.key);
        if a.key < TWO {
            return self.blocked[i] | self.blocked[j];
        }
        let (x, y, _) = unpack(self.one.e[i].key);
        let mut r = self.blocked[x] | self.blocked[y];
        if j != 255 {
            r |= self.blocked[j]
        }
        r
    }
    #[inline]
    pub fn valid(&self, a: Atom, mask: V) -> bool {
        mask == 0 || self.mask(a) & mask == 0
    }
    pub fn emit(&self, a: Atom, out: &mut Vec<Step>) {
        if a.key & (TWO | WIDE | EXTRA) == EXTRA {
            out.extend_from_slice(&self.proofs[(a.key & 0xfffff) as usize].1);
            return;
        }
        if a.key == 0 {
            return;
        }
        if a.key & WIDE != 0 {
            let i = (a.key as usize >> 16) & 4095;
            let j = (a.key as usize >> 4) & 4095;
            out.push(step(self.raw[i], self.raw[j], a.key & 15, a.v));
            return;
        }
        let (i, j, op) = unpack(a.key);
        if a.key < TWO {
            out.push(step(self.b[i], self.b[j], op, a.v));
        } else {
            let f = self.one.e[i];
            self.emit(f, out);
            out.push(step(f.v, if j == 255 { f.v } else { self.b[j] }, op, a.v));
        }
    }
    // Smallest positive distance to a bank multiple. A divisor of 1 would erase this signal.
    #[inline]
    pub fn modular(&self, v: V) -> V {
        let mut m = v;
        for &(d, inv) in &self.recip {
            let q = (v as u128 * inv as u128 >> 64) as V;
            let r = v - q * d;
            let r = if r >= d { r - d } else { r };
            m = m.min(r.min(d - r));
            if m == 0 {
                break;
            }
        }
        m
    }
}
// Include starts, reusable helpers, multiple bit scales, and already available targets.
// 'blocked' masks prevent any dependency on the very output being repaired.
pub fn select(g: &Graph, blocks: &Map<V>, max: usize, seed: V) -> Vec<V> {
    let mut order = vec![];
    let mut count = [0usize; 65];
    for i in 0..g.s.len() {
        let x = g.s[i].z;
        let b = bits(x) as usize;
        let dup = count[b];
        count[b] += 1;
        let score = if i < g.n {
            100000
        } else {
            g.uses[i].min(6) as i32 * 40 - blocks.get(&x).map_or(0, |m| m.count_ones() as i32) * 18
                + if x < 16 {
                    64
                } else if x <= 65536 {
                    30
                } else {
                    0
                }
                + if g.goal[i] { 15 } else { 0 }
                + if dup < 2 { 18 } else { 0 }
                + (mix(x ^ seed) % 49) as i32
        };
        order.push((std::cmp::Reverse(score), x));
    }
    order.sort_unstable();
    order.truncate(max);
    order.into_iter().map(|p| p.1).collect()
}
