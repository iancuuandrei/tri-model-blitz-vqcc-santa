use crate::machine::*;
const S: usize = 1 << 16;
const H: usize = 1 << 18;
pub const MISS: u8 = 90;
#[derive(Clone, Copy, Default, Debug)]
pub struct Link {
    key: V,
    left: u16,
    right: u16,
    op: u8,
    pub cost: u8,
    epoch: u16,
}
#[derive(Clone, Copy, Debug, Default)]
pub struct Term {
    pub v: V,
    pub cost: u8,
}
pub struct Bank {
    map: Vec<Link>,
    epoch: u16,
    pub ts: Vec<Term>,
    pub n: usize,
    pub sorted: Vec<Term>,
    pub limit: V,
    pub bases: Vec<V>,
}
impl Bank {
    pub fn new() -> Self {
        Self {
            map: vec![Link::default(); S + H + 12],
            epoch: 0,
            ts: Vec::new(),
            n: 0,
            sorted: vec![],
            limit: 0,
            bases: vec![],
        }
    }
    #[inline(always)]
    fn slot(x: V) -> usize {
        if x < S as V {
            x as usize
        } else {
            S + ((x.wrapping_mul(0x9e3779b97f4a7c15) >> (64 - 18)) as usize)
        }
    }
    #[inline(always)]
    fn link(&self, x: V) -> Link {
        let i = Self::slot(x);
        let e = self.map[i];
        if e.epoch == self.epoch {
            if e.key == x {
                return e;
            }
            if e.cost < 2 && i >= S {
                for j in i + 1..i + 10 {
                    let f = self.map[j];
                    if f.epoch != self.epoch {
                        break;
                    }
                    if f.key == x {
                        return f;
                    }
                    if f.cost == 2 {
                        break;
                    }
                }
            }
        }
        Link {
            cost: MISS,
            ..Link::default()
        }
    }
    #[inline(always)]
    pub fn cost(&self, x: V) -> u8 {
        self.link(x).cost
    }
    pub fn append(&self, x: V, dst: &mut Prog) {
        let l = self.link(x);
        if l.cost == 0 {
            return;
        }
        assert!(l.cost <= 2, "missing {x}");
        let a = self.ts[l.left as usize].v;
        let b = self.ts[l.right as usize].v;
        if l.cost == 2 {
            self.append(a, dst);
            self.append(b, dst)
        }
        dst.push(Step {
            z: x,
            a,
            b,
            op: l.op,
        });
    }
    #[inline(always)]
    fn store<const C: u8>(&mut self, z: V, a: usize, b: usize, op: u8) {
        let idx = Self::slot(z);
        let mut i = idx;
        loop {
            let old = self.map[i];
            if old.epoch != self.epoch {
                break;
            }
            if old.key == z || old.cost == 2 {
                return;
            }
            i += 1;
            if i >= idx + 10 {
                return;
            }
        }
        self.map[i] = Link {
            key: z,
            left: a as u16,
            right: b as u16,
            op,
            cost: if C == 3 { 1 } else { C },
            epoch: self.epoch,
        };
        if C < 2 {
            self.ts.push(Term { v: z, cost: C })
        }
    }
    #[inline(always)]
    fn pair<const C: u8>(&mut self, i: usize, j: usize, cap: V) {
        let x = self.ts[i].v;
        let y = self.ts[j].v;
        let (a, b, u, v) = if x >= y { (x, y, i, j) } else { (y, x, j, i) };
        if a + b <= cap {
            self.store::<C>(a + b, u, v, b'+')
        }
        if a > b && a - b <= cap {
            self.store::<C>(a - b, u, v, b'-')
        }
        if a <= cap / b && b > 1 {
            self.store::<C>(a * b, u, v, b'*')
        }
        if a % b == 0 && b > 1 && a / b <= cap {
            self.store::<C>(a / b, u, v, b'/')
        }
    }
    pub fn build(&mut self, values: &[V], limit: V, cap2: V) {
        self.build_context(values, &[], limit, cap2)
    }
    pub fn build_context(&mut self, values: &[V], extras: &[V], limit: V, cap2: V) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.map.fill(Link::default());
            self.epoch = 1;
        }
        self.limit = limit;
        self.ts.clear();
        self.sorted.clear();
        self.bases.clear();
        for &v in values {
            self.store::<0>(v, 0, 0, 0)
        }
        self.n = self.ts.len();
        self.bases.extend(self.ts.iter().map(|t| t.v));
        for &v in extras {
            self.store::<0>(v, 0, 0, 0)
        }
        let start = self.ts.len();
        for i in 0..self.n {
            for j in 0..=i {
                self.pair::<1>(i, j, limit)
            }
        }
        // Transient values can be referenced by a patch without occupying a
        // permanent basis slot. Materialize only direct hits for extra pairs.
        for i in self.n..start {
            for j in 0..=i {
                self.pair::<3>(i, j, limit)
            }
        }
        assert!(self.ts.len() < u16::MAX as usize);
        let cap = limit.min(cap2);
        for i in start..self.ts.len() {
            if self.ts[i].v > cap && limit > cap && self.ts[i].v / cap > 20000 {
                continue;
            }
            for j in 0..self.n {
                self.pair::<2>(i, j, cap)
            }
            let x = self.ts[i].v;
            if x > 1 && x <= cap / x {
                self.store::<2>(x * x, i, i, b'*')
            }
            if x + x <= cap {
                self.store::<2>(x + x, i, i, b'+')
            }
        }
        self.sorted.extend_from_slice(&self.ts);
        self.sorted.sort_unstable_by_key(|t| t.v);
    }
}
