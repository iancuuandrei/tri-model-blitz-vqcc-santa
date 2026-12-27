//! Small exact repairs against a changing set of values in the incumbent DAG.
use crate::dag::*;
use referee::{Op, Op::*, Puzzle};

#[derive(Clone, Copy)]
struct Pair {
    v: u64,
    next: u32,
    i: u16,
    j: u16,
    op: Op,
}
impl Pair {
    #[inline]
    fn valid(self, blocked: &[bool]) -> bool {
        !blocked[self.i as usize] && !blocked[self.j as usize]
    }
    fn expr(self, v: &[u64]) -> E {
        E {
            v: self.v,
            a: v[self.i as usize],
            b: v[self.j as usize],
            op: self.op,
        }
    }
}
pub struct Atlas {
    slots: Vec<u32>,
    // Short fingerprint bitmap improves unsuccessful probes on sparse values.
    filter: Vec<u64>,
    records: Vec<Pair>,
    shift: u32,
}
impl Atlas {
    pub fn new(v: &[u64], limit: u64) -> Self {
        let n = v.len();
        assert!(n < 65535);
        let len = (n * n * 4).max(64).next_power_of_two();
        let mut a = Self {
            slots: vec![0; len],
            filter: vec![0; len / 8],
            records: Vec::with_capacity(n * n * 2),
            shift: 64 - len.trailing_zeros(),
        };
        for (i, &x) in v.iter().enumerate() {
            for (j, &y) in v[..=i].iter().enumerate() {
                if x + y <= limit {
                    a.add(x + y, i, j, Add);
                }
                let (u, w, h, k) = if x > y { (x, y, i, j) } else { (y, x, j, i) };
                if u > w {
                    a.add(u - w, h, k, Sub);
                }
                if (u as u128) * (w as u128) <= limit as u128 && w != 1 {
                    a.add(u * w, h, k, Mul);
                }
                if w > 1 && u % w == 0 {
                    a.add(u / w, h, k, Div);
                }
            }
        }
        a
    }
    #[inline]
    fn add(&mut self, v: u64, i: usize, j: usize, op: Op) {
        let h = hash(v);
        let k = (h >> self.shift) as usize;
        self.filter[k >> 3] |= 1 << (h & 63);
        self.records.push(Pair {
            v,
            i: i as u16,
            j: j as u16,
            op,
            next: self.slots[k],
        });
        self.slots[k] = self.records.len() as u32;
    }
    #[inline(always)]
    fn find(&self, v: u64, ban: &[bool]) -> Option<Pair> {
        let h = hash(v);
        let k = (h >> self.shift) as usize;
        if self.filter[k >> 3] >> (h & 63) & 1 == 0 {
            return None;
        }
        let mut i = self.slots[k];
        while i > 0 {
            let p = self.records[i as usize - 1];
            if p.v == v && p.valid(ban) {
                return Some(p);
            }
            i = p.next;
        }
        None
    }
    pub fn one(&self, v: u64, values: &[u64], ban: &[bool]) -> Option<E> {
        Some(self.find(v, ban)?.expr(values))
    }
    pub fn two(&self, v: u64, values: &[u64], ban: &[bool], lim: u64) -> Option<Plan> {
        for (i, &x) in values.iter().enumerate() {
            if ban[i] {
                continue;
            }
            macro_rules! test {
                ($u:expr,$e:expr) => {{
                    let u = $u;
                    if u > 0 && u != v && self.find(u, ban).is_some() {
                        return Some(vec![self.one(u, values, ban).unwrap(), $e]);
                    }
                }};
            }
            if v > x {
                test!(v - x, E::new(v - x, Add, x));
            } else if x > v {
                test!(x - v, E::new(x, Sub, x - v));
            }
            test!(v + x, E::new(v + x, Sub, x));
            if x > 1 && v % x == 0 {
                test!(v / x, E::new(v / x, Mul, x));
            }
            if x > v && x % v == 0 {
                test!(x / v, E::new(x, Div, x / v));
            }
            if x > 1 && (x as u128 * v as u128) <= lim as u128 {
                test!(v * x, E::new(v * x, Div, x));
            }
        }
        None
    }
    pub fn cheap(&self, v: u64, values: &[u64], ban: &[bool], limit: u64) -> Option<Plan> {
        if v == 0 || v > limit {
            return None;
        }
        if let Some(i) = values.iter().position(|&x| x == v) {
            if !ban[i] {
                return Some(vec![]);
            }
        }
        if let Some(e) = self.one(v, values, ban) {
            return Some(vec![e]);
        }
        self.two(v, values, ban, limit)
    }
    // Search both 3-op expression trees: one-op subtrees on each side,
    // or an affine prefix followed by an exact multiply/divide or shift.
    pub fn three(
        &self,
        v: u64,
        values: &[u64],
        ban: &[bool],
        lim: u64,
        deep: bool,
    ) -> Option<Plan> {
        for (i, &x) in values.iter().enumerate() {
            if ban[i] || x == 1 {
                continue;
            }
            for (w, op) in [
                (if v % x == 0 { v / x } else { 0 }, Mul),
                (
                    if v as u128 * x as u128 <= lim as u128 {
                        v * x
                    } else {
                        0
                    },
                    Div,
                ),
            ] {
                if w == 0 || w == v {
                    continue;
                }
                if let Some(mut q) = self.two(w, values, ban, lim) {
                    q.push(E::new(w, op, x));
                    return Some(q);
                }
            }
        }
        for &p in &self.records {
            if !deep && p.op != Mul {
                continue;
            }
            let x = p.v;
            if x == v || !p.valid(ban) {
                continue;
            }
            let hit = |u, op, rev| -> Option<Plan> {
                if u == v {
                    return None;
                }
                let q = self.find(u, ban)?;
                Some(vec![
                    p.expr(values),
                    q.expr(values),
                    if rev {
                        E::new(u, op, x)
                    } else {
                        E::new(x, op, u)
                    },
                ])
            };
            if x < v {
                if let Some(q) = hit(v - x, Add, false) {
                    return Some(q);
                }
                if x > 1 && v % x == 0 {
                    if let Some(q) = hit(v / x, Mul, false) {
                        return Some(q);
                    }
                }
            } else if let Some(q) = hit(x - v, Sub, false) {
                return Some(q);
            }
            if p.op == Mul
                && let Some(q) = hit(x + v, Sub, true)
            {
                return Some(q);
            }
        }
        if deep {
            // Handle products with a free factor and a one-op offset on either side.
            for (i, &x) in values.iter().enumerate() {
                if ban[i] || x == 1 {
                    continue;
                }
                for (j, &y) in values.iter().enumerate() {
                    if ban[j] {
                        continue;
                    }
                    for u in [v.abs_diff(y), v + y] {
                        if u == 0 || u > lim || u % x != 0 {
                            continue;
                        }
                        let k = u / x;
                        if k == v {
                            continue;
                        }
                        if let Some(q) = self.one(k, values, ban) {
                            return Some(vec![
                                q,
                                E::new(x, Mul, k),
                                if v < y && u == y - v {
                                    E::new(y, Sub, u)
                                } else {
                                    E::adjust(u, v)
                                },
                            ]);
                        }
                    }
                }
            }
        }
        None
    }
}

pub fn greedy(p: &Puzzle, d: &mut Plan, rounds: usize, deep: bool) {
    if d.is_empty() {
        return;
    }
    for round in 0..rounds {
        let g = Graph::new(p, d);
        let atlas = Atlas::new(&g.val, p.value_limit);

        let mut changes = Vec::new();
        for i in (g.base..g.val.len()).rev() {
            let (n, ban) = g.cut(i);
            if n < 2 {
                continue;
            }
            let v = g.val[i];
            let fix = atlas
                .one(v, &g.val, &ban)
                .map(|e| vec![e])
                .or_else(|| {
                    if n > 2 {
                        atlas.two(v, &g.val, &ban, p.value_limit)
                    } else {
                        None
                    }
                })
                .or_else(|| {
                    if n > 3 && round + 1 == rounds {
                        atlas.three(v, &g.val, &ban, p.value_limit, deep)
                    } else {
                        None
                    }
                });
            if let Some(q) = fix {
                changes.push((n - q.len(), q));
            }
        }
        changes.sort_by_key(|(gain, _)| std::cmp::Reverse(*gain));
        for (_, q) in changes {
            if let Some(t) = patch(p, d, &q)
                && t.len() < d.len()
            {
                *d = t;
            }
        }
    }
}

// Destroy all uses of a small fanout helper at once. The replacement recipes
// must be expressible without this helper or any of its descendants.
pub fn destroy(p: &Puzzle, d: &mut Plan, seed: u64) {
    if d.len() < 3 {
        return;
    }
    let g = Graph::new(p, d);
    let a = Atlas::new(&g.val, p.value_limit);
    let mut order: Vec<_> = (g.base..g.val.len())
        .filter(|&i| !g.target[i] && g.uses[i] <= 8)
        .collect();
    order.sort_by_key(|&i| hash(g.val[i] ^ seed));
    for i in order {
        let (cost, blocked) = g.cut(i);
        let mut repair = Vec::new();
        let mut ok = true;
        let mut extra = 0;
        for j in i + 1..g.val.len() {
            if !g.inputs[j].contains(&i) {
                continue;
            }
            let x = g.val[j];
            if let Some(e) = a.one(x, &g.val, &blocked) {
                repair.push(e);
            } else if extra + 1 < cost
                && let Some(mut q) = a.two(x, &g.val, &blocked, p.value_limit)
            {
                extra += 1;
                repair.append(&mut q);
            } else {
                ok = false;
                break;
            }
        }
        if ok
            && let Some(q) = patch(p, d, &repair)
            && q.len() < d.len()
        {
            *d = q;
        }
    }
}

// Plateau traversal: rewrite equivalent one-operation helper nodes, then cut
// a multi-use region. Published length is still strictly monotone.
pub fn lns(p: &Puzzle, d: &mut Plan, rounds: usize) {
    greedy(p, d, 2, true);
    let mut seed = p.value_limit;
    for _ in 0..rounds {
        seed = hash(seed + 1);
        let mut q = d.clone();
        let g = Graph::new(p, d);
        let mut order: Vec<usize> = (0..g.val.len()).collect();
        order.sort_by_key(|&i| hash(g.val[i] ^ seed));
        let v: Vec<_> = order.iter().map(|&i| g.val[i]).collect();
        let a = Atlas::new(&v, p.value_limit);
        for i in g.base..g.val.len() {
            if hash(seed ^ g.val[i]) % 4 != 0 {
                continue;
            }
            let (_, ban) = g.cut(i);
            let blocked: Vec<_> = order.iter().map(|&j| ban[j]).collect();
            if let Some(e) = a.one(g.val[i], &v, &blocked)
                && e != d[i - g.base]
            {
                if let Some(new) = patch(p, &q, &[e])
                    && new.len() <= q.len()
                {
                    q = new;
                }
            }
        }
        destroy(p, &mut q, seed);
        if q.len() < d.len() {
            *d = q;
        }
    }
}
