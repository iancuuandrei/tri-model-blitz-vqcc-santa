use super::*;
use std::cmp::Reverse;
const INF: usize = 64;
#[derive(Clone, Copy, Debug)]
pub struct Rule(pub Op, pub u64, pub u64);
#[derive(Clone, Copy)]
struct Atom {
    v: u64,
    rule: Rule,
    price: usize,
}
#[derive(Clone, Copy)]
struct Path {
    q: u64,
    prev: usize,
    d: u64,
    r: u64,
    op: Op,
}

pub struct Table {
    keys: Vec<u64>,
    ids: Vec<u32>,
    shift: u32,
    pub s: Vec<u64>,
    atoms: Vec<Atom>,
    rad: Vec<u64>,
    limit: u64,
}
impl Table {
    #[inline(always)]
    fn slot(&self, v: u64) -> usize {
        (v.wrapping_mul(0x9E3779B97F4A7C15) >> self.shift) as usize
    }
    #[inline(always)]
    fn get(&self, v: u64) -> usize {
        let mut i = self.slot(v);
        loop {
            let k = self.keys[i];
            if k == v {
                return self.ids[i] as usize;
            }
            if k == 0 {
                return 0;
            }
            i = (i + 1) & (self.keys.len() - 1);
        }
    }
    fn put(&mut self, v: u64, rule: Rule, price: usize) {
        if v == 0 || v > self.limit {
            return;
        }
        let mut i = self.slot(v);
        while self.keys[i] != 0 {
            if self.keys[i] == v {
                return;
            }
            i = (i + 1) & (self.keys.len() - 1);
        }
        self.keys[i] = v;
        self.ids[i] = self.atoms.len() as u32;
        self.atoms.push(Atom { v, rule, price });
        if price == 1 && v > 48 && v <= 50_000_000_000 {
            self.rad.push(v)
        }
    }
    pub fn new(s: Vec<u64>, limit: u64) -> Self {
        let cap = (s.len() * s.len() * 6 + 16).next_power_of_two();
        let mut tab = Self {
            keys: vec![0; cap],
            ids: vec![0; cap],
            shift: 64 - cap.trailing_zeros(),
            s: vec![],
            atoms: vec![Atom {
                v: 0,
                rule: Rule(Add, 0, 0),
                price: INF,
            }],
            rad: vec![],
            limit,
        };
        for &a in &s {
            tab.put(a, Rule(Add, 0, 0), 0);
        }
        for (i, &x) in s.iter().enumerate() {
            for &y in &s[..=i] {
                let (a, b) = (x.max(y), x.min(y));
                tab.put(a + b, Rule(Add, a, b), 1);
                tab.put(a - b, Rule(Sub, a, b), 1);
                if let Some(v) = a.checked_mul(b) {
                    tab.put(v, Rule(Mul, a, b), 1);
                }
                if a % b == 0 {
                    tab.put(a / b, Rule(Div, a, b), 1);
                }
            }
        }
        tab.s = s;
        tab
    }
    fn add_atom(&self, v: u64, out: &mut Vec<Rule>) {
        let e = self.atoms[self.get(v)];
        debug_assert!(e.price <= 1);
        if e.price == 1 {
            out.push(e.rule);
        }
    }
    #[inline]
    fn pair(&self, x: u64, a: u64) -> Option<Rule> {
        if self.get(x + a) != 0 {
            return Some(Rule(Sub, x + a, a));
        }
        if x > a && self.get(x - a) != 0 {
            return Some(Rule(Add, x - a, a));
        }
        if x < a && self.get(a - x) != 0 {
            return Some(Rule(Sub, a, a - x));
        }
        if x % a == 0 && self.get(x / a) != 0 {
            return Some(Rule(Mul, x / a, a));
        }
        if a % x == 0 && self.get(a / x) != 0 {
            return Some(Rule(Div, a, a / x));
        }
        if let Some(y) = x.checked_mul(a) {
            if self.get(y) != 0 {
                return Some(Rule(Div, y, a));
            }
        }
        None
    }
    pub fn finish(&self, x: u64, max: usize, deep: bool) -> Option<Vec<Rule>> {
        let hit = self.get(x);
        if hit != 0 && self.atoms[hit].price <= max {
            let mut out = vec![];
            self.add_atom(x, &mut out);
            return Some(out);
        }
        if max < 2 {
            return None;
        }
        let sq = x.isqrt();
        if sq * sq == x && self.get(sq) != 0 {
            let mut out = vec![];
            self.add_atom(sq, &mut out);
            out.push(Rule(Mul, sq, sq));
            return Some(out);
        }
        if x % 2 == 0 && self.get(x / 2) != 0 {
            let mut out = vec![];
            self.add_atom(x / 2, &mut out);
            out.push(Rule(Add, x / 2, x / 2));
            return Some(out);
        }
        for &a in &self.s {
            if let Some(r) = self.pair(x, a) {
                let mut out = vec![];
                self.add_atom(r.1, &mut out);
                self.add_atom(r.2, &mut out);
                out.push(r);
                return Some(out);
            }
        }
        if max < 3 || !deep {
            return None;
        }
        for e in self.atoms.iter().skip(1 + self.s.len()) {
            if let Some(r) = self.pair(x, e.v) {
                let mut out = vec![];
                self.add_atom(r.1, &mut out);
                self.add_atom(r.2, &mut out);
                out.push(r);
                return Some(out);
            }
        }
        None
    }

    // Enumerate all legal predecessors with one operand a. This also covers
    // non-commuting division and subtraction in both directions.
    fn inverse(
        &self,
        x: u64,
        a: u64,
        mut visit: impl FnMut(u64, Rule) -> Option<Vec<Rule>>,
    ) -> Option<Vec<Rule>> {
        if x > a
            && let Some(v) = visit(x - a, Rule(Add, x - a, a))
        {
            return Some(v);
        }
        if a > x
            && let Some(v) = visit(a - x, Rule(Sub, a, a - x))
        {
            return Some(v);
        }
        if x + a <= self.limit
            && let Some(v) = visit(x + a, Rule(Sub, x + a, a))
        {
            return Some(v);
        }
        if x % a == 0
            && let Some(v) = visit(x / a, Rule(Mul, x / a, a))
        {
            return Some(v);
        }
        if a % x == 0
            && let Some(v) = visit(a / x, Rule(Div, a, a / x))
        {
            return Some(v);
        }
        if let Some(y) = x.checked_mul(a)
            && y <= self.limit
            && let Some(v) = visit(y, Rule(Div, y, a))
        {
            return Some(v);
        }
        None
    }
    // Iterative deepening to three instructions over *this* fixed free pool.
    // finish covers the balanced join of two forward one-step frontiers.
    // Remaining shapes are a depth-two value followed by a free operand,
    // doubling/squaring, or a previous intermediate used again.
    pub fn mitm3(&self, x: u64) -> Option<Vec<Rule>> {
        if let Some(v) = self.finish(x, 3, true) {
            return Some(v);
        }
        let extend = |y: u64, r: Rule| {
            let mut v = self.finish(y, 2, false)?;
            v.push(r);
            Some(v)
        };
        let sq = x.isqrt();
        if sq * sq == x
            && let Some(v) = extend(sq, Rule(Mul, sq, sq))
        {
            return Some(v);
        }
        if x % 2 == 0
            && let Some(v) = extend(x / 2, Rule(Add, x / 2, x / 2))
        {
            return Some(v);
        }
        for &a in &self.s {
            if let Some(v) = self.inverse(x, a, extend) {
                return Some(v);
            }
        }
        for e in self.atoms.iter().skip(1 + self.s.len()) {
            let a = e.v;
            if let Some(v) = self.inverse(x, a, |b, last| {
                if b == a {
                    return None;
                }
                if b == a + a {
                    return Some(vec![e.rule, Rule(Add, a, a), last]);
                }
                if a.checked_mul(a) == Some(b) {
                    return Some(vec![e.rule, Rule(Mul, a, a), last]);
                }
                self.inverse(b, a, |s, mid| {
                    let id = self.get(s);
                    if id != 0 && self.atoms[id].price == 0 {
                        Some(vec![e.rule, mid, last])
                    } else {
                        None
                    }
                })
            }) {
                return Some(v);
            }
        }
        None
    }
    // Expanded joins whose signed offset can be much larger than the radix.
    // Test divisibility with a 64-bit reciprocal, then validate the exact
    // product. The reciprocal is rounded up, so exact quotients never miss.
    pub fn displaced(&self, x: u64, cap: usize) -> Option<Vec<Rule>> {
        if cap < 4 {
            return None;
        }
        let mut top: Vec<(u64, u64, u64, Op)> = vec![];
        let mut cutoff = u64::MAX;
        let mut collect = |q: u64, d: u64, r: u64, op: Op| {
            if q == 0 || q >= cutoff && self.get(q) == 0 {
                return;
            }
            top.push((q, d, r, op));
            if top.len() >= 64 {
                top.sort_unstable_by_key(|e| (self.get(e.0) == 0, e.0));
                top.dedup_by_key(|e| e.0);
                top.truncate(20);
                cutoff = top.last().map_or(u64::MAX, |e| e.0);
            }
        };
        let limit = self.limit;
        let test = |d: u64, r: u64, inv: u128, collect: &mut dyn FnMut(u64, u64, u64, Op)| {
            let y = x.abs_diff(r);
            let q = (y as u128 * inv >> 64) as u64;
            if q * d == y && q != 0 {
                collect(q, d, r, if x > r { Add } else { Sub })
            }
            if x + r <= limit {
                let q = ((x + r) as u128 * inv >> 64) as u64;
                if q * d == x + r {
                    collect(q, d, r, Sub)
                }
            }
        };
        for &d in &self.rad {
            if d < 4096 || d > limit / 2 {
                continue;
            }
            let inv = (1u128 << 64).div_ceil(d as u128);
            for &r in &self.s {
                if r >= d {
                    test(d, r, inv, &mut collect)
                }
            }
        }
        for &d in &self.s {
            if d < 1024 || d > limit / 2 {
                continue;
            }
            let inv = (1u128 << 64).div_ceil(d as u128);
            for atom in self.atoms.iter().skip(1 + self.s.len()) {
                let r = atom.v;
                if r >= d {
                    test(d, r, inv, &mut collect)
                }
            }
        }
        top.sort_unstable_by_key(|e| (self.get(e.0) == 0, e.0));
        top.dedup_by_key(|e| e.0);
        let mut best = cap + 1;
        let mut result = None;
        for &(q, d, r, op) in top.iter().take(12) {
            if best <= 3 {
                break;
            }
            let Some(mut out) = self.finish(q, best - 4, best > 6 && q < 1 << 29) else {
                continue;
            };
            self.add_atom(d, &mut out);
            self.add_atom(r, &mut out);
            out.push(Rule(Mul, q, d));
            out.push(if op == Sub && r > q * d {
                Rule(Sub, r, q * d)
            } else {
                Rule(op, q * d, r)
            });
            if out.len() < best {
                best = out.len();
                result = Some(out)
            }
        }
        result
    }
    fn trace(&self, mut e: Path, pool: &[Path], mut out: Vec<Rule>) -> Vec<Rule> {
        while e.prev != usize::MAX {
            if e.d != 0 {
                self.add_atom(e.d, &mut out);
                out.push(Rule(Mul, e.q, e.d));
            }
            if e.r != 0 {
                self.add_atom(e.r, &mut out);
                let v = e.q * e.d.max(1);
                if e.op == Sub && e.r > v {
                    out.push(Rule(Sub, e.r, v))
                } else {
                    out.push(Rule(e.op, v, e.r))
                }
            }
            e = pool[e.prev];
        }
        out
    }

    pub fn solve(&self, t: u64, width: usize, max: usize) -> Option<Vec<Rule>> {
        // States at total reverse cost c share a beam. The quotient is a lower
        // bound proxy for future effort, not an admissible optimality claim.
        if let Some(v) = self.finish(t, max, true) {
            return Some(v);
        }
        if max <= 2 {
            return None;
        }
        let mut best = max.min(23) + 1;
        let mut result = None;
        let mut pool = Vec::with_capacity(width * 16);
        let mut layers: Vec<Vec<Path>> = (0..28).map(|_| Vec::with_capacity(width * 3)).collect();
        let mut cut = [u64::MAX; 28];
        layers[0].push(Path {
            q: t,
            prev: usize::MAX,
            d: 0,
            r: 0,
            op: Add,
        });
        for cost in 0..24 {
            if cost + 1 >= best {
                break;
            }
            if layers[cost].is_empty() {
                continue;
            }
            let mut cur = std::mem::take(&mut layers[cost]);
            cur.sort_unstable_by_key(|e| e.q);
            cur.dedup_by_key(|e| e.q);
            cur.truncate(width);
            for st in cur {
                let x = st.q;
                if cost > 0 {
                    let deep =
                        x < (1u64 << 29) && cost + 3 < best && (width >= 12 || x < (1 << 25));
                    if let Some(out) = self.finish(x, best - cost - 1, deep) {
                        let out = self.trace(st, &pool, out);
                        if out.len() < best {
                            best = out.len();
                            result = Some(out)
                        }
                        continue;
                    }
                }
                if cost + 2 >= best {
                    continue;
                }
                let prev = pool.len();
                pool.push(st);
                let mut shortcut = None;
                let mut opt = best;
                let mut push = |q: u64, nc: usize, d: u64, r: u64, op: Op| {
                    if q == 0 || nc >= opt {
                        return;
                    }
                    let k = self.get(q);
                    if k > 0 {
                        let n = nc + self.atoms[k].price;
                        if n < opt {
                            opt = n;
                            shortcut = Some(Path { q, prev, d, r, op });
                        }
                        return;
                    }
                    if nc + 2 >= opt || q >= cut[nc] {
                        return;
                    }
                    let l = &mut layers[nc];
                    l.push(Path { q, prev, d, r, op });
                    if l.len() >= width * 3 + 4 {
                        l.sort_unstable_by_key(|e| e.q);
                        l.dedup_by_key(|e| e.q);
                        l.truncate(width);
                        if l.len() == width {
                            cut[nc] = l[width - 1].q;
                        }
                    }
                };
                if x > 1 {
                    for &a in &self.s {
                        if a != x && a.abs_diff(x) < x {
                            push(a.abs_diff(x), cost + 1, 0, a, if a > x { Sub } else { Add });
                        }
                        if width >= 6 && (cost == 0 || width >= 16 && cost < 3) && cost + 2 < best {
                            // Unlike ordinary radix digits, an offset may be any free
                            // value, including values larger than the multiplier.
                            for &b in &self.s {
                                if b < 24 || a < b {
                                    continue;
                                }
                                let y = x.abs_diff(a);
                                if y > 0 && y % b == 0 {
                                    push(y / b, cost + 2, b, a, if a > x { Sub } else { Add });
                                }
                                if x + a <= self.limit && (x + a) % b == 0 {
                                    push((x + a) / b, cost + 2, b, a, Sub);
                                }
                            }
                        }
                    }
                }
                for pass in 0..2 {
                    let base = cost + 1 + pass;
                    if base >= best {
                        continue;
                    }
                    let ds = if pass == 0 { &self.s } else { &self.rad };
                    for &b in ds {
                        if b <= 1 || b >= x {
                            continue;
                        }
                        let q = x / b;
                        let r = x - q * b;
                        if r == 0 {
                            push(q, base, b, 0, Add);
                            continue;
                        }
                        if base + 1 >= best {
                            continue;
                        }
                        let k = self.get(r);
                        if k > 0 {
                            push(q, base + 1 + self.atoms[k].price, b, r, Add);
                        }
                        let r2 = b - r;
                        let k = self.get(r2);
                        if k > 0 && x + r2 <= self.limit {
                            push(q + 1, base + 1 + self.atoms[k].price, b, r2, Sub);
                        }
                    }
                }
                if let Some(e) = shortcut {
                    let mut out = vec![];
                    self.add_atom(e.q, &mut out);
                    result = Some(self.trace(e, &pool, out));
                    best = opt;
                }
            }
        }
        result
    }
}

pub fn apply(g: &mut Dag, v: &[Rule]) -> Option<()> {
    for &Rule(op, a, b) in v {
        g.add_op_vals(op, a, b)?;
    }
    Some(())
}
pub fn basis(g: &Dag, t: u64, cap: usize) -> Vec<u64> {
    let mut s: Vec<u64> = g.nodes.iter().map(|n| n.val).collect();
    if s.len() > cap {
        s.sort_unstable();
        let tail = &s[cap - 6..];
        let mut extra = tail.to_vec();
        extra.sort_unstable_by_key(|v| t.abs_diff(*v));
        s.truncate(cap - 6);
        s.extend_from_slice(&extra[..6]);
    }
    s
}
pub fn seed(p: &Puzzle, round: usize, rng: &mut Rng) -> Dag {
    let mut g = Dag::new(&p.starting_values, p.value_limit);
    g.ensure_one();
    // Try complementary bases, including irregular dense mid-size digits.
    let seq: &[u64] = match round % 4 {
        0 => &[
            2, 3, 5, 7, 11, 13, 16, 19, 23, 29, 49, 121, 125, 256, 343, 529, 625, 729, 1331, 2401,
            4096, 15625, 65536,
        ],
        1 => &[
            2, 3, 5, 7, 8, 11, 13, 17, 19, 25, 32, 49, 64, 81, 125, 169, 243, 289, 361, 512, 1024,
            1331, 2197, 4913, 15625,
        ],
        2 => &[
            2, 3, 5, 7, 9, 13, 17, 29, 31, 37, 43, 47, 53, 61, 97, 181, 191, 337, 541, 971, 1879,
            4093,
        ],
        _ => &[
            2, 3, 4, 5, 7, 8, 9, 11, 16, 19, 25, 27, 32, 49, 64, 81, 121, 125, 256, 343, 625, 729,
            1024, 2401, 4096, 15625, 16384, 65536,
        ],
    };
    let n = if p.targets.len() < 20 {
        10 + round % 4
    } else if *p.targets.last().unwrap() < 1 << 38 {
        14 + round % 8
    } else {
        20 + round % 7
    };
    for &v in seq {
        if g.nodes.len() >= n {
            break;
        }
        if g.contains(v) {
            continue;
        }
        if let Some((op, a, b)) = neon_gen2_evolve::dag::find_one_op_in_dag(&g, v) {
            g.add_op(op, a, b);
        }
    }
    for _ in 0..128 {
        if g.nodes.len() >= n {
            break;
        }
        let a = rng.gen_range(g.nodes.len());
        let b = rng.gen_range(g.nodes.len());
        let op = if rng.gen_range(3) == 0 { Add } else { Mul };
        if op
            .eval(g.nodes[a].val, g.nodes[b].val, p.value_limit)
            .is_some_and(|x| x < 65536)
        {
            g.add_op(op, a, b);
        }
    }
    g
}
pub fn build(p: &Puzzle, round: usize, width: usize, rng: &mut Rng) -> Option<Program> {
    let mut g = seed(p, round, rng);
    let mut todo = p.uncovered_targets();
    if round % 4 == 1 {
        rng.shuffle(&mut todo)
    }
    if round % 4 == 2 {
        todo.sort_by_key(|&x| Reverse(x));
    }
    if round % 4 == 3 {
        for v in todo.chunks_mut(6) {
            rng.shuffle(v)
        }
    }
    for t in todo {
        if g.contains(t) {
            continue;
        }
        let tab = Table::new(
            basis(&g, t, if round % 2 == 0 { 54 } else { 46 }),
            g.value_limit,
        );
        if let Some(v) = tab.solve(t, width, 22) {
            apply(&mut g, &v)?;
            if !g.contains(t) {
                return None;
            }
        } else {
            binary(&mut g, t)?;
        }
    }
    g.compile(p)
}
pub fn binary(g: &mut Dag, t: u64) -> Option<usize> {
    if let Some(n) = g.get(t) {
        return Some(n);
    }
    let i = binary(g, t / 2)?;
    let v = g.add_op(Add, i, i)?;
    if t % 2 == 1 {
        g.add_op(Add, v, g.get(1)?)
    } else {
        Some(v)
    }
}
