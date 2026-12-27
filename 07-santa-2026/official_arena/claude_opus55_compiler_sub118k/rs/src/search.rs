//! Exact shortest-extension search from a live register pool.
//! F1 = one op over pool values, F2 = one op over (F1 value, pool value | itself).
//! Joins: backward pool-predecessor chains G_k, F1xF1, F2xF1, F2xF2.
use crate::table::Table;

pub const ADD: u8 = 0;
pub const SUB: u8 = 1;
pub const MUL: u8 = 2;
pub const DIV: u8 = 3;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ins {
    pub op: u8,
    pub a: u64,
    pub b: u64,
    pub r: u64,
}

#[inline(always)]
pub fn apply(op: u8, a: u64, b: u64, lim: u64) -> Option<u64> {
    match op {
        ADD => {
            let r = a.checked_add(b)?;
            if r <= lim { Some(r) } else { None }
        }
        SUB => {
            if a > b { Some(a - b) } else { None }
        }
        MUL => {
            let r = (a as u128) * (b as u128);
            if r <= lim as u128 { Some(r as u64) } else { None }
        }
        _ => {
            if b != 0 && a % b == 0 { Some(a / b) } else { None }
        }
    }
}

/// All (y, op, x_first) such that (x op y == g) when x_first, else (y op x == g).
#[inline(always)]
pub fn inverses(g: u64, x: u64, lim: u64, out: &mut [(u64, u8, bool); 6]) -> usize {
    let mut n = 0;
    if g > x {
        out[n] = (g - x, ADD, true);
        n += 1;
    }
    if x > g {
        out[n] = (x - g, SUB, true);
        n += 1;
    }
    if let Some(y) = g.checked_add(x) {
        if y <= lim {
            out[n] = (y, SUB, false);
            n += 1;
        }
    }
    if x > 1 && g % x == 0 {
        out[n] = (g / x, MUL, true);
        n += 1;
    }
    if g > 1 && x > g && x % g == 0 {
        out[n] = (x / g, DIV, true);
        n += 1;
    }
    if x > 1 {
        let y = (g as u128) * (x as u128);
        if y <= lim as u128 {
            out[n] = (y as u64, DIV, false);
            n += 1;
        }
    }
    n
}

#[inline(always)]
pub fn mk(op: u8, x: u64, y: u64, x_first: bool, r: u64) -> Ins {
    if x_first { Ins { op, a: x, b: y, r } } else { Ins { op, a: y, b: x, r } }
}

pub struct Fwd {
    pub lim: u64,
    pub pool: Vec<u64>,
    pub pool_tab: Table,
    pub f1v: Vec<u64>,
    pub f1r: Vec<(u8, u64, u64)>,
    pub f1_tab: Table,
    pub f2v: Vec<u64>,
    pub f2r: Vec<(u8, u64, u64)>,
    pub f2x: Vec<u64>,
    pub f2_tab: Table,
    pub has_f2: bool,
    pub sorted_all: Vec<(u64, u8)>, // (value, cost) sorted, lazily built
    pub want_lim: u64,
    pub work: u64,                   // rough count of lookups done (budget accounting)
}

impl Fwd {
    pub fn new() -> Self {
        Fwd {
            lim: 0,
            pool: vec![],
            pool_tab: Table::new(8),
            f1v: vec![],
            f1r: vec![],
            f1_tab: Table::new(12),
            f2v: vec![],
            f2r: vec![],
            f2x: vec![],
            f2_tab: Table::new(16),
            has_f2: false,
            sorted_all: vec![],
            want_lim: 0,
            work: 0,
        }
    }

    pub fn build(&mut self, pool: &[u64], lim: u64, with_f2: bool) {
        self.lim = lim;
        self.pool.clear();
        self.pool.extend_from_slice(pool);
        self.pool_tab.reset(pool.len());
        for (i, &v) in pool.iter().enumerate() {
            self.pool_tab.insert(v, i as u32);
        }
        self.sorted_all.clear();
        let p = pool.len();
        self.f1v.clear();
        self.f1r.clear();
        self.f1_tab.reset(2 * p * (p + 1) + 16);
        for i in 0..p {
            for j in i..p {
                let (a, b) = if pool[i] >= pool[j] { (pool[i], pool[j]) } else { (pool[j], pool[i]) };
                for op in [ADD, MUL, SUB, DIV] {
                    if let Some(r) = apply(op, a, b, lim) {
                        if !self.pool_tab.contains(r) && self.f1_tab.insert(r, self.f1v.len() as u32) {
                            self.f1v.push(r);
                            self.f1r.push((op, a, b));
                        }
                    }
                }
            }
        }
        self.has_f2 = false;
        self.want_lim = lim;
        {
            let mut idx: Vec<usize> = (0..self.f1v.len()).collect();
            idx.sort_unstable_by_key(|&i| self.f1v[i]);
            let v2: Vec<u64> = idx.iter().map(|&i| self.f1v[i]).collect();
            let r2: Vec<(u8, u64, u64)> = idx.iter().map(|&i| self.f1r[i]).collect();
            self.f1v = v2;
            self.f1r = r2;
            self.f1_tab.reset(self.f1v.len());
            for (i, &v) in self.f1v.iter().enumerate() {
                self.f1_tab.insert(v, i as u32);
            }
        }
        self.f2v.clear();
        self.f2r.clear();
        self.f2x.clear();
        if with_f2 {
            self.ensure_f2();
        }
    }

    /// Build the F2 table if not built yet (needed for levels >= 4).
    pub fn ensure_f2(&mut self) {
        if self.has_f2 {
            return;
        }
        self.has_f2 = true;
        let lim = self.lim;
        let p = self.pool.len();
        let pool = self.pool.clone();
        self.sorted_all.clear();
        {
            let n1 = self.f1v.len();
            self.f2_tab.reset(n1 * (p + 1) * 3 + 16);
            for k in 0..n1 {
                let x = self.f1v[k];
                for jj in 0..=p {
                    let c = if jj < p { pool[jj] } else { x };
                    let (a, b) = if x >= c { (x, c) } else { (c, x) };
                    for op in [ADD, MUL, SUB, DIV] {
                        if let Some(r) = apply(op, a, b, lim) {
                            if self.pool_tab.contains(r) || self.f1_tab.contains(r) {
                                continue;
                            }
                            if self.f2_tab.insert(r, self.f2v.len() as u32) {
                                self.f2v.push(r);
                                self.f2r.push((op, a, b));
                                self.f2x.push(x);
                            } else if let Some(ix) = self.f2_tab.get(r) {
                                let ix = ix as usize;
                                if x < self.f2x[ix] {
                                    self.f2r[ix] = (op, a, b);
                                    self.f2x[ix] = x;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    #[inline(always)]
    pub fn cost_le2(&self, v: u64) -> Option<u32> {
        if self.pool_tab.contains(v) {
            Some(0)
        } else if self.f1_tab.contains(v) {
            Some(1)
        } else if self.has_f2 && self.f2_tab.contains(v) {
            Some(2)
        } else {
            None
        }
    }

    /// Expand a value known to be in pool/F1/F2 (or already in `done`) into instructions.
    pub fn expand(&self, v: u64, out: &mut Vec<Ins>) {
        if self.pool_tab.contains(v) || out.iter().any(|i| i.r == v) {
            return;
        }
        if let Some(i) = self.f1_tab.get(v) {
            let (op, a, b) = self.f1r[i as usize];
            out.push(Ins { op, a, b, r: v });
            return;
        }
        if self.has_f2 {
            if let Some(i) = self.f2_tab.get(v) {
                let (op, a, b) = self.f2r[i as usize];
                self.expand(a, out);
                self.expand(b, out);
                out.push(Ins { op, a, b, r: v });
                return;
            }
        }
        panic!("expand: value {} not derivable", v);
    }

    /// Emit a final step whose operands are expandable (or earlier results in out).
    #[inline]
    pub fn emit_step(&self, ins: Ins, out: &mut Vec<Ins>) {
        self.expand(ins.a, out);
        self.expand(ins.b, out);
        if !self.pool_tab.contains(ins.r) && !out.iter().any(|i| i.r == ins.r) {
            out.push(ins);
        }
    }

    /// If v is reachable as (F1 value) op (pool value | itself), return that final step.
    pub fn in_f2(&mut self, v: u64) -> Option<Ins> {
        if self.has_f2 {
            if let Some(i) = self.f2_tab.get(v) {
                let (op, a, b) = self.f2r[i as usize];
                return Some(Ins { op, a, b, r: v });
            }
            return None;
        }
        let lim = self.lim;
        let mut inv = [(0u64, 0u8, false); 6];
        let mut best: Option<(u64, Ins)> = None;
        self.work += self.pool.len() as u64;
        for &c in self.pool.iter() {
            let n = inverses(v, c, lim, &mut inv);
            for &(y, op, cf) in &inv[..n] {
                if self.f1_tab.contains(y) && best.map_or(true, |b| y < b.0) {
                    best = Some((y, mk(op, c, y, cf, v)));
                }
            }
        }
        if v % 2 == 0 && self.f1_tab.contains(v / 2) {
            let h = v / 2;
            if best.map_or(true, |b| h < b.0) {
                best = Some((h, Ins { op: ADD, a: h, b: h, r: v }));
            }
        }
        let s = isqrt(v);
        if s > 1 && s * s == v && self.f1_tab.contains(s) && best.map_or(true, |b| s < b.0) {
            best = Some((s, Ins { op: MUL, a: s, b: s, r: v }));
        }
        best.map(|b| b.1)
    }

    /// g in F1 x F1 (two distinct-or-same F1 values combined). Returns step.
    fn join11(&mut self, g: u64) -> Option<Ins> {
        let lim = self.lim;
        let mut inv = [(0u64, 0u8, false); 6];
        self.work += self.f1v.len() as u64;
        for &x in self.f1v.iter() {
            let n = inverses(g, x, lim, &mut inv);
            for &(y, op, xf) in &inv[..n] {
                if self.f1_tab.contains(y) {
                    return Some(mk(op, x, y, xf, g));
                }
            }
        }
        None
    }

    /// g = x op y with x in F2, y in F1 (or pool, cheaper paths found earlier anyway).
    fn join21(&mut self, g: u64) -> Option<Ins> {
        let lim = self.lim;
        let mut inv = [(0u64, 0u8, false); 6];
        self.work += self.f1v.len() as u64;
        for &y in self.f1v.iter() {
            let n = inverses(g, y, lim, &mut inv);
            for &(x, op, yf) in &inv[..n] {
                if self.f2_tab.contains(x) {
                    return Some(mk(op, y, x, yf, g));
                }
            }
        }
        None
    }

    /// g = x op y with x, y in F2.
    fn join22(&mut self, g: u64) -> Option<Ins> {
        let lim = self.lim;
        let mut inv = [(0u64, 0u8, false); 6];
        self.work += self.f2v.len() as u64;
        for &x in self.f2v.iter() {
            let n = inverses(g, x, lim, &mut inv);
            for &(y, op, xf) in &inv[..n] {
                if self.f2_tab.contains(y) {
                    return Some(mk(op, x, y, xf, g));
                }
            }
        }
        None
    }

    /// Exact search of cost exactly-at-most `c` structure level. Returns expanded instructions.
    pub fn search_at(&mut self, t: u64, c: u32, deep: bool) -> Option<Vec<Ins>> {
        let lim = self.lim;
        let mut inv = [(0u64, 0u8, false); 6];
        let mut inv2 = [(0u64, 0u8, false); 6];
        let mut inv3 = [(0u64, 0u8, false); 6];
        match c {
            0 => {
                if self.pool_tab.contains(t) {
                    return Some(vec![]);
                }
            }
            1 => {
                if self.f1_tab.contains(t) {
                    let mut out = vec![];
                    self.expand(t, &mut out);
                    return Some(out);
                }
            }
            2 => {
                if self.pool_tab.contains(t) || self.f1_tab.contains(t) {
                    return None;
                }
                if let Some(st) = self.in_f2(t) {
                    let mut out = vec![];
                    self.emit_step(st, &mut out);
                    return Some(out);
                }
                // x op x with x in F1
                if t % 2 == 0 && self.f1_tab.contains(t / 2) {
                    let h = t / 2;
                    let mut out = vec![];
                    self.emit_step(Ins { op: ADD, a: h, b: h, r: t }, &mut out);
                    return Some(out);
                }
            }
            3 => {
                let mut best: Option<(usize, u64, Vec<Ins>)> = None;
                // G1 ∩ F2
                for pi in 0..self.pool.len() {
                    let cv = self.pool[pi];
                    let n = inverses(t, cv, lim, &mut inv);
                    for &(p1, op, cf) in &inv[..n] {
                        if self.pool_tab.contains(p1) || self.f1_tab.contains(p1) {
                            continue;
                        }
                        if let Some(st) = self.in_f2(p1) {
                            let mut out = vec![];
                            self.emit_step(st, &mut out);
                            self.emit_step(mk(op, cv, p1, cf, t), &mut out);
                            let sc = plan_score(&out);
                            if best.as_ref().map_or(true, |b| (out.len(), sc) < (b.0, b.1)) {
                                best = Some((out.len(), sc, out));
                            }
                        }
                    }
                }
                // F1 x F1 (collect a few)
                {
                    let mut hits = 0;
                    for xi in 0..self.f1v.len() {
                        let x = self.f1v[xi];
                        let n = inverses(t, x, lim, &mut inv);
                        for &(y, op, xf) in &inv[..n] {
                            if self.f1_tab.contains(y) {
                                let mut out = vec![];
                                self.emit_step(mk(op, x, y, xf, t), &mut out);
                                let sc = plan_score(&out);
                                if best.as_ref().map_or(true, |b| (out.len(), sc) < (b.0, b.1)) {
                                    best = Some((out.len(), sc, out));
                                }
                                hits += 1;
                            }
                        }
                        if hits >= 24 {
                            break;
                        }
                    }
                    self.work += self.f1v.len() as u64;
                }
                if let Some((_, _, out)) = best {
                    return Some(out);
                }
                // self ops on F2
                if t % 2 == 0 && !self.f1_tab.contains(t / 2) && !self.pool_tab.contains(t / 2) {
                    if let Some(st) = self.in_f2(t / 2) {
                        let h = t / 2;
                        let mut out = vec![];
                        self.emit_step(st, &mut out);
                        self.emit_step(Ins { op: ADD, a: h, b: h, r: t }, &mut out);
                        return Some(out);
                    }
                }
                // F1 x F1
                if let Some(st) = self.join11(t) {
                    let mut out = vec![];
                    self.emit_step(st, &mut out);
                    return Some(out);
                }
            }
            4 => {
                self.ensure_f2();
                // G2 ∩ F2
                let pool = self.pool.clone();
                for &c1 in &pool {
                    let n1 = inverses(t, c1, lim, &mut inv);
                    for &(p1, op1, cf1) in &inv[..n1] {
                        for &c2 in &pool {
                            let n2 = inverses(p1, c2, lim, &mut inv2);
                            for &(p2, op2, cf2) in &inv2[..n2] {
                                if self.f2_tab.contains(p2) {
                                    let mut out = vec![];
                                    self.emit_step(mk(op2, c2, p2, cf2, p1), &mut out);
                                    self.emit_step(mk(op1, c1, p1, cf1, t), &mut out);
                                    return Some(out);
                                }
                            }
                        }
                    }
                }
                self.work += (pool.len() * pool.len() * 6) as u64;
                // F2 x F1
                if let Some(st) = self.join21(t) {
                    let mut out = vec![];
                    self.emit_step(st, &mut out);
                    return Some(out);
                }
                // G1 ∩ (F1 x F1)
                for &c1 in &pool {
                    let n1 = inverses(t, c1, lim, &mut inv);
                    for &(p1, op1, cf1) in &inv[..n1] {
                        if let Some(st) = self.join11(p1) {
                            let mut out = vec![];
                            self.emit_step(st, &mut out);
                            self.emit_step(mk(op1, c1, p1, cf1, t), &mut out);
                            return Some(out);
                        }
                    }
                }
                // self ops: t = h+h or h*h with h at level 3 (cheap partial: h in F1xF1)
            }
            5 => {
                self.ensure_f2();
                let pool = self.pool.clone();
                // F2 x F2
                if let Some(st) = self.join22(t) {
                    let mut out = vec![];
                    self.emit_step(st, &mut out);
                    return Some(out);
                }
                // G1 ∩ (F2 x F1)
                for &c1 in &pool {
                    let n1 = inverses(t, c1, lim, &mut inv);
                    for &(p1, op1, cf1) in &inv[..n1] {
                        if let Some(st) = self.join21(p1) {
                            let mut out = vec![];
                            self.emit_step(st, &mut out);
                            self.emit_step(mk(op1, c1, p1, cf1, t), &mut out);
                            return Some(out);
                        }
                    }
                }
                if deep {
                    // G3 ∩ F2
                    for &c1 in &pool {
                        let n1 = inverses(t, c1, lim, &mut inv);
                        for &(p1, op1, cf1) in &inv[..n1] {
                            for &c2 in &pool {
                                let n2 = inverses(p1, c2, lim, &mut inv2);
                                for &(p2, op2, cf2) in &inv2[..n2] {
                                    for &c3 in &pool {
                                        let n3 = inverses(p2, c3, lim, &mut inv3);
                                        for &(p3, op3, cf3) in &inv3[..n3] {
                                            if self.f2_tab.contains(p3) {
                                                let mut out = vec![];
                                                self.emit_step(mk(op3, c3, p3, cf3, p2), &mut out);
                                                self.emit_step(mk(op2, c2, p2, cf2, p1), &mut out);
                                                self.emit_step(mk(op1, c1, p1, cf1, t), &mut out);
                                                return Some(out);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    self.work += (pool.len().pow(3) * 36) as u64;
                }
            }
            _ => {}
        }
        None
    }

    /// Backward divisibility beam: residual chains t = ((R*e1 ± f1)*e2 ± f2)... or gap steps.
    /// Returns (plan steps from deepest residual upward, terminal residual) with total cost.
    pub fn beam_far(&mut self, t: u64, pool_in: &[u64], width: usize, use_f1: bool, rate: f64) -> Option<Vec<Ins>> {
        #[derive(Clone)]
        struct St {
            r: u64,
            cost: u32,
            steps: Vec<(u64, u64, u8)>, // (e, f, kind): kind 0: p=r*e+f, 1: p=r*e-f, 2: p=r+f, 3: p=f-r
        }
        let lim = self.lim;
        let pool: Vec<u64> = pool_in.to_vec();
        
        let max_depth = 12;
        let f1_big: Vec<u64> = self.f1v.iter().copied().filter(|&e| e >= 1024).collect();
        let mut beam: Vec<St> = vec![St { r: t, cost: 0, steps: vec![] }];
        let mut best: Option<(u32, St, u32)> = None; // (total, state, term_cost)
        let term = |fw: &mut Fwd, r: u64| -> Option<u32> {
            if fw.pool_tab.contains(r) {
                Some(0)
            } else if fw.f1_tab.contains(r) {
                Some(1)
            } else if fw.in_f2(r).is_some() {
                Some(2)
            } else {
                None
            }
        };
        
        let est = |r: u64| -> f64 { ((64 - r.leading_zeros()) as f64 / rate) + 1.0 };
        for _depth in 0..max_depth {
            let mut next: Vec<(f64, St)> = vec![];
            for st in &beam {
                let r = st.r;
                if let Some(bc) = best.as_ref().map(|b| b.0) {
                    if st.cost + 1 >= bc {
                        continue;
                    }
                }
                let mut push = |nr: u64, add: u32, e: u64, f: u64, kind: u8, next: &mut Vec<(f64, St)>| {
                    if nr == 0 || nr >= r && kind < 2 {
                        return;
                    }
                    let mut steps = st.steps.clone();
                    steps.push((e, f, kind));
                    let ns = St { r: nr, cost: st.cost + add, steps };
                    next.push((ns.cost as f64 + est(nr), ns));
                };
                for &e in &pool {
                    if e < 2 {
                        continue;
                    }
                    // exact division
                    if r % e == 0 {
                        push(r / e, 1, e, 0, 0, &mut next);
                    }
                    for &f in &pool {
                        if f < r {
                            let d = r - f;
                            if d % e == 0 && d / e >= 1 {
                                push(d / e, 2, e, f, 0, &mut next);
                            }
                        }
                        if let Some(d) = r.checked_add(f) {
                            if d % e == 0 && (d as u128) <= lim as u128 {
                                push(d / e, 2, e, f, 1, &mut next);
                            }
                        }
                    }
                    // min residue with F1 offset (cost 3)
                    let m = r % e;
                    if m > 0 && self.f1_tab.contains(m) && !self.pool_tab.contains(m) {
                        push((r - m) / e, 3, e, m, 0, &mut next);
                    }
                    let m2 = e - m;
                    if m > 0 && self.f1_tab.contains(m2) && !self.pool_tab.contains(m2) {
                        if let Some(d) = r.checked_add(m2) {
                            if d <= lim {
                                push(d / e, 3, e, m2, 1, &mut next);
                            }
                        }
                    }
                }
                // F1-built multipliers (cost: build e + mul + optional add)
                if use_f1 {
                    for &e in f1_big.iter() {
                        if e < 1024 {
                            continue;
                        }
                        if e > r {
                            break;
                        }
                        let m = r % e;
                        if m == 0 {
                            push(r / e, 2, e, 0, 0, &mut next);
                        } else if self.pool_tab.contains(m) {
                            push((r - m) / e, 3, e, m, 0, &mut next);
                        } else if self.pool_tab.contains(e - m) {
                            if let Some(d) = r.checked_add(e - m) {
                                if d <= lim {
                                    push(d / e, 3, e, e - m, 1, &mut next);
                                }
                            }
                        }
                    }
                }
                // gap steps against big pool values
                for &f in &pool {
                    if f < r && (r - f) < r / 8 {
                        push(r - f, 1, 1, f, 2, &mut next);
                    } else if f > r && (f - r) < r / 8 {
                        push(f - r, 1, 1, f, 3, &mut next);
                    }
                }
            }
            if next.is_empty() {
                break;
            }
            next.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            // dedup by residual
            let mut seen: Vec<u64> = vec![];
            beam.clear();
            for (_, st) in next {
                if seen.contains(&st.r) {
                    continue;
                }
                seen.push(st.r);
                // terminal?
                if let Some(tc) = term(self, st.r) {
                    let tot = st.cost + tc;
                    if best.as_ref().map_or(true, |b| tot < b.0) {
                        best = Some((tot, st.clone(), tc));
                    }
                    continue;
                }
                beam.push(st);
                if beam.len() >= width {
                    break;
                }
            }
            if beam.is_empty() {
                break;
            }
        }
        let (_, st, _) = best?;
        // build plan: terminal residual first, then steps reversed
        let mut out: Vec<Ins> = vec![];
        let r0 = st.r;
        if !self.pool_tab.contains(r0) {
            if self.f1_tab.contains(r0) {
                self.expand(r0, &mut out);
            } else {
                let stp = self.in_f2(r0)?;
                self.emit_step(stp, &mut out);
            }
        }
        let mut v = r0;
        for &(e, f, kind) in st.steps.iter().rev() {
            match kind {
                0 | 1 => {
                    if e >= 2 {
                        if !self.pool_tab.contains(e) && !out.iter().any(|i| i.r == e) {
                            self.expand(e, &mut out);
                        }
                        let nv = v.checked_mul(e)?;
                        if nv > lim { return None; }
                        out.push(Ins { op: MUL, a: v, b: e, r: nv });
                        v = nv;
                    }
                    if f > 0 {
                        if !self.pool_tab.contains(f) && !out.iter().any(|i| i.r == f) {
                            self.expand(f, &mut out);
                        }
                        let nv = if kind == 0 { v.checked_add(f)? } else { v.checked_sub(f)? };
                        if nv == 0 || nv > lim { return None; }
                        out.push(Ins { op: if kind == 0 { ADD } else { SUB }, a: v, b: f, r: nv });
                        v = nv;
                    }
                }
                2 => {
                    let nv = v.checked_add(f)?;
                    out.push(Ins { op: ADD, a: v, b: f, r: nv });
                    v = nv;
                }
                _ => {
                    let nv = f.checked_sub(v)?;
                    if nv == 0 { return None; }
                    out.push(Ins { op: SUB, a: f, b: v, r: nv });
                    v = nv;
                }
            }
        }
        if v != t {
            return None;
        }
        // drop duplicate results (keep first)
        let mut seen: Vec<u64> = vec![];
        out.retain(|i| {
            if seen.contains(&i.r) || pool.contains(&i.r) { false } else { seen.push(i.r); true }
        });
        Some(out)
    }


    /// Cheapest exact plan with structural level <= max_c.
    pub fn search(&mut self, t: u64, max_c: u32, deep: bool) -> Option<Vec<Ins>> {
        for c in 0..=max_c {
            if let Some(p) = self.search_at(t, c, deep) {
                return Some(p);
            }
        }
        None
    }

    /// Sorted list of (value, cost) over pool/F1/F2 for nearest-value queries.
    pub fn ensure_sorted(&mut self) {
        self.ensure_f2();
        if !self.sorted_all.is_empty() {
            return;
        }
        let mut v: Vec<(u64, u8)> = Vec::with_capacity(self.pool.len() + self.f1v.len() + self.f2v.len());
        v.extend(self.pool.iter().map(|&x| (x, 0u8)));
        v.extend(self.f1v.iter().map(|&x| (x, 1u8)));
        v.extend(self.f2v.iter().map(|&x| (x, 2u8)));
        v.sort_unstable();
        self.sorted_all = v;
    }
}

/// Penalty for creating large non-final intermediates (small ones are reusable constants).
pub fn plan_score(out: &[Ins]) -> u64 {
    let mut s = 0u64;
    if out.len() > 1 {
        for ins in &out[..out.len() - 1] {
            let b = 64 - ins.r.leading_zeros() as u64;
            s += if b <= 16 { b / 4 } else { b };
        }
    }
    s
}

pub fn isqrt(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = (n as f64).sqrt() as u64;
    while (x as u128) * (x as u128) > n as u128 {
        x -= 1;
    }
    while ((x + 1) as u128) * ((x + 1) as u128) <= n as u128 {
        x += 1;
    }
    x
}
