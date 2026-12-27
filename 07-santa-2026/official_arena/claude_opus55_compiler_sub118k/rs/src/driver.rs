//! Greedy cheapest-first construction over a live pool with LRU eviction,
//! optional structure hints, and residual-decomposition fallback for far targets.
use crate::search::*;
use std::collections::HashMap;

#[derive(Clone, Debug)]
pub struct Params {
    pub cap: usize,
    pub sel_c: u32,  // level scanned for all goals each round
    pub deep_c: u32, // level for single-goal deep search
    pub deep: bool,  // allow G3 ∩ F2
    pub seed: u64,
    pub tie: u8, // 0 smallest goal, 1 largest goal, 2 random, 3 most-new-values
    pub rate: f64,
    pub base: f64,
    pub hint_mode: u8, // 0 none, 1 hints first
    pub far_pick: u8,  // 0 smallest bits first, 1 largest first, 2 random
    pub small_bits: u32,
    pub look: u8,
    pub use_donors: bool,
    pub beam_w: usize,
    pub beam_f1: bool,
}

impl Default for Params {
    fn default() -> Self {
        Params { cap: 44, sel_c: 3, deep_c: 5, deep: false, seed: 1, tie: 0, rate: 6.0, base: 10.0, hint_mode: 0, far_pick: 0, small_bits: 22, look: 1, use_donors: false, beam_w: 96, beam_f1: true }
    }
}

pub struct Builder<'a> {
    pub lim: u64,
    pub pool: Vec<u64>,
    last: HashMap<u64, u64>,
    clock: u64,
    pub prog: Vec<Ins>,
    pub remaining: Vec<u64>,
    fwd: Fwd,
    prm: &'a Params,
    rng: u64,
    protect: Vec<u64>,
    max_ops: usize,
    stash: (u64, u64),
    keep: Vec<u64>,
    donors: &'a [Vec<Ins>],
}

impl<'a> Builder<'a> {
    fn rand(&mut self) -> u64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        self.rng
    }

    fn touch(&mut self, v: u64) {
        self.clock += 1;
        self.last.insert(v, self.clock);
    }

    fn emit(&mut self, plan: &[Ins]) {
        let start_clock = self.clock;
        for ins in plan {
            if self.pool.contains(&ins.r) {
                continue;
            }
            debug_assert!(self.pool.contains(&ins.a) && self.pool.contains(&ins.b), "operand missing");
            self.prog.push(*ins);
            self.touch(ins.a);
            self.touch(ins.b);
            self.pool.push(ins.r);
            self.touch(ins.r);
            if let Some(p) = self.remaining.iter().position(|&x| x == ins.r) {
                self.remaining.swap_remove(p);
            }
        }
        self.evict(start_clock);
    }

    fn evict(&mut self, start_clock: u64) {
        while self.pool.len() > self.prm.cap {
            let mut best: Option<((u8, u64), usize)> = None;
            for (i, &v) in self.pool.iter().enumerate() {
                if self.protect.contains(&v) {
                    continue;
                }
                let t = *self.last.get(&v).unwrap_or(&0);
                if t > start_clock {
                    continue;
                }
                let class = if self.keep.contains(&v) {
                    2
                } else if v < (1u64 << self.prm.small_bits) {
                    1
                } else {
                    0
                };
                let key = (class, t);
                if best.map_or(true, |(bk, _)| key < bk) {
                    best = Some((key, i));
                }
            }
            match best {
                Some((_, i)) => {
                    self.pool.swap_remove(i);
                }
                None => break,
            }
        }
    }

    /// Ancestor cone of value t in donor program d (in program order), None if absent.
    fn donor_cone(&self, d: &[Ins], t: u64) -> Option<Vec<Ins>> {
        let k = d.iter().position(|x| x.r == t)?;
        let mut need: Vec<u64> = vec![t];
        let mut mark = vec![false; k + 1];
        mark[k] = true;
        // walk backwards resolving operands to latest earlier def
        let mut stack: Vec<usize> = vec![k];
        while let Some(j) = stack.pop() {
            for v in [d[j].a, d[j].b] {
                if self.pool.contains(&v) {
                    continue;
                }
                if let Some(i) = (0..j).rev().find(|&i| d[i].r == v) {
                    if !mark[i] {
                        mark[i] = true;
                        stack.push(i);
                    }
                } else {
                    return None;
                }
            }
        }
        let _ = &mut need;
        Some((0..=k).filter(|&i| mark[i]).map(|i| d[i]).collect())
    }

    /// Cheapest donor replay for t: instructions whose results are not in pool.
    fn best_replay(&self, t: u64) -> Option<Vec<Ins>> {
        let mut best: Option<Vec<Ins>> = None;
        for d in self.donors.iter() {
            if let Some(cone) = self.donor_cone(d, t) {
                let mut seen: Vec<u64> = vec![];
                let plan: Vec<Ins> = cone
                    .into_iter()
                    .filter(|x| {
                        if self.pool.contains(&x.r) || seen.contains(&x.r) {
                            false
                        } else {
                            seen.push(x.r);
                            true
                        }
                    })
                    .collect();
                if best.as_ref().map_or(true, |b| plan.len() < b.len()) {
                    best = Some(plan);
                }
            }
        }
        best
    }

    /// Emit a replay plan while protecting its inputs from eviction.
    fn emit_replay(&mut self, plan: &[Ins]) -> Option<()> {
        let np = self.protect.len();
        for x in plan {
            for v in [x.a, x.b] {
                if self.pool.contains(&v) && !self.protect.contains(&v) {
                    self.protect.push(v);
                }
            }
        }
        for x in plan {
            if self.pool.contains(&x.r) {
                continue;
            }
            if !self.pool.contains(&x.a) || !self.pool.contains(&x.b) {
                self.protect.truncate(np);
                return None;
            }
            self.emit(&[*x]);
            self.protect.push(x.r);
        }
        self.protect.truncate(np);
        Some(())
    }

    /// Lookahead: how much closer other goals get from the plan's new values.
    fn benefit(&self, g: u64, plan: &[Ins], goals: &[u64]) -> i64 {
        let lim = self.lim;
        let mut inv = [(0u64, 0u8, false); 6];
        let mut ben = 0i64;
        for &g2 in goals {
            if g2 == g {
                continue;
            }
            let mut best = 0i64;
            for ins in plan {
                let v = ins.r;
                let n = inverses(g2, v, lim, &mut inv);
                for &(y, _, _) in &inv[..n] {
                    if self.fwd.pool_tab.contains(y) || plan.iter().any(|i| i.r == y) {
                        best = best.max(4);
                    } else if self.fwd.f1_tab.contains(y) {
                        best = best.max(2);
                    } else if self.fwd.has_f2 && self.fwd.f2_tab.contains(y) {
                        best = best.max(1);
                    }
                }
            }
            ben += best;
        }
        // small intermediates are reusable constants
        for ins in &plan[..plan.len().saturating_sub(1)] {
            if ins.r < (1 << 16) {
                ben += 1;
            }
        }
        ben
    }

    fn est(&self, r: u64) -> f64 {
        if self.fwd.pool_tab.contains(r) {
            return 0.0;
        }
        if self.fwd.f1_tab.contains(r) {
            return 1.0;
        }
        if self.fwd.has_f2 && self.fwd.f2_tab.contains(r) {
            return 2.0;
        }
        let b = 64 - r.leading_zeros();
        ((b as f64 - self.prm.base) / self.prm.rate).max(0.0) + 2.5
    }

    /// Choose a decomposition t = A op R. Returns (A, op, R, a_first, score).
    fn decompose(&mut self, t: u64) -> Option<(u64, u8, u64, bool)> {
        self.fwd.ensure_sorted();
        let lim = self.lim;
        let tb = 64 - t.leading_zeros();
        let mut best: Option<(f64, u64, u8, u64, bool)> = None;
        let mut consider = |score: f64, a: u64, op: u8, r: u64, af: bool, best: &mut Option<(f64, u64, u8, u64, bool)>| {
            if r == 0 || r >= t || r > lim {
                return;
            }
            if best.map_or(true, |b| score < b.0) {
                *best = Some((score, a, op, r, af));
            }
        };
        // (a) nearest additive neighbours
        let sa = &self.fwd.sorted_all;
        let pos = sa.partition_point(|&(v, _)| v < t);
        let lo = pos.saturating_sub(4);
        let hi = (pos + 4).min(sa.len());
        let cand: Vec<(u64, u8)> = sa[lo..hi].to_vec();
        for (a, ca) in cand {
            if a < t && a > 0 {
                let r = t - a;
                let s = ca as f64 + 1.0 + self.est(r);
                consider(s, a, ADD, r, true, &mut best);
            } else if a > t {
                let r = a - t;
                let s = ca as f64 + 1.0 + self.est(r);
                consider(s, a, SUB, r, true, &mut best);
            }
        }
        // (b) exact divisors from pool/F1/F2
        let mut divs: Vec<(u64, u8)> = vec![];
        for &x in self.fwd.pool.iter() {
            if x > 1 && t % x == 0 {
                divs.push((x, 0));
            }
        }
        for &x in self.fwd.f1v.iter() {
            if x > 1 && t % x == 0 {
                divs.push((x, 1));
            }
        }
        for &x in self.fwd.f2v.iter() {
            if x > 1 && t % x == 0 {
                divs.push((x, 2));
            }
        }
        for (a, ca) in divs {
            let r = t / a;
            let s = ca as f64 + 1.0 + self.est(r);
            consider(s, a, MUL, r, true, &mut best);
        }
        // (c) products x*k with x in pool/F1 and k in pool/F1 (cost up to 3), residual additive
        let small: Vec<(u64, u8)> = self
            .fwd
            .pool
            .iter()
            .map(|&x| (x, 0u8))
            .chain(self.fwd.f1v.iter().map(|&x| (x, 1u8)))
            .collect();
        for &(x, cx) in &small {
            if x < 2 {
                continue;
            }
            let k0 = t / x;
            for k in [k0, k0 + 1] {
                if k < 2 {
                    continue;
                }
                let ck = if self.fwd.pool_tab.contains(k) {
                    0
                } else if self.fwd.f1_tab.contains(k) {
                    1
                } else {
                    continue;
                };
                let prod = (x as u128) * (k as u128);
                if prod > lim as u128 {
                    continue;
                }
                let prod = prod as u64;
                let cp = (cx + ck) as f64 + 1.0;
                if prod == t {
                    continue;
                }
                if prod < t {
                    let r = t - prod;
                    consider(cp + 1.0 + self.est(r), prod, ADD, r, true, &mut best);
                } else {
                    let r = prod - t;
                    consider(cp + 1.0 + self.est(r), prod, SUB, r, true, &mut best);
                }
            }
        }
        // (d) t = A*R + B with A in pool, B in pool/F1: (t-B) % A == 0
        let pool = self.fwd.pool.clone();
        for &a in &pool {
            if a < 3 {
                continue;
            }
            for &(bv, cb) in &small {
                if bv >= t {
                    continue;
                }
                let d = t - bv;
                if d % a == 0 {
                    let r = d / a;
                    let s = cb as f64 + 2.0 + self.est(r);
                    // encode as composite: we mark op=255 meaning (A*R)+B; store B in high via separate path
                    if best.map_or(true, |b| s < b.0) && r > 1 {
                        best = Some((s, a, 255, r, false));
                        self.stash = (a, bv);
                    }
                }
            }
        }
        let _ = tb;
        best.map(|(_, a, op, r, af)| (a, op, r, af))
    }

    fn build_far(&mut self, t: u64, depth: u32) -> Option<()> {
        if depth > 48 || self.prog.len() > self.max_ops {
            return None;
        }
        if self.pool.contains(&t) {
            return Some(());
        }
        self.fwd.build(&self.pool, self.lim, false);
        for c in 0..=self.prm.deep_c {
            if let Some(pl) = self.fwd.search_at(t, c, self.prm.deep) {
                self.emit(&pl);
                return Some(());
            }
        }
        if self.prm.beam_w > 0 {
            let (bw, bf, rt) = (self.prm.beam_w, self.prm.beam_f1, self.prm.rate);
            let pool_c = self.pool.clone();
            if let Some(pl) = self.fwd.beam_far(t, &pool_c, bw, bf, rt) {
                // validate operands availability sequentially
                let mut ok = true;
                let mut have: Vec<u64> = vec![];
                for i in &pl {
                    let av = |v: u64| self.pool.contains(&v) || have.contains(&v);
                    if !av(i.a) || !av(i.b) {
                        ok = false;
                        break;
                    }
                    have.push(i.r);
                }
                if ok {
                    let np = self.protect.len();
                    for i in &pl {
                        for v in [i.a, i.b] {
                            if self.pool.contains(&v) { self.protect.push(v); }
                        }
                    }
                    for i in &pl {
                        self.emit(&[*i]);
                        self.protect.push(i.r);
                    }
                    self.protect.truncate(np);
                    if self.pool.contains(&t) {
                        return Some(());
                    }
                }
            }
        }
        self.stash = (0, 0);
        let (a, op, r, _af) = self.decompose(t)?;
        let np = self.protect.len();
        if op == 255 {
            // t = A*R + B
            let (av, bv) = self.stash;
            self.protect.push(av);
            self.protect.push(bv);
            self.build_far(r, depth + 1)?;
            self.protect.push(r);
            let prod = av.checked_mul(r)?;
            self.ensure_value(bv)?;
            self.ensure_value(av)?;
            if !self.pool.contains(&r) || !self.pool.contains(&av) || !self.pool.contains(&bv) {
                return None;
            }
            self.emit(&[Ins { op: MUL, a: av, b: r, r: prod }]);
            if prod != t {
                self.protect.push(prod);
                self.emit(&[Ins { op: ADD, a: prod, b: bv, r: t }]);
            }
            self.protect.truncate(np);
            return Some(());
        }
        // ensure A built first, keep it protected
        self.ensure_value(a)?;
        self.protect.push(a);
        self.build_far(r, depth + 1)?;
        self.protect.push(r);
        self.ensure_value(a)?;
        if !self.pool.contains(&a) {
            return None;
        }
        let ins = match op {
            ADD => Ins { op: ADD, a, b: r, r: t },
            SUB => Ins { op: SUB, a, b: r, r: t },
            MUL => Ins { op: MUL, a, b: r, r: t },
            _ => return None,
        };
        if !self.pool.contains(&r) {
            return None;
        }
        self.emit(&[ins]);
        self.protect.truncate(np);
        Some(())
    }

    /// Make sure value v is in the pool (exact search up to level 5, else far-build).
    fn ensure_value(&mut self, v: u64) -> Option<()> {
        if self.pool.contains(&v) {
            return Some(());
        }
        self.fwd.build(&self.pool, self.lim, false);
        for c in 0..=5 {
            if let Some(pl) = self.fwd.search_at(v, c, false) {
                self.emit(&pl);
                return if self.pool.contains(&v) { Some(()) } else { None };
            }
        }
        self.build_far(v, 1)
    }
}

pub fn solve(start: &[u64], targets: &[u64], lim: u64, hints: &[u64], prm: &Params, donors: &[Vec<Ins>]) -> Option<Vec<Ins>> {
    solve_from(start, targets, lim, hints, prm, donors)
}

/// Greedy construction from an arbitrary initial pool (values assumed available).
pub fn solve_from(init_pool: &[u64], targets: &[u64], lim: u64, hints: &[u64], prm: &Params, donors: &[Vec<Ins>]) -> Option<Vec<Ins>> {
    let mut pool: Vec<u64> = vec![];
    for &s in init_pool {
        if !pool.contains(&s) {
            pool.push(s);
        }
    }
    let remaining: Vec<u64> = targets.iter().copied().filter(|t| !pool.contains(t)).collect();
    let mut b = Builder {
        lim,
        pool,
        last: HashMap::new(),
        clock: 0,
        prog: vec![],
        remaining,
        fwd: Fwd::new(),
        prm,
        rng: prm.seed.wrapping_mul(0x9E3779B97F4A7C15) | 1,
        protect: vec![],
        max_ops: 1500,
        stash: (0, 0),
        keep: if prm.hint_mode > 0 { hints.to_vec() } else { vec![] },
        donors,
    };
    for v in b.pool.clone() {
        b.touch(v);
    }
    let mut pending: Vec<u64> = if prm.hint_mode > 0 {
        hints.iter().copied().filter(|&h| h >= 2 && h <= lim && !b.pool.contains(&h)).collect()
    } else {
        vec![]
    };
    let mut guard = 0;
    while !b.remaining.is_empty() {
        guard += 1;
        if guard > 2000 || b.prog.len() > b.max_ops {
            return None;
        }
        pending.retain(|h| !b.pool.contains(h) && !b.prog.iter().any(|i| i.r == *h));
        let goals: Vec<u64> = if !pending.is_empty() { pending.clone() } else { b.remaining.clone() };
        b.fwd.build(&b.pool, lim, false);
        let mut chosen: Option<(u64, Vec<Ins>)> = None;
        for c in 0..=prm.sel_c {
            let mut cands: Vec<(u64, Vec<Ins>)> = vec![];
            for &g in &goals {
                if let Some(pl) = b.fwd.search_at(g, c, prm.deep) {
                    cands.push((g, pl));
                }
            }
            if !cands.is_empty() {
                // prefer shortest plan, then lookahead benefit, then tie rule
                let minlen = cands.iter().map(|c| c.1.len()).min().unwrap();
                cands.retain(|c| c.1.len() == minlen);
                if prm.look > 0 && cands.len() > 1 {
                    let mut bens: Vec<i64> = vec![];
                    for (g, pl) in &cands {
                        bens.push(b.benefit(*g, pl, &goals));
                    }
                    let mb = *bens.iter().max().unwrap();
                    let mut k = 0;
                    cands.retain(|_| {
                        let keep = bens[k] == mb;
                        k += 1;
                        keep
                    });
                }
                let idx = match prm.tie {
                    0 => (0..cands.len()).min_by_key(|&i| cands[i].0).unwrap(),
                    1 => (0..cands.len()).max_by_key(|&i| cands[i].0).unwrap(),
                    _ => (b.rand() % cands.len() as u64) as usize,
                };
                chosen = Some(cands.swap_remove(idx));
                break;
            }
        }
        match chosen {
            Some((_g, plan)) => {
                b.emit(&plan);
            }
            None => {
                // replay-aware far build
                let mut rp: Option<(u64, Vec<Ins>)> = None;
                if !b.donors.is_empty() && pending.is_empty() {
                    for &g in &goals {
                        if let Some(pl) = b.best_replay(g) {
                            if rp.as_ref().map_or(true, |r| pl.len() < r.1.len()) {
                                rp = Some((g, pl));
                            }
                        }
                    }
                }
                let g = match &rp {
                    Some((g, _)) => *g,
                    None => match prm.far_pick {
                        0 => *goals.iter().min().unwrap(),
                        1 => *goals.iter().max().unwrap(),
                        _ => goals[(b.rand() % goals.len() as u64) as usize],
                    },
                };
                let mut done = false;
                if let Some((_, pl)) = &rp {
                    // deep exact search might beat the replay
                    let mut deep_plan: Option<Vec<Ins>> = None;
                    for c in 4..=prm.deep_c {
                        if c as usize >= pl.len() {
                            break;
                        }
                        if let Some(dp) = b.fwd.search_at(g, c, prm.deep) {
                            deep_plan = Some(dp);
                            break;
                        }
                    }
                    if let Some(dp) = deep_plan {
                        b.emit(&dp);
                        done = true;
                    } else if b.emit_replay(pl).is_some() && b.pool.contains(&g) {
                        done = true;
                    }
                }
                if !done && !b.pool.contains(&g) {
                    b.build_far(g, 0)?;
                }
                b.protect.clear();
            }
        }
    }
    Some(b.prog)
}

/// Assign registers by liveness. Returns register-level program.
pub fn regalloc(start: &[u64], prog: &[Ins]) -> Option<Vec<[u8; 4]>> {
    let ns = start.len();
    let n = prog.len();
    let mut cur_def: HashMap<u64, usize> = HashMap::new();
    for (i, &v) in start.iter().enumerate() {
        cur_def.entry(v).or_insert(i);
    }
    let mut last_use = vec![usize::MAX; ns + n];
    let mut opnd = vec![(0usize, 0usize); n];
    for (k, ins) in prog.iter().enumerate() {
        let da = *cur_def.get(&ins.a)?;
        let db = *cur_def.get(&ins.b)?;
        opnd[k] = (da, db);
        last_use[da] = k;
        last_use[db] = k;
        cur_def.insert(ins.r, ns + k);
    }
    let mut reg_of = vec![usize::MAX; ns + n];
    let mut free = [true; 48];
    for i in 0..ns {
        reg_of[i] = i;
        free[i] = last_use[i] == usize::MAX;
    }
    let mut out = Vec::with_capacity(n);
    for (k, ins) in prog.iter().enumerate() {
        let (da, db) = opnd[k];
        let ra = reg_of[da];
        let rb = reg_of[db];
        let fa = last_use[da] == k;
        let fb = last_use[db] == k;
        if fa {
            free[ra] = true;
        }
        if fb {
            free[rb] = true;
        }
        let rd = if fa {
            ra
        } else if fb {
            rb
        } else {
            (0..48).find(|&r| free[r])?
        };
        free[rd] = false;
        reg_of[ns + k] = rd;
        if last_use[ns + k] == usize::MAX {
            free[rd] = true;
        }
        out.push([ins.op, ra as u8, rb as u8, rd as u8]);
    }
    Some(out)
}

/// Exact referee semantics.
pub fn verify(start: &[u64], targets: &[u64], lim: u64, prog: &[[u8; 4]]) -> bool {
    if prog.len() > 4096 || start.is_empty() || start.len() > 48 {
        return false;
    }
    let mut reg = [0u64; 48];
    reg[..start.len()].copy_from_slice(start);
    let mut rem: std::collections::HashSet<u64> = targets.iter().copied().collect();
    for s in start {
        rem.remove(s);
    }
    for &[op, i, j, k] in prog {
        let (i, j, k) = (i as usize, j as usize, k as usize);
        if i >= 48 || j >= 48 || k >= 48 {
            return false;
        }
        let (a, b) = (reg[i], reg[j]);
        if a == 0 || b == 0 || a > lim || b > lim {
            return false;
        }
        let v = match apply(op, a, b, lim) {
            Some(v) => v,
            None => return false,
        };
        if v == 0 {
            return false;
        }
        reg[k] = v;
        rem.remove(&v);
    }
    rem.is_empty()
}
