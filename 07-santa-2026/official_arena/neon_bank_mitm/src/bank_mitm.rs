//! 45-Register Shared-Bank + Backward Beam-Dictionary + Fast Barrett F2/F3 MITM
//! + Greedy Bank Promotion + Phased Bank Refresh Engine.

use crate::dag::{FastBloom, FastDiv, FastU64Map, mix64};
use referee::{Coverage, Inst, Op, Program, Puzzle, REGISTERS, evaluate, verify};
use std::collections::HashMap;

pub const MAX_BANK: usize = 45; // r0..r44 = bank, r45..r47 = 3 scratch regs (sc0, sc1, sc2)
const SC0: u8 = 45;
const SC1: u8 = 46;
const SC2: u8 = 47;

#[derive(Clone, Copy, Debug)]
pub struct F1Entry {
    pub val: u64,
    pub op: Op,
    pub ra: u8,
    pub rb: u8,
}

#[derive(Clone, Copy, Debug)]
pub struct F2Entry {
    pub val: u64,
    pub op: Op,
    pub f1_idx: u32,
    pub rc: u8,        // 255 means self-op (f1 op f1)
    pub rc_first: bool, // true => bank[rc] op f1; false => f1 op bank[rc]
}

#[derive(Clone, Copy, Debug)]
pub enum FwdExpr {
    F0(u8),
    F1(u32),
    F2(u32),
    /// 3 ops: f2 op bank[rc] (or bank[rc] op f2, or f2 op f2 if rc == 255)
    F3Chain {
        f2_idx: u32,
        op: Op,
        rc: u8,
        rc_first: bool,
    },
    /// 3 ops: f1_a op f1_b
    F3Tree {
        f1_a: u32,
        op: Op,
        f1_b: u32,
    },
}

impl FwdExpr {
    #[inline(always)]
    pub fn cost(self) -> usize {
        match self {
            FwdExpr::F0(_) => 0,
            FwdExpr::F1(_) => 1,
            FwdExpr::F2(_) => 2,
            FwdExpr::F3Chain { .. } | FwdExpr::F3Tree { .. } => 3,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub enum BackStep {
    OpBank { op: Op, reg: u8, reg_first: bool },
    Double,
    Square,
    OpF1 { op: Op, f1_idx: u32, f1_first: bool },
    MulBankAddBank { mul_r: u8, add_r: u8, sub: bool },
    MulBankDivBank { mul_r: u8, div_r: u8 },
    MulBankAddF1 { mul_r: u8, f1_idx: u32, sub: bool },
    MulF1AddBank { f1_idx: u32, add_r: u8, sub: bool },
    MulF1AddF1 { f1_mul: u32, f1_add: u32, sub: bool },
}

impl BackStep {
    #[inline(always)]
    pub fn cost(self) -> usize {
        match self {
            BackStep::OpBank { .. } | BackStep::Double | BackStep::Square => 1,
            BackStep::OpF1 { .. }
            | BackStep::MulBankAddBank { .. }
            | BackStep::MulBankDivBank { .. } => 2,
            BackStep::MulBankAddF1 { .. } | BackStep::MulF1AddBank { .. } => 3,
            BackStep::MulF1AddF1 { .. } => 4,
        }
    }
}

#[derive(Clone, Debug)]
pub enum TargetPlan {
    Fwd(FwdExpr),
    Combine {
        a: FwdExpr,
        op: Op,
        b: FwdExpr,
    },
    /// T = (q * d +/- r) [/ bank[div_by]]
    MulAdd {
        q: FwdExpr,
        d: FwdExpr,
        r: Option<(FwdExpr, bool)>, // (expr, is_sub)
        div_by: Option<u8>,
    },
    /// Forward chain from `start` applying `steps` in forward order (first -> last)
    Chain {
        start: FwdExpr,
        steps: Vec<BackStep>,
    },
}

impl TargetPlan {
    pub fn cost(&self) -> usize {
        match self {
            TargetPlan::Fwd(e) => e.cost(),
            TargetPlan::Combine { a, b, .. } => a.cost() + b.cost() + 1,
            TargetPlan::MulAdd { q, d, r, div_by } => {
                q.cost()
                    + d.cost()
                    + 1
                    + r.map_or(0, |(re, _)| re.cost() + 1)
                    + usize::from(div_by.is_some())
            }
            TargetPlan::Chain { start, steps } => {
                start.cost() + steps.iter().map(|s| s.cost()).sum::<usize>()
            }
        }
    }
}

#[derive(Clone)]
pub struct Bank {
    pub vals: Vec<u64>,
    pub setup: Vec<Inst>,
    pub limit: u64,
}

pub struct BankIndex {
    pub bank: Bank,
    pub f0_map: FastU64Map<u8>,
    pub f0_divs: Vec<(FastDiv, u8)>,
    pub f1: Vec<F1Entry>,
    pub f1_map: FastU64Map<u32>,
    pub f1_bloom: FastBloom,
    pub f1_divs: Vec<(FastDiv, u32)>,
    pub f2: Vec<F2Entry>,
    pub f2_map: FastU64Map<u32>,
    pub f2_bloom: FastBloom,
    /// Sorted (bank[j] % d, j) for each entry in f0_divs
    pub mod_f0: Vec<Vec<(u64, u8)>>,
    /// Sorted (f1[k].val % d, k) for each entry in f0_divs with d >= 24
    pub mod_f1: Vec<Vec<(u64, u32)>>,
    pub max_f0: u64,
    pub max_f1: u64,
    pub max_f2: u64,
    /// Small bank entries (2..=24) for exact-division wrapper
    pub small_mults: Vec<(u64, u8)>,
}

impl BankIndex {
    pub fn build(bank: Bank, build_mod_f1: bool) -> Self {
        let limit = bank.limit;
        let b = bank.vals.len();
        let mut f0_map = FastU64Map::with_capacity(b * 2);
        let mut f0_divs = Vec::with_capacity(b);
        let mut max_f0 = 0u64;
        let mut small_mults = Vec::new();
        for (i, &v) in bank.vals.iter().enumerate() {
            f0_map.insert_if_absent(v, i as u8);
            if v > max_f0 {
                max_f0 = v;
            }
            if v >= 2 {
                f0_divs.push((FastDiv::new(v), i as u8));
                if v <= 24 {
                    small_mults.push((v, i as u8));
                }
            }
        }
        // Sort f0_divs descending by divisor value (larger jumps first!)
        f0_divs.sort_unstable_by(|a, b| b.0.d.cmp(&a.0.d));
        small_mults.sort_unstable_by_key(|&(v, _)| v);

        // Build F1
        let mut f1 = Vec::with_capacity(b * b * 2);
        let mut f1_map = FastU64Map::with_capacity(b * b * 2);
        let mut max_f1 = 0u64;

        let mut try_add_f1 = |op: Op, ra: u8, rb: u8, va: u64, vb: u64| {
            if let Some(v) = evaluate(op, va, vb, limit) {
                if !f0_map.contains(v) && f1_map.insert_if_absent(v, f1.len() as u32) {
                    f1.push(F1Entry { val: v, op, ra, rb });
                    if v > max_f1 {
                        max_f1 = v;
                    }
                }
            }
        };

        for i in 0..b {
            let va = bank.vals[i];
            for j in i..b {
                let vb = bank.vals[j];
                try_add_f1(Op::Add, i as u8, j as u8, va, vb);
                try_add_f1(Op::Mul, i as u8, j as u8, va, vb);
                if va > vb {
                    try_add_f1(Op::Sub, i as u8, j as u8, va, vb);
                    if va.is_multiple_of(vb) {
                        try_add_f1(Op::Div, i as u8, j as u8, va, vb);
                    }
                } else if vb > va {
                    try_add_f1(Op::Sub, j as u8, i as u8, vb, va);
                    if vb.is_multiple_of(va) {
                        try_add_f1(Op::Div, j as u8, i as u8, vb, va);
                    }
                } else if !f0_map.contains(1) {
                    try_add_f1(Op::Div, i as u8, j as u8, va, vb);
                }
            }
        }

        let mut f1_bloom = FastBloom::new(f1.len().max(64));
        let mut f1_divs = Vec::with_capacity(f1.len());
        for (idx, e) in f1.iter().enumerate() {
            f1_bloom.insert(e.val);
            if e.val >= 2 {
                f1_divs.push((FastDiv::new(e.val), idx as u32));
            }
        }

        // Build F2: all (f1 op bank[c]), (bank[c] - f1), (f1 + f1), (f1 * f1)
        let est_f2 = (f1.len() * b * 3).min(450_000);
        let mut f2 = Vec::with_capacity(est_f2);
        let mut f2_map = FastU64Map::with_capacity(est_f2);
        let mut max_f2 = 0u64;

        for (p_idx, pe) in f1.iter().enumerate() {
            let pv = pe.val;
            let pidx = p_idx as u32;
            // Self ops: 2*pv, pv*pv
            if let Some(v) = evaluate(Op::Add, pv, pv, limit) {
                if !f0_map.contains(v)
                    && !f1_map.contains(v)
                    && f2_map.insert_if_absent(v, f2.len() as u32)
                {
                    f2.push(F2Entry {
                        val: v,
                        op: Op::Add,
                        f1_idx: pidx,
                        rc: 255,
                        rc_first: false,
                    });
                    if v > max_f2 {
                        max_f2 = v;
                    }
                }
            }
            if let Some(v) = evaluate(Op::Mul, pv, pv, limit) {
                if !f0_map.contains(v)
                    && !f1_map.contains(v)
                    && f2_map.insert_if_absent(v, f2.len() as u32)
                {
                    f2.push(F2Entry {
                        val: v,
                        op: Op::Mul,
                        f1_idx: pidx,
                        rc: 255,
                        rc_first: false,
                    });
                    if v > max_f2 {
                        max_f2 = v;
                    }
                }
            }
            for c in 0..b {
                let cv = bank.vals[c];
                let rc = c as u8;
                // pv + cv
                if pv <= limit - cv {
                    let v = pv + cv;
                    if !f0_map.contains(v)
                        && !f1_map.contains(v)
                        && f2_map.insert_if_absent(v, f2.len() as u32)
                    {
                        f2.push(F2Entry {
                            val: v,
                            op: Op::Add,
                            f1_idx: pidx,
                            rc,
                            rc_first: false,
                        });
                        if v > max_f2 {
                            max_f2 = v;
                        }
                    }
                }
                // pv - cv or cv - pv
                if pv > cv {
                    let v = pv - cv;
                    if !f0_map.contains(v)
                        && !f1_map.contains(v)
                        && f2_map.insert_if_absent(v, f2.len() as u32)
                    {
                        f2.push(F2Entry {
                            val: v,
                            op: Op::Sub,
                            f1_idx: pidx,
                            rc,
                            rc_first: false,
                        });
                        if v > max_f2 {
                            max_f2 = v;
                        }
                    }
                } else if cv > pv {
                    let v = cv - pv;
                    if !f0_map.contains(v)
                        && !f1_map.contains(v)
                        && f2_map.insert_if_absent(v, f2.len() as u32)
                    {
                        f2.push(F2Entry {
                            val: v,
                            op: Op::Sub,
                            f1_idx: pidx,
                            rc,
                            rc_first: true,
                        });
                        if v > max_f2 {
                            max_f2 = v;
                        }
                    }
                }
                // pv * cv
                let prod = (pv as u128) * (cv as u128);
                if prod <= limit as u128 {
                    let v = prod as u64;
                    if !f0_map.contains(v)
                        && !f1_map.contains(v)
                        && f2_map.insert_if_absent(v, f2.len() as u32)
                    {
                        f2.push(F2Entry {
                            val: v,
                            op: Op::Mul,
                            f1_idx: pidx,
                            rc,
                            rc_first: false,
                        });
                        if v > max_f2 {
                            max_f2 = v;
                        }
                    }
                }
                // Exact divisions pv / cv or cv / pv
                if cv > 1 && pv.is_multiple_of(cv) {
                    let v = pv / cv;
                    if !f0_map.contains(v)
                        && !f1_map.contains(v)
                        && f2_map.insert_if_absent(v, f2.len() as u32)
                    {
                        f2.push(F2Entry {
                            val: v,
                            op: Op::Div,
                            f1_idx: pidx,
                            rc,
                            rc_first: false,
                        });
                        if v > max_f2 {
                            max_f2 = v;
                        }
                    }
                } else if pv > 1 && cv > pv && cv.is_multiple_of(pv) {
                    let v = cv / pv;
                    if !f0_map.contains(v)
                        && !f1_map.contains(v)
                        && f2_map.insert_if_absent(v, f2.len() as u32)
                    {
                        f2.push(F2Entry {
                            val: v,
                            op: Op::Div,
                            f1_idx: pidx,
                            rc,
                            rc_first: true,
                        });
                        if v > max_f2 {
                            max_f2 = v;
                        }
                    }
                }
            }
        }

        let mut f2_bloom = FastBloom::new(f2.len().max(64));
        for e in &f2 {
            f2_bloom.insert(e.val);
        }

        // Precompute residue tables mod_f0 and mod_f1 for instant backward divisibility!
        let mut mod_f0 = Vec::with_capacity(f0_divs.len());
        let mut mod_f1 = Vec::with_capacity(f0_divs.len());
        for &(fd, _) in &f0_divs {
            let mut m0: Vec<(u64, u8)> = bank
                .vals
                .iter()
                .enumerate()
                .map(|(j, &vj)| (fd.rem(vj), j as u8))
                .collect();
            m0.sort_unstable();
            mod_f0.push(m0);

            if build_mod_f1 && fd.d >= 16 {
                let mut m1: Vec<(u64, u32)> = f1
                    .iter()
                    .enumerate()
                    .map(|(k, pe)| (fd.rem(pe.val), k as u32))
                    .collect();
                m1.sort_unstable();
                mod_f1.push(m1);
            } else {
                mod_f1.push(Vec::new());
            }
        }

        Self {
            bank,
            f0_map,
            f0_divs,
            f1,
            f1_map,
            f1_bloom,
            f1_divs,
            f2,
            f2_map,
            f2_bloom,
            mod_f0,
            mod_f1,
            max_f0,
            max_f1,
            max_f2,
            small_mults,
        }
    }

    #[inline(always)]
    pub fn lookup_le2(&self, v: u64) -> Option<FwdExpr> {
        if v <= self.max_f0 {
            if let Some(r) = self.f0_map.get(v) {
                return Some(FwdExpr::F0(r));
            }
        }
        if v <= self.max_f1 && self.f1_bloom.might_contain(v) {
            if let Some(i) = self.f1_map.get(v) {
                return Some(FwdExpr::F1(i));
            }
        }
        if v <= self.max_f2 && self.f2_bloom.might_contain(v) {
            if let Some(i) = self.f2_map.get(v) {
                return Some(FwdExpr::F2(i));
            }
        }
        None
    }

    #[inline(always)]
    pub fn lookup_le1(&self, v: u64) -> Option<FwdExpr> {
        if v <= self.max_f0 {
            if let Some(r) = self.f0_map.get(v) {
                return Some(FwdExpr::F0(r));
            }
        }
        if v <= self.max_f1 && self.f1_bloom.might_contain(v) {
            if let Some(i) = self.f1_map.get(v) {
                return Some(FwdExpr::F1(i));
            }
        }
        None
    }

    /// Check if `v` is reachable in <= 3 ops (returns cheapest 0/1/2/3-op FwdExpr).
    /// Set `check_f1_tree = true` to also check `f1_a op f1_b` (~3000 checks).
    #[inline]
    pub fn lookup_le3(&self, v: u64, check_f1_tree: bool) -> Option<FwdExpr> {
        if let Some(e) = self.lookup_le2(v) {
            return Some(e);
        }
        let limit = self.bank.limit;
        // Self-ops on F2: v = x + x or v = x * x
        if v % 2 == 0 {
            let h = v / 2;
            if h <= self.max_f2 && self.f2_bloom.might_contain(h) {
                if let Some(f2_idx) = self.f2_map.get(h) {
                    return Some(FwdExpr::F3Chain {
                        f2_idx,
                        op: Op::Add,
                        rc: 255,
                        rc_first: false,
                    });
                }
            }
        }
        let sq = v.isqrt();
        if sq * sq == v && sq <= self.max_f2 && self.f2_bloom.might_contain(sq) {
            if let Some(f2_idx) = self.f2_map.get(sq) {
                return Some(FwdExpr::F3Chain {
                    f2_idx,
                    op: Op::Mul,
                    rc: 255,
                    rc_first: false,
                });
            }
        }
        // F2 op bank[c] (45 iterations, ultra-fast!)
        for (c, &cv) in self.bank.vals.iter().enumerate() {
            let rc = c as u8;
            // f2 + cv = v => f2 = v - cv
            if v > cv {
                let x = v - cv;
                if x <= self.max_f2 && self.f2_bloom.might_contain(x) {
                    if let Some(f2_idx) = self.f2_map.get(x) {
                        return Some(FwdExpr::F3Chain {
                            f2_idx,
                            op: Op::Add,
                            rc,
                            rc_first: false,
                        });
                    }
                }
            }
            // f2 - cv = v => f2 = v + cv
            if v <= limit - cv {
                let x = v + cv;
                if x <= self.max_f2 && self.f2_bloom.might_contain(x) {
                    if let Some(f2_idx) = self.f2_map.get(x) {
                        return Some(FwdExpr::F3Chain {
                            f2_idx,
                            op: Op::Sub,
                            rc,
                            rc_first: false,
                        });
                    }
                }
            }
            // cv - f2 = v => f2 = cv - v
            if cv > v {
                let x = cv - v;
                if x <= self.max_f2 && self.f2_bloom.might_contain(x) {
                    if let Some(f2_idx) = self.f2_map.get(x) {
                        return Some(FwdExpr::F3Chain {
                            f2_idx,
                            op: Op::Sub,
                            rc,
                            rc_first: true,
                        });
                    }
                }
            }
            // f2 / cv = v => f2 = v * cv
            if cv > 1 && cv <= limit / v {
                let x = v * cv;
                if x <= self.max_f2 && self.f2_bloom.might_contain(x) {
                    if let Some(f2_idx) = self.f2_map.get(x) {
                        return Some(FwdExpr::F3Chain {
                            f2_idx,
                            op: Op::Div,
                            rc,
                            rc_first: false,
                        });
                    }
                }
            }
        }
        // f2 * cv = v => cv | v (use FastDiv!)
        for &(fd, rc) in &self.f0_divs {
            let (q, r) = fd.div_rem(v);
            if r == 0 && q <= self.max_f2 && self.f2_bloom.might_contain(q) {
                if let Some(f2_idx) = self.f2_map.get(q) {
                    return Some(FwdExpr::F3Chain {
                        f2_idx,
                        op: Op::Mul,
                        rc,
                        rc_first: false,
                    });
                }
            }
        }
        // Optional: F1 op F1
        if check_f1_tree {
            if v <= self.max_f1 * 2 {
                for (i, e) in self.f1.iter().enumerate() {
                    let a = e.val;
                    if v > a {
                        let b = v - a;
                        if b <= self.max_f1 && self.f1_bloom.might_contain(b) {
                            if let Some(j) = self.f1_map.get(b) {
                                return Some(FwdExpr::F3Tree {
                                    f1_a: i as u32,
                                    op: Op::Add,
                                    f1_b: j,
                                });
                            }
                        }
                    }
                    if v <= limit - a {
                        let b = v + a;
                        if b <= self.max_f1 && self.f1_bloom.might_contain(b) {
                            if let Some(j) = self.f1_map.get(b) {
                                return Some(FwdExpr::F3Tree {
                                    f1_a: j,
                                    op: Op::Sub,
                                    f1_b: i as u32,
                                });
                            }
                        }
                    }
                }
            }
            for &(fd, i) in &self.f1_divs {
                if fd.d > v {
                    continue;
                }
                let (q, r) = fd.div_rem(v);
                if r == 0 && q <= self.max_f1 && self.f1_bloom.might_contain(q) {
                    if let Some(j) = self.f1_map.get(q) {
                        return Some(FwdExpr::F3Tree {
                            f1_a: i,
                            op: Op::Mul,
                            f1_b: j,
                        });
                    }
                }
            }
        }
        None
    }

    /// Emit `FwdExpr` into `dst` (using `tmp` only for `F3Tree`).
    /// Returns the register actually holding the result (for F0(r), emits 0 ops and returns `r`).
    pub fn emit_fwd(&self, expr: FwdExpr, dst: u8, tmp: u8, out: &mut Vec<Inst>) -> u8 {
        match expr {
            FwdExpr::F0(r) => r,
            FwdExpr::F1(idx) => {
                let e = self.f1[idx as usize];
                out.push(Inst(e.op, e.ra, e.rb, dst));
                dst
            }
            FwdExpr::F2(idx) => {
                let e = self.f2[idx as usize];
                let p = self.f1[e.f1_idx as usize];
                out.push(Inst(p.op, p.ra, p.rb, dst));
                if e.rc == 255 {
                    out.push(Inst(e.op, dst, dst, dst));
                } else if e.rc_first {
                    out.push(Inst(e.op, e.rc, dst, dst));
                } else {
                    out.push(Inst(e.op, dst, e.rc, dst));
                }
                dst
            }
            FwdExpr::F3Chain {
                f2_idx,
                op,
                rc,
                rc_first,
            } => {
                self.emit_fwd(FwdExpr::F2(f2_idx), dst, tmp, out);
                if rc == 255 {
                    out.push(Inst(op, dst, dst, dst));
                } else if rc_first {
                    out.push(Inst(op, rc, dst, dst));
                } else {
                    out.push(Inst(op, dst, rc, dst));
                }
                dst
            }
            FwdExpr::F3Tree { f1_a, op, f1_b } => {
                let ra = self.emit_fwd(FwdExpr::F1(f1_a), dst, tmp, out);
                let rb = self.emit_fwd(FwdExpr::F1(f1_b), tmp, dst, out);
                out.push(Inst(op, ra, rb, dst));
                dst
            }
        }
    }

    pub fn emit_plan(&self, plan: &TargetPlan, out: &mut Vec<Inst>) {
        match plan {
            TargetPlan::Fwd(e) => {
                self.emit_fwd(*e, SC0, SC1, out);
            }
            TargetPlan::Combine { a, op, b } => {
                let ra = self.emit_fwd(*a, SC0, SC1, out);
                let rb = self.emit_fwd(*b, SC1, SC2, out);
                out.push(Inst(*op, ra, rb, SC0));
            }
            TargetPlan::MulAdd { q, d, r, div_by } => {
                let rq = self.emit_fwd(*q, SC0, SC1, out);
                let rd = self.emit_fwd(*d, SC1, SC2, out);
                out.push(Inst(Op::Mul, rq, rd, SC0));
                if let Some((re, is_sub)) = r {
                    let rr = self.emit_fwd(*re, SC1, SC2, out);
                    out.push(Inst(if *is_sub { Op::Sub } else { Op::Add }, SC0, rr, SC0));
                }
                if let Some(m) = div_by {
                    out.push(Inst(Op::Div, SC0, *m, SC0));
                }
            }
            TargetPlan::Chain { start, steps } => {
                let mut acc = self.emit_fwd(*start, SC0, SC1, out);
                for &st in steps {
                    match st {
                        BackStep::OpBank { op, reg, reg_first } => {
                            if reg_first {
                                out.push(Inst(op, reg, acc, SC0));
                            } else {
                                out.push(Inst(op, acc, reg, SC0));
                            }
                            acc = SC0;
                        }
                        BackStep::Double => {
                            out.push(Inst(Op::Add, acc, acc, SC0));
                            acc = SC0;
                        }
                        BackStep::Square => {
                            out.push(Inst(Op::Mul, acc, acc, SC0));
                            acc = SC0;
                        }
                        BackStep::OpF1 {
                            op,
                            f1_idx,
                            f1_first,
                        } => {
                            let rf = self.emit_fwd(FwdExpr::F1(f1_idx), SC1, SC2, out);
                            if f1_first {
                                out.push(Inst(op, rf, acc, SC0));
                            } else {
                                out.push(Inst(op, acc, rf, SC0));
                            }
                            acc = SC0;
                        }
                        BackStep::MulBankAddBank { mul_r, add_r, sub } => {
                            out.push(Inst(Op::Mul, acc, mul_r, SC0));
                            out.push(Inst(if sub { Op::Sub } else { Op::Add }, SC0, add_r, SC0));
                            acc = SC0;
                        }
                        BackStep::MulBankDivBank { mul_r, div_r } => {
                            out.push(Inst(Op::Mul, acc, mul_r, SC0));
                            out.push(Inst(Op::Div, SC0, div_r, SC0));
                            acc = SC0;
                        }
                        BackStep::MulBankAddF1 { mul_r, f1_idx, sub } => {
                            let rf = self.emit_fwd(FwdExpr::F1(f1_idx), SC1, SC2, out);
                            out.push(Inst(Op::Mul, acc, mul_r, SC0));
                            out.push(Inst(if sub { Op::Sub } else { Op::Add }, SC0, rf, SC0));
                            acc = SC0;
                        }
                        BackStep::MulF1AddBank { f1_idx, add_r, sub } => {
                            let rf = self.emit_fwd(FwdExpr::F1(f1_idx), SC1, SC2, out);
                            out.push(Inst(Op::Mul, acc, rf, SC0));
                            out.push(Inst(if sub { Op::Sub } else { Op::Add }, SC0, add_r, SC0));
                            acc = SC0;
                        }
                        BackStep::MulF1AddF1 {
                            f1_mul,
                            f1_add,
                            sub,
                        } => {
                            let rm = self.emit_fwd(FwdExpr::F1(f1_mul), SC1, SC2, out);
                            out.push(Inst(Op::Mul, acc, rm, SC0));
                            let ra = self.emit_fwd(FwdExpr::F1(f1_add), SC1, SC2, out);
                            out.push(Inst(if sub { Op::Sub } else { Op::Add }, SC0, ra, SC0));
                            acc = SC0;
                        }
                    }
                }
            }
        }
    }

    /// Solve a single target `t` using the full MITM + Barrett MulAdd + Backward Beam pipeline!
    /// Returns best plan with cost < `cost_cap` (or None if not found under `cost_cap`).
    pub fn solve_target(
        &self,
        t: u64,
        cost_cap: usize,
        f2_scan_divs: &[(FastDiv, u32)],
        beam_width: usize,
        allow_mul_add_f2: bool,
    ) -> Option<TargetPlan> {
        let mut best: Option<TargetPlan> = None;
        let mut best_cost = cost_cap;

        // 1. Direct <= 3 ops
        if let Some(e) = self.lookup_le3(t, best_cost > 3) {
            if e.cost() < best_cost {
                best_cost = e.cost();
                best = Some(TargetPlan::Fwd(e));
                if best_cost <= 3 {
                    return best;
                }
            }
        }

        let limit = self.bank.limit;

        // 2. Exact 4-op check: F2 op F1
        if best_cost > 4 {
            for (i, pe) in self.f1.iter().enumerate() {
                let pv = pe.val;
                let f1e = FwdExpr::F1(i as u32);
                if t > pv {
                    if let Some(fe) = self.lookup_le2(t - pv) {
                        let c = fe.cost() + 2;
                        if c < best_cost {
                            best_cost = c;
                            best = Some(TargetPlan::Combine {
                                a: fe,
                                op: Op::Add,
                                b: f1e,
                            });
                            if best_cost <= 4 {
                                return best;
                            }
                        }
                    }
                }
                if t <= limit - pv {
                    if let Some(fe) = self.lookup_le2(t + pv) {
                        let c = fe.cost() + 2;
                        if c < best_cost {
                            best_cost = c;
                            best = Some(TargetPlan::Combine {
                                a: fe,
                                op: Op::Sub,
                                b: f1e,
                            });
                            if best_cost <= 4 {
                                return best;
                            }
                        }
                    }
                }
                if pv > t {
                    if let Some(fe) = self.lookup_le2(pv - t) {
                        let c = fe.cost() + 2;
                        if c < best_cost {
                            best_cost = c;
                            best = Some(TargetPlan::Combine {
                                a: f1e,
                                op: Op::Sub,
                                b: fe,
                            });
                            if best_cost <= 4 {
                                return best;
                            }
                        }
                    }
                }
                if pv > 1 && t.is_multiple_of(pv) {
                    if let Some(fe) = self.lookup_le2(t / pv) {
                        let c = fe.cost() + 2;
                        if c < best_cost {
                            best_cost = c;
                            best = Some(TargetPlan::Combine {
                                a: fe,
                                op: Op::Mul,
                                b: f1e,
                            });
                            if best_cost <= 4 {
                                return best;
                            }
                        }
                    }
                }
                if pv > 1 && pv <= limit / t {
                    if let Some(fe) = self.lookup_le2(t * pv) {
                        let c = fe.cost() + 2;
                        if c < best_cost {
                            best_cost = c;
                            best = Some(TargetPlan::Combine {
                                a: fe,
                                op: Op::Div,
                                b: f1e,
                            });
                            if best_cost <= 4 {
                                return best;
                            }
                        }
                    }
                }
            }
        }

        // 3. Fast Barrett MulAdd MITM Scan: T = Q * D +/- R (with optional / m)
        if best_cost > 4 && allow_mul_add_f2 {
            // Check raw T (div_by = None) plus T * m for small bank multipliers m
            self.scan_mul_add_f1(t, None, &mut best, &mut best_cost);
            if best_cost > 5 {
                self.scan_mul_add_f2(t, None, f2_scan_divs, &mut best, &mut best_cost);
            }
            // Exact division wrapper: try T * m for up to 4 smallest bank values m
            if best_cost > 6 {
                for &(mv, mr) in self.small_mults.iter().take(4) {
                    if mv <= limit / t {
                        let tm = t * mv;
                        self.scan_mul_add_f1(tm, Some(mr), &mut best, &mut best_cost);
                        if best_cost > 6 {
                            self.scan_mul_add_f2(
                                tm,
                                Some(mr),
                                f2_scan_divs,
                                &mut best,
                                &mut best_cost,
                            );
                        }
                    }
                }
            }
        }

        // 4. General Multi-Scale Backward Beam + F2/F3 MITM!
        if best_cost > 4 && beam_width > 0 {
            self.backward_beam_search(t, beam_width, &mut best, &mut best_cost);
        }

        best
    }

    fn scan_mul_add_f1(
        &self,
        t: u64,
        div_by: Option<u8>,
        best: &mut Option<TargetPlan>,
        best_cost: &mut usize,
    ) {
        let extra = usize::from(div_by.is_some());
        let limit = self.bank.limit;
        for &(fd, d_idx) in &self.f1_divs {
            if fd.d >= t {
                continue;
            }
            let (q0, r) = fd.div_rem(t);
            let d_expr = FwdExpr::F1(d_idx);
            if r == 0 {
                // Cost = 1 (d) + 1 (*) + extra + cost(q0)
                if 2 + extra < *best_cost {
                    let allow_f3 = 5 + extra < *best_cost;
                    let qe = if allow_f3 {
                        self.lookup_le3(q0, false)
                    } else {
                        self.lookup_le2(q0)
                    };
                    if let Some(q) = qe {
                        let c = q.cost() + 2 + extra;
                        if c < *best_cost {
                            *best_cost = c;
                            *best = Some(TargetPlan::MulAdd {
                                q,
                                d: d_expr,
                                r: None,
                                div_by,
                            });
                        }
                    }
                }
                continue;
            }
            // Check +r (q = q0)
            if let Some(re) = self.lookup_le2(r) {
                let base = 3 + re.cost() + extra; // d(1) + *(1) + +(1) + re + div
                if base < *best_cost {
                    let allow_f3 = base + 3 < *best_cost;
                    let qe = if allow_f3 {
                        self.lookup_le3(q0, false)
                    } else {
                        self.lookup_le2(q0)
                    };
                    if let Some(q) = qe {
                        let c = base + q.cost();
                        if c < *best_cost {
                            *best_cost = c;
                            *best = Some(TargetPlan::MulAdd {
                                q,
                                d: d_expr,
                                r: Some((re, false)),
                                div_by,
                            });
                        }
                    }
                }
            }
            // Check -r2 (q = q0 + 1, t + r2 <= limit)
            let r2 = fd.d - r;
            if t <= limit - r2 {
                if let Some(re) = self.lookup_le2(r2) {
                    let base = 3 + re.cost() + extra;
                    if base < *best_cost {
                        let q1 = q0 + 1;
                        let allow_f3 = base + 3 < *best_cost;
                        let qe = if allow_f3 {
                            self.lookup_le3(q1, false)
                        } else {
                            self.lookup_le2(q1)
                        };
                        if let Some(q) = qe {
                            let c = base + q.cost();
                            if c < *best_cost {
                                *best_cost = c;
                                *best = Some(TargetPlan::MulAdd {
                                    q,
                                    d: d_expr,
                                    r: Some((re, true)),
                                    div_by,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    fn scan_mul_add_f2(
        &self,
        t: u64,
        div_by: Option<u8>,
        f2_scan_divs: &[(FastDiv, u32)],
        best: &mut Option<TargetPlan>,
        best_cost: &mut usize,
    ) {
        let extra = usize::from(div_by.is_some());
        let limit = self.bank.limit;
        // Minimum possible cost with d in F2 (2 ops) + mul (1 op) + add (1 op) = 4 + extra
        if 4 + extra >= *best_cost {
            return;
        }
        // Max quotient reachable in F3 is roughly max_f2 * max_f0
        let max_q_f3 = (self.max_f2 as u128).saturating_mul(self.max_f0.max(2) as u128);
        let min_d = if max_q_f3 > 0 {
            ((t as u128) / max_q_f3).max(2) as u64
        } else {
            2
        };

        for &(fd, d_idx) in f2_scan_divs {
            if fd.d < min_d || fd.d >= t {
                continue;
            }
            let (q0, r) = fd.div_rem(t);
            let d_expr = FwdExpr::F2(d_idx);
            if r == 0 {
                let base = 3 + extra; // d(2) + *(1)
                if base < *best_cost {
                    let allow_f3 = base + 3 < *best_cost;
                    let qe = if allow_f3 {
                        self.lookup_le3(q0, false)
                    } else {
                        self.lookup_le2(q0)
                    };
                    if let Some(q) = qe {
                        let c = base + q.cost();
                        if c < *best_cost {
                            *best_cost = c;
                            *best = Some(TargetPlan::MulAdd {
                                q,
                                d: d_expr,
                                r: None,
                                div_by,
                            });
                        }
                    }
                }
                continue;
            }
            // Quick Bloom check for r in F0/F1/F2
            // Cost of MulAdd with d in F2 is 4 + extra + cost(r) + cost(q).
            // So we only check F2 for r if 4 + extra + 2 < *best_cost (i.e. *best_cost > 6 + extra)
            let check_r_f2 = 6 + extra < *best_cost;
            let re_pos = if r <= self.max_f0 && self.f0_map.contains(r) {
                self.f0_map.get(r).map(FwdExpr::F0)
            } else if r <= self.max_f1 && self.f1_bloom.might_contain(r) {
                self.f1_map.get(r).map(FwdExpr::F1)
            } else if check_r_f2 && r <= self.max_f2 && self.f2_bloom.might_contain(r) {
                self.f2_map.get(r).map(FwdExpr::F2)
            } else {
                None
            };
            if let Some(re) = re_pos {
                let base = 4 + re.cost() + extra;
                if base < *best_cost {
                    let allow_f3 = base + 3 < *best_cost;
                    let qe = if allow_f3 {
                        self.lookup_le3(q0, false)
                    } else if base + 2 < *best_cost {
                        self.lookup_le2(q0)
                    } else {
                        self.lookup_le1(q0)
                    };
                    if let Some(q) = qe {
                        let c = base + q.cost();
                        if c < *best_cost {
                            *best_cost = c;
                            *best = Some(TargetPlan::MulAdd {
                                q,
                                d: d_expr,
                                r: Some((re, false)),
                                div_by,
                            });
                        }
                    }
                }
            }

            let r2 = fd.d - r;
            if t <= limit - r2 {
                let check_r2_f2 = 6 + extra < *best_cost;
                let re_neg = if r2 <= self.max_f0 && self.f0_map.contains(r2) {
                    self.f0_map.get(r2).map(FwdExpr::F0)
                } else if r2 <= self.max_f1 && self.f1_bloom.might_contain(r2) {
                    self.f1_map.get(r2).map(FwdExpr::F1)
                } else if check_r2_f2 && r2 <= self.max_f2 && self.f2_bloom.might_contain(r2) {
                    self.f2_map.get(r2).map(FwdExpr::F2)
                } else {
                    None
                };
                if let Some(re) = re_neg {
                    let base = 4 + re.cost() + extra;
                    if base < *best_cost {
                        let q1 = q0 + 1;
                        let allow_f3 = base + 3 < *best_cost;
                        let qe = if allow_f3 {
                            self.lookup_le3(q1, false)
                        } else if base + 2 < *best_cost {
                            self.lookup_le2(q1)
                        } else {
                            self.lookup_le1(q1)
                        };
                        if let Some(q) = qe {
                            let c = base + q.cost();
                            if c < *best_cost {
                                *best_cost = c;
                                *best = Some(TargetPlan::MulAdd {
                                    q,
                                    d: d_expr,
                                    r: Some((re, true)),
                                    div_by,
                                });
                            }
                        }
                    }
                }
            }
        }
    }

    /// Multi-scale backward beam search from `t` meeting `F0 / F1 / F2 / F3`!
    fn backward_beam_search(
        &self,
        t: u64,
        beam_width: usize,
        best: &mut Option<TargetPlan>,
        best_cost: &mut usize,
    ) {
        #[derive(Clone)]
        struct BState {
            val: u64,
            /// Steps stored in reverse (backward order: last step applied to get T is steps[0])
            rev_steps: Vec<BackStep>,
        }

        let max_depth = (*best_cost).saturating_sub(1).min(9);
        if max_depth == 0 {
            return;
        }
        let mut layers: Vec<Vec<BState>> = vec![Vec::new(); max_depth + 1];
        layers[0].push(BState {
            val: t,
            rev_steps: Vec::new(),
        });
        let mut seen: HashMap<u64, usize> = HashMap::with_capacity(beam_width * 8);
        seen.insert(t, 0);

        let limit = self.bank.limit;

        for c in 0..=max_depth {
            if c >= *best_cost {
                break;
            }
            if layers[c].is_empty() {
                continue;
            }
            // Prune layer c to beam_width (keep smallest values + best bank-divisible values!)
            if layers[c].len() > beam_width {
                // Keep top 75% purely smallest values, plus top 25% best after 1-step bank divisibility
                layers[c].sort_unstable_by_key(|s| s.val);
                layers[c].dedup_by_key(|s| s.val);
                if layers[c].len() > beam_width {
                    let keep_small = (beam_width * 3) / 4;
                    let mut rest = layers[c].split_off(keep_small);
                    // Score rest by smallest quotient by any bank divisor
                    rest.sort_unstable_by_key(|s| {
                        let mut best_q = s.val;
                        for &(fd, _) in self.f0_divs.iter().take(24) {
                            if fd.d <= s.val && fd.rem(s.val) == 0 {
                                best_q = s.val / fd.d;
                                break;
                            }
                        }
                        best_q
                    });
                    rest.truncate(beam_width - keep_small);
                    layers[c].extend(rest);
                }
            }

            // 1. Check MITM meeting with F0 / F1 / F2 / F3!
            let states = std::mem::take(&mut layers[c]);
            for st in &states {
                let u = st.val;
                let max_fwd = (*best_cost).saturating_sub(c + 1);
                let hit = if max_fwd >= 3 {
                    self.lookup_le3(u, c <= 1 && max_fwd == 3)
                } else if max_fwd >= 2 {
                    self.lookup_le2(u)
                } else if max_fwd >= 1 {
                    self.lookup_le1(u)
                } else {
                    self.f0_map.get(u).map(FwdExpr::F0)
                };
                if let Some(fwd) = hit {
                    let tot = c + fwd.cost();
                    if tot < *best_cost {
                        *best_cost = tot;
                        let mut steps = st.rev_steps.clone();
                        steps.reverse();
                        *best = Some(TargetPlan::Chain { start: fwd, steps });
                    }
                }
            }

            if c + 1 >= *best_cost {
                break;
            }

            // 2. Expand each state in layer c!
            let expand_limit = if c == 0 {
                states.len()
            } else {
                states.len().min(beam_width)
            };
            for st in &states[..expand_limit] {
                let u = st.val;
                // Helper to push child state into layers[nc]
                let mut push_child = |nc: usize, nv: u64, step: BackStep| {
                    if nc > max_depth || nc >= *best_cost || nv == 0 || nv > limit {
                        return;
                    }
                    if let Some(&old_c) = seen.get(&nv) {
                        if old_c <= nc {
                            return;
                        }
                    }
                    seen.insert(nv, nc);
                    let mut rs = Vec::with_capacity(st.rev_steps.len() + 1);
                    rs.extend_from_slice(&st.rev_steps);
                    rs.push(step);
                    layers[nc].push(BState {
                        val: nv,
                        rev_steps: rs,
                    });
                };

                // --- +1 OP TRANSITIONS ---
                // Exact division by bank element (forward: * reg)
                for &(fd, r) in &self.f0_divs {
                    if fd.d > u {
                        continue;
                    }
                    let (q, rem) = fd.div_rem(u);
                    if rem == 0 {
                        push_child(
                            c + 1,
                            q,
                            BackStep::OpBank {
                                op: Op::Mul,
                                reg: r,
                                reg_first: false,
                            },
                        );
                    }
                }
                // Even -> Double (x + x)
                if u % 2 == 0 {
                    push_child(c + 1, u / 2, BackStep::Double);
                }
                // Square -> x * x
                let sq = u.isqrt();
                if sq * sq == u && sq > 1 {
                    push_child(c + 1, sq, BackStep::Square);
                }
                // Exact forward division (u * m, for small bank m) — only at shallow layers
                if c <= 2 {
                    for &(mv, mr) in self.small_mults.iter().take(6) {
                        if mv <= limit / u {
                            // Also check immediately if u*m is divisible by a LARGER bank value (+2 op!)
                            let um = u * mv;
                            for &(fd, r) in &self.f0_divs {
                                if fd.d <= mv {
                                    break;
                                }
                                let (q, rem) = fd.div_rem(um);
                                if rem == 0 && q < u {
                                    push_child(
                                        c + 2,
                                        q,
                                        BackStep::MulBankDivBank {
                                            mul_r: r,
                                            div_r: mr,
                                        },
                                    );
                                }
                            }
                        }
                    }
                }
                // Close subtraction/addition with large bank elements (only if it shrinks u meaningfully!)
                for (r, &rv) in self.bank.vals.iter().enumerate() {
                    if u > rv && (u - rv) * 2 < u {
                        push_child(
                            c + 1,
                            u - rv,
                            BackStep::OpBank {
                                op: Op::Add,
                                reg: r as u8,
                                reg_first: false,
                            },
                        );
                    } else if rv > u && (rv - u) * 2 < u {
                        push_child(
                            c + 1,
                            rv - u,
                            BackStep::OpBank {
                                op: Op::Sub,
                                reg: r as u8,
                                reg_first: true,
                            },
                        );
                    }
                }

                // --- +2 OP TRANSITIONS ---
                if c + 2 < *best_cost && c + 2 <= max_depth {
                    // (u +/- bank[j]) / bank[i] via precomputed mod_f0!
                    for (di, &(fd, ri)) in self.f0_divs.iter().enumerate() {
                        let d = fd.d;
                        let r = fd.rem(u);
                        let m0 = &self.mod_f0[di];
                        // u - bank[j] divisible by d => bank[j] % d == r
                        let pos = m0.partition_point(|&(mr, _)| mr < r);
                        let mut k = pos;
                        while k < m0.len() && m0[k].0 == r {
                            let rj = m0[k].1;
                            let vj = self.bank.vals[rj as usize];
                            if u > vj {
                                let q = (u - vj) / d;
                                if q < u {
                                    push_child(
                                        c + 2,
                                        q,
                                        BackStep::MulBankAddBank {
                                            mul_r: ri,
                                            add_r: rj,
                                            sub: false,
                                        },
                                    );
                                }
                            }
                            k += 1;
                        }
                        // u + bank[j] divisible by d => bank[j] % d == (d - r) % d
                        let target_r = if r == 0 { 0 } else { d - r };
                        let pos2 = m0.partition_point(|&(mr, _)| mr < target_r);
                        let mut k2 = pos2;
                        while k2 < m0.len() && m0[k2].0 == target_r {
                            let rj = m0[k2].1;
                            let vj = self.bank.vals[rj as usize];
                            if u <= limit - vj {
                                let q = (u + vj) / d;
                                if q < u {
                                    push_child(
                                        c + 2,
                                        q,
                                        BackStep::MulBankAddBank {
                                            mul_r: ri,
                                            add_r: rj,
                                            sub: true,
                                        },
                                    );
                                }
                            }
                            k2 += 1;
                        }
                    }

                    // Exact division by F1 element: u / p (2 ops: p = f1, acc = q * p)
                    if c <= 2 {
                        for &(fd, p_idx) in &self.f1_divs {
                            if fd.d >= u {
                                continue;
                            }
                            let (q, rem) = fd.div_rem(u);
                            if rem == 0 {
                                push_child(
                                    c + 2,
                                    q,
                                    BackStep::OpF1 {
                                        op: Op::Mul,
                                        f1_idx: p_idx,
                                        f1_first: false,
                                    },
                                );
                            }
                        }
                    }
                }

                // --- +3 OP TRANSITIONS: (u +/- p) / bank[i] via mod_f1! ---
                if c + 3 < *best_cost && c + 3 <= max_depth {
                    for (di, &(fd, ri)) in self.f0_divs.iter().enumerate() {
                        let m1 = &self.mod_f1[di];
                        if m1.is_empty() {
                            continue;
                        }
                        let d = fd.d;
                        let r = fd.rem(u);
                        // u - p divisible by d => p % d == r
                        let pos = m1.partition_point(|&(mr, _)| mr < r);
                        let mut k = pos;
                        let mut added = 0;
                        while k < m1.len() && m1[k].0 == r && added < 3 {
                            let f1_idx = m1[k].1;
                            let pv = self.f1[f1_idx as usize].val;
                            if u > pv {
                                let q = (u - pv) / d;
                                if q < u {
                                    push_child(
                                        c + 3,
                                        q,
                                        BackStep::MulBankAddF1 {
                                            mul_r: ri,
                                            f1_idx,
                                            sub: false,
                                        },
                                    );
                                    added += 1;
                                }
                            }
                            k += 1;
                        }
                        // u + p divisible by d => p % d == (d - r) % d
                        let target_r = if r == 0 { 0 } else { d - r };
                        let pos2 = m1.partition_point(|&(mr, _)| mr < target_r);
                        let mut k2 = pos2;
                        let mut added2 = 0;
                        while k2 < m1.len() && m1[k2].0 == target_r && added2 < 3 {
                            let f1_idx = m1[k2].1;
                            let pv = self.f1[f1_idx as usize].val;
                            if u <= limit - pv {
                                let q = (u + pv) / d;
                                if q < u {
                                    push_child(
                                        c + 3,
                                        q,
                                        BackStep::MulBankAddF1 {
                                            mul_r: ri,
                                            f1_idx,
                                            sub: true,
                                        },
                                    );
                                    added2 += 1;
                                }
                            }
                            k2 += 1;
                        }
                    }

                    // (u +/- bank[j]) / p for large p in F1 (only for top layers)
                    if c <= 1 {
                        for &(fd, p_idx) in &self.f1_divs {
                            if fd.d < 256 || fd.d >= u {
                                continue;
                            }
                            let (q0, r) = fd.div_rem(u);
                            if r != 0 && r <= self.max_f0 {
                                if let Some(rj) = self.f0_map.get(r) {
                                    push_child(
                                        c + 3,
                                        q0,
                                        BackStep::MulF1AddBank {
                                            f1_idx: p_idx,
                                            add_r: rj,
                                            sub: false,
                                        },
                                    );
                                }
                            }
                            let r2 = fd.d - r;
                            if r != 0 && r2 <= self.max_f0 && u <= limit - r2 {
                                if let Some(rj) = self.f0_map.get(r2) {
                                    push_child(
                                        c + 3,
                                        q0 + 1,
                                        BackStep::MulF1AddBank {
                                            f1_idx: p_idx,
                                            add_r: rj,
                                            sub: true,
                                        },
                                    );
                                }
                            }
                        }
                    }
                }

                // --- +4 OP TRANSITIONS: (u +/- p2) / p1 for top states in c <= 1 ---
                if c <= 1 && c + 4 < *best_cost && c + 4 <= max_depth {
                    for &(fd, p1_idx) in &self.f1_divs {
                        if fd.d < 4096 || fd.d >= u {
                            continue;
                        }
                        let (q0, r) = fd.div_rem(u);
                        if r != 0 && r <= self.max_f1 && self.f1_bloom.might_contain(r) {
                            if let Some(p2_idx) = self.f1_map.get(r) {
                                push_child(
                                    c + 4,
                                    q0,
                                    BackStep::MulF1AddF1 {
                                        f1_mul: p1_idx,
                                        f1_add: p2_idx,
                                        sub: false,
                                    },
                                );
                            }
                        }
                        let r2 = fd.d - r;
                        if r != 0
                            && r2 <= self.max_f1
                            && u <= limit - r2
                            && self.f1_bloom.might_contain(r2)
                        {
                            if let Some(p2_idx) = self.f1_map.get(r2) {
                                push_child(
                                    c + 4,
                                    q0 + 1,
                                    BackStep::MulF1AddF1 {
                                        f1_mul: p1_idx,
                                        f1_add: p2_idx,
                                        sub: true,
                                    },
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    /// Select top F2 divisors around the ideal scale for `T = Q * D +/- R`!
    pub fn build_f2_scan_divs(&self, targets: &[u64], max_count: usize) -> Vec<(FastDiv, u32)> {
        if targets.is_empty() || self.f2.is_empty() {
            return Vec::new();
        }
        let t_med = targets[targets.len() / 2];
        let t_max = *targets.iter().max().unwrap();
        let ideal = (t_med as f64).sqrt().max(64.0);
        let lo = (ideal / 120.0).max(64.0) as u64;
        let hi = ((t_max as f64).sqrt() * 80.0).min(t_max as f64) as u64;

        let mut cands: Vec<(u64, u32)> = self
            .f2
            .iter()
            .enumerate()
            .filter_map(|(i, e)| {
                if e.val >= lo && e.val <= hi {
                    Some((e.val, i as u32))
                } else {
                    None
                }
            })
            .collect();

        if cands.len() > max_count {
            // Prioritize values closest to log(ideal) and odd/coprime-ish!
            let log_ideal = ideal.ln();
            cands.select_nth_unstable_by_key(max_count, |&(v, _)| {
                let dl = ((v as f64).ln() - log_ideal).abs();
                let even_pen = if v % 2 == 0 { 15 } else { 0 } + if v % 3 == 0 { 10 } else { 0 };
                ((dl * 100.0) as u32) + even_pen
            });
            cands.truncate(max_count);
        }
        cands
            .into_iter()
            .map(|(v, i)| (FastDiv::new(v), i))
            .collect()
    }
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[derive(Clone, Copy, Debug)]
pub enum BankArchetype {
    SqrtFactor,      // Cluster around T^(1/4) for massive F2 near sqrt(T)
    CoprimeGeo,      // Log-uniform coprime ladder up to sqrt(T)
    DenseMidDivisor, // Dense divisors in [100..25_000] for backward beam
    HybridMulti,     // Balanced small + mid + T^(1/4) + large
    CompactSmall,    // Smaller bank (24-30 regs) for smaller puzzles
}

/// Build a legal Bank of size `target_size` (<= MAX_BANK) in `target_size - starts` ops!
pub fn construct_bank(
    p: &Puzzle,
    archetype: BankArchetype,
    target_size: usize,
    seed: u64,
) -> Bank {
    let limit = p.value_limit;
    let target_size = target_size.min(MAX_BANK).max(p.starting_values.len());
    let mut vals = p.starting_values.clone();
    let mut setup = Vec::new();
    let mut present: FastU64Map<u8> = FastU64Map::with_capacity(64);
    for (i, &v) in vals.iter().enumerate() {
        present.insert_if_absent(v, i as u8);
    }

    let t_max = *p.targets.iter().max().unwrap_or(&1000);
    let t_med = p.targets[p.targets.len() / 2];

    // Step 1: Ensure `1` is present if room (super useful for +/-1 perturbations and bootstrap!)
    if !present.contains(1) && vals.len() < target_size {
        let dst = vals.len() as u8;
        setup.push(Inst(Op::Div, 0, 0, dst));
        vals.push(1);
        present.insert_if_absent(1, dst);
    }

    // Build desired target scale schedule for remaining bank slots
    let rem_slots = target_size.saturating_sub(vals.len());
    let mut goals: Vec<f64> = Vec::with_capacity(rem_slots);
    let sqrt_t = (t_med as f64).sqrt().max(16.0);
    let fourth_t = (t_med as f64).powf(0.25).max(4.0);

    match archetype {
        BankArchetype::SqrtFactor => {
            // 20% small [2..150], 60% around fourth_t [0.25*fourth_t .. 3.5*fourth_t], 20% around sqrt_t
            for k in 0..rem_slots {
                let frac = (k as f64 + 0.5) / rem_slots.max(1) as f64;
                let g = if frac < 0.18 {
                    2.0 * (80.0f64).powf(frac / 0.18)
                } else if frac < 0.78 {
                    let u = (frac - 0.18) / 0.60;
                    (fourth_t * 0.25) * (16.0f64).powf(u)
                } else {
                    let u = (frac - 0.78) / 0.22;
                    (sqrt_t * 0.2) * (12.0f64).powf(u)
                };
                goals.push(g.clamp(2.0, (limit / 2).max(2) as f64));
            }
        }
        BankArchetype::CoprimeGeo => {
            let hi = sqrt_t.min(300_000.0).max(64.0);
            for k in 0..rem_slots {
                let frac = (k as f64 + 0.5) / rem_slots.max(1) as f64;
                let g = 2.0 * (hi / 2.0).powf(frac);
                goals.push(g.clamp(2.0, (limit / 2).max(2) as f64));
            }
        }
        BankArchetype::DenseMidDivisor => {
            let hi = (t_max as f64).powf(0.28).clamp(500.0, 40_000.0);
            for k in 0..rem_slots {
                let frac = (k as f64 + 0.5) / rem_slots.max(1) as f64;
                let g = if frac < 0.25 {
                    2.0 * (120.0f64).powf(frac / 0.25)
                } else {
                    let u = (frac - 0.25) / 0.75;
                    120.0 * (hi / 120.0).powf(u)
                };
                goals.push(g.clamp(2.0, (limit / 2).max(2) as f64));
            }
        }
        BankArchetype::HybridMulti => {
            let hi = sqrt_t.min(5_000_000.0).max(128.0);
            for k in 0..rem_slots {
                let frac = (k as f64 + 0.5) / rem_slots.max(1) as f64;
                let g = if frac < 0.20 {
                    2.0 * (60.0f64).powf(frac / 0.20)
                } else if frac < 0.60 {
                    let u = (frac - 0.20) / 0.40;
                    60.0 * (fourth_t * 2.0 / 60.0).max(4.0).powf(u)
                } else {
                    let u = (frac - 0.60) / 0.40;
                    (fourth_t * 2.0).max(240.0) * (hi / (fourth_t * 2.0).max(240.0)).max(2.0).powf(u)
                };
                goals.push(g.clamp(2.0, (limit / 2).max(2) as f64));
            }
        }
        BankArchetype::CompactSmall => {
            let hi = sqrt_t.min(50_000.0).max(32.0);
            for k in 0..rem_slots {
                let frac = (k as f64 + 0.5) / rem_slots.max(1) as f64;
                let g = 2.0 * (hi / 2.0).powf(frac);
                goals.push(g.clamp(2.0, (limit / 2).max(2) as f64));
            }
        }
    }

    // Greedily fill each slot with the best 1-op extension matching its scale goal & maximizing coprimality!
    for (slot_idx, &goal) in goals.iter().enumerate() {
        let log_goal = goal.ln();
        let n = vals.len();
        let mut best_cand: Option<(f64, u64, Inst)> = None;
        let dst = n as u8;

        let mut consider = |op: Op, i: usize, j: usize, va: u64, vb: u64| {
            let Some(v) = evaluate(op, va, vb, limit) else {
                return;
            };
            if present.contains(v) {
                return;
            }
            let dl = ((v as f64).ln() - log_goal).abs();
            // Coprimality & oddness bonus (huge impact on F2 size and CRT divisibility!)
            let mut pen = dl * 10.0;
            if v > 4 {
                if v % 2 == 0 {
                    pen += 0.45;
                }
                if v % 3 == 0 {
                    pen += 0.30;
                }
                if v % 5 == 0 {
                    pen += 0.15;
                }
            }
            // Check GCD overlap against existing bank values of similar scale
            let mut shared = 0u32;
            for &ex in &vals {
                if ex > 1 && v > 1 {
                    let g = gcd(v, ex);
                    if g > 1 {
                        shared += 1;
                        if g == ex || g == v {
                            pen += 0.35;
                        }
                    }
                }
            }
            pen += (shared as f64) * 0.08;
            // Small deterministic seed jitter so restarts explore diverse coprime banks
            let jitter = ((mix64(v ^ seed ^ (slot_idx as u64)) & 0xFFFF) as f64) / 65536.0 * 0.55;
            let score = pen + jitter;
            if best_cand.is_none_or(|(bs, _, _)| score < bs) {
                best_cand = Some((score, v, Inst(op, i as u8, j as u8, dst)));
            }
        };

        for i in 0..n {
            let va = vals[i];
            for j in i..n {
                let vb = vals[j];
                consider(Op::Add, i, j, va, vb);
                consider(Op::Mul, i, j, va, vb);
                if va > vb {
                    consider(Op::Sub, i, j, va, vb);
                    if va.is_multiple_of(vb) {
                        consider(Op::Div, i, j, va, vb);
                    }
                } else if vb > va {
                    consider(Op::Sub, j, i, vb, va);
                    if vb.is_multiple_of(va) {
                        consider(Op::Div, j, i, vb, va);
                    }
                }
            }
        }

        if let Some((_, v, inst)) = best_cand {
            setup.push(inst);
            vals.push(v);
            present.insert_if_absent(v, dst);
        } else {
            break;
        }
    }

    Bank { vals, setup, limit }
}

/// Evaluate a bank on all missing targets, with optional Greedy Bank Promotion + Phased Bank Refresh!
pub fn solve_with_bank(
    p: &Puzzle,
    base_bank: Bank,
    f2_scan_cap: usize,
    beam_width: usize,
    do_promote: bool,
    do_phased_refresh: bool,
    seed: u64,
) -> Option<Program> {
    let mut bank = base_bank;
    let missing: Vec<u64> = p
        .targets
        .iter()
        .copied()
        .filter(|t| !p.starting_values.contains(t))
        .collect();
    if missing.is_empty() {
        return Some(Vec::new());
    }

    // Optional Greedy Bank Promotion: if bank has room (< MAX_BANK), solve quickly,
    // find the most-used F1 subexpressions across targets, and promote top ones into bank!
    if do_promote && bank.vals.len() + 2 <= MAX_BANK {
        let idx = BankIndex::build(bank.clone(), true);
        let f2_divs = idx.build_f2_scan_divs(&missing, f2_scan_cap / 2);
        let mut f1_freq: HashMap<u32, usize> = HashMap::new();
        for &t in &missing {
            if let Some(plan) = idx.solve_target(t, 12, &f2_divs, beam_width / 2, true) {
                tally_f1_usage(&plan, &idx, &mut f1_freq);
            }
        }
        let mut ranked: Vec<(usize, u32)> = f1_freq
            .into_iter()
            .filter(|&(_, cnt)| cnt >= 2)
            .map(|(f1_idx, cnt)| (cnt, f1_idx))
            .collect();
        ranked.sort_unstable_by(|a, b| b.cmp(a));

        let slots_avail = MAX_BANK - bank.vals.len();
        for (_, f1_idx) in ranked.into_iter().take(slots_avail.min(6)) {
            let e = idx.f1[f1_idx as usize];
            if !bank.vals.contains(&e.val) {
                let dst = bank.vals.len() as u8;
                bank.setup.push(Inst(e.op, e.ra, e.rb, dst));
                bank.vals.push(e.val);
            }
        }
    }

    // Full solve with final bank
    let idx = BankIndex::build(bank.clone(), true);
    let f2_divs = idx.build_f2_scan_divs(&missing, f2_scan_cap);
    let mut plans: Vec<(u64, Option<TargetPlan>)> = Vec::with_capacity(missing.len());

    // Check which targets are ALREADY covered by bank setup!
    let mut bank_covered: FastU64Map<u8> = FastU64Map::with_capacity(128);
    for &v in &p.starting_values {
        bank_covered.insert(v, 1);
    }
    for &v in &bank.vals {
        bank_covered.insert(v, 1);
    }

    for &t in &missing {
        if bank_covered.contains(t) {
            plans.push((t, None)); // Already emitted during bank setup!
            continue;
        }
        let plan = idx.solve_target(t, 15, &f2_divs, beam_width, true)?;
        plans.push((t, Some(plan)));
    }

    // Assemble base program (without refresh)
    let mut best_prog = bank.setup.clone();
    for (_, plan_opt) in &plans {
        if let Some(plan) = plan_opt {
            idx.emit_plan(plan, &mut best_prog);
        }
    }
    if verify(p, &best_prog, Coverage::InitialAndWrites).is_err() {
        return None;
    }

    // Optional Phased Bank Refresh (Eviction Mid-Program!):
    // Emit all cheap targets first, then mutate a few bank registers in place (+k ops)
    // to crush the remaining hardest targets!
    if do_phased_refresh && missing.len() >= 10 && bank.vals.len() >= 20 {
        // Compute cost distribution of remaining targets
        let mut active: Vec<(u64, TargetPlan)> = plans
            .into_iter()
            .filter_map(|(t, po)| po.map(|pl| (t, pl)))
            .collect();
        if active.len() >= 6 {
            active.sort_unstable_by_key(|(_, pl)| pl.cost());
            let mut phased_prog = bank.setup.clone();
            let mut cur_bank = bank.clone();
            let mut cur_idx = idx;

            for phase in 0..3usize {
                if active.len() < 4 {
                    break;
                }
                let max_c = active.last().unwrap().1.cost();
                let min_c = active.first().unwrap().1.cost();
                if max_c <= 5 || max_c == min_c && max_c <= 6 {
                    break;
                }
                // Threshold: emit all targets with cost < max_c (or <= max_c - 1)
                let split_cost = if max_c >= 8 { max_c - 1 } else { min_c };
                let mut hard = Vec::new();
                for (t, pl) in active {
                    if pl.cost() <= split_cost {
                        cur_idx.emit_plan(&pl, &mut phased_prog);
                    } else {
                        hard.push((t, pl));
                    }
                }
                if hard.len() < 3 {
                    for (_, pl) in hard {
                        cur_idx.emit_plan(&pl, &mut phased_prog);
                    }
                    active = Vec::new();
                    break;
                }

                let old_hard_cost: usize = hard.iter().map(|(_, pl)| pl.cost()).sum();
                let hard_targets: Vec<u64> = hard.iter().map(|&(t, _)| t).collect();

                // Try mutating k = 2 or 4 bank registers (preferring least-used slots in `hard`)
                let mut best_mut: Option<(usize, Vec<Inst>, Bank, BankIndex, Vec<(u64, TargetPlan)>)> =
                    None;

                for trial in 0..3usize {
                    let k_mut = if trial == 0 { 2 } else if trial == 1 { 4 } else { 3 };
                    let mut cand_bank = cur_bank.clone();
                    let mut mut_insts = Vec::with_capacity(k_mut);
                    let mut h_seed = mix64(seed ^ ((phase as u64 + 1) * 0x9e3779b9) ^ (trial as u64 * 0x517cc1b7));

                    // Pick k_mut registers to overwrite (avoiding r0..r3 small seeds)
                    let start_slot = 4.min(cand_bank.vals.len().saturating_sub(1));
                    let mut chosen_slots = Vec::with_capacity(k_mut);
                    for m in 0..k_mut {
                        h_seed = mix64(h_seed.wrapping_add(m as u64 + 1));
                        let slot = start_slot + (h_seed as usize) % (cand_bank.vals.len() - start_slot);
                        if !chosen_slots.contains(&slot) {
                            chosen_slots.push(slot);
                        }
                    }

                    let mut ok = true;
                    for &slot in &chosen_slots {
                        let old_v = cand_bank.vals[slot];
                        let log_target = (old_v.max(4) as f64).ln();
                        let mut best_v: Option<(f64, u64, Inst)> = None;
                        let b = cand_bank.vals.len();
                        for a in 0..b {
                            if a == slot {
                                continue;
                            }
                            for c_idx in a..b {
                                if c_idx == slot {
                                    continue;
                                }
                                let (va, vb) = (cand_bank.vals[a], cand_bank.vals[c_idx]);
                                for (op, ia, ib) in [
                                    (Op::Add, a, c_idx),
                                    (Op::Mul, a, c_idx),
                                    (Op::Sub, a, c_idx),
                                    (Op::Sub, c_idx, a),
                                ] {
                                    if let Some(v) = evaluate(op, cand_bank.vals[ia], cand_bank.vals[ib], cand_bank.limit) {
                                        if !cand_bank.vals.contains(&v) {
                                            let dl = ((v as f64).ln() - log_target).abs();
                                            let odd_pen = if v % 2 == 0 { 0.4 } else { 0.0 };
                                            let jit = ((mix64(v ^ h_seed) & 0xFFFF) as f64) / 65536.0 * 0.9;
                                            let sc = dl * 8.0 + odd_pen + jit;
                                            if best_v.is_none_or(|(bs, _, _)| sc < bs) {
                                                best_v = Some((sc, v, Inst(op, ia as u8, ib as u8, slot as u8)));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if let Some((_, nv, inst)) = best_v {
                            cand_bank.vals[slot] = nv;
                            mut_insts.push(inst);
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if !ok || mut_insts.is_empty() {
                        continue;
                    }

                    let cand_idx = BankIndex::build(cand_bank.clone(), true);
                    let cand_f2_divs = cand_idx.build_f2_scan_divs(&hard_targets, f2_scan_cap / 2);
                    let mut new_hard = Vec::with_capacity(hard.len());
                    let mut new_cost = mut_insts.len();
                    let mut all_ok = true;
                    for &(t, ref old_pl) in &hard {
                        if cand_bank.vals.contains(&t) {
                            // Hit directly during bank mutation!
                            continue;
                        }
                        if let Some(pl) = cand_idx.solve_target(
                            t,
                            old_pl.cost() + 1,
                            &cand_f2_divs,
                            beam_width / 2,
                            true,
                        ) {
                            new_cost += pl.cost();
                            new_hard.push((t, pl));
                        } else {
                            all_ok = false;
                            break;
                        }
                        if new_cost >= old_hard_cost {
                            all_ok = false;
                            break;
                        }
                    }
                    if all_ok && new_cost < old_hard_cost {
                        if best_mut.is_none_or(|(bc, _, _, _, _)| new_cost < bc) {
                            best_mut = Some((new_cost, mut_insts, cand_bank, cand_idx, new_hard));
                        }
                    }
                }

                if let Some((_, mut_insts, new_bank, new_idx, mut new_hard)) = best_mut {
                    phased_prog.extend(mut_insts);
                    cur_bank = new_bank;
                    cur_idx = new_idx;
                    new_hard.sort_unstable_by_key(|(_, pl)| pl.cost());
                    active = new_hard;
                } else {
                    for (_, pl) in hard {
                        cur_idx.emit_plan(&pl, &mut phased_prog);
                    }
                    active = Vec::new();
                    break;
                }
            }
            for (_, pl) in active {
                cur_idx.emit_plan(&pl, &mut phased_prog);
            }
            if phased_prog.len() < best_prog.len()
                && verify(p, &phased_prog, Coverage::InitialAndWrites).is_ok()
            {
                best_prog = phased_prog;
            }
        }
    }

    Some(best_prog)
}

fn tally_f1_usage(plan: &TargetPlan, idx: &BankIndex, freq: &mut HashMap<u32, usize>) {
    let mut add_fwd = |e: FwdExpr| match e {
        FwdExpr::F0(_) => {}
        FwdExpr::F1(i) => *freq.entry(i).or_default() += 1,
        FwdExpr::F2(i) => *freq.entry(idx.f2[i as usize].f1_idx).or_default() += 1,
        FwdExpr::F3Chain { f2_idx, .. } => {
            *freq.entry(idx.f2[f2_idx as usize].f1_idx).or_default() += 1
        }
        FwdExpr::F3Tree { f1_a, f1_b, .. } => {
            *freq.entry(f1_a).or_default() += 1;
            *freq.entry(f1_b).or_default() += 1;
        }
    };
    match plan {
        TargetPlan::Fwd(e) => add_fwd(*e),
        TargetPlan::Combine { a, b, .. } => {
            add_fwd(*a);
            add_fwd(*b);
        }
        TargetPlan::MulAdd { q, d, r, .. } => {
            add_fwd(*q);
            add_fwd(*d);
            if let Some((re, _)) = r {
                add_fwd(*re);
            }
        }
        TargetPlan::Chain { start, steps } => {
            add_fwd(*start);
            for &st in steps {
                match st {
                    BackStep::OpF1 { f1_idx, .. }
                    | BackStep::MulBankAddF1 { f1_idx, .. }
                    | BackStep::MulF1AddBank { f1_idx, .. } => {
                        *freq.entry(f1_idx).or_default() += 1;
                    }
                    BackStep::MulF1AddF1 { f1_mul, f1_add, .. } => {
                        *freq.entry(f1_mul).or_default() += 1;
                        *freq.entry(f1_add).or_default() += 1;
                    }
                    _ => {}
                }
            }
        }
    }
}

/// Run a multi-archetype portfolio of 45-register Shared-Bank + Backward Beam + MITM solves on `p`.
pub fn solve_puzzle_bank_mitm(p: &Puzzle, intensity: usize, seed: u64) -> Option<Program> {
    let nt = p.targets.len();
    let max_bits = p.targets.iter().copied().max().unwrap_or(1).ilog2() + 1;

    // Choose bank sizes well-suited to target count and bit width
    let big_b = if nt >= 24 && max_bits >= 36 {
        44
    } else if nt >= 16 && max_bits >= 28 {
        38
    } else if nt >= 8 {
        28
    } else {
        20
    };
    let med_b = (big_b.saturating_sub(8)).max(p.starting_values.len() + 6).min(MAX_BANK);

    let configs: Vec<(BankArchetype, usize, u64)> = if intensity == 0 {
        vec![
            (BankArchetype::SqrtFactor, big_b, seed ^ 1),
            (BankArchetype::HybridMulti, big_b, seed ^ 2),
        ]
    } else if intensity == 1 {
        vec![
            (BankArchetype::SqrtFactor, big_b, seed ^ 11),
            (BankArchetype::HybridMulti, big_b, seed ^ 22),
            (BankArchetype::DenseMidDivisor, big_b, seed ^ 33),
            (BankArchetype::CoprimeGeo, med_b, seed ^ 44),
        ]
    } else {
        vec![
            (BankArchetype::SqrtFactor, big_b, seed ^ 101),
            (BankArchetype::SqrtFactor, big_b, seed ^ 202),
            (BankArchetype::HybridMulti, big_b, seed ^ 303),
            (BankArchetype::DenseMidDivisor, big_b, seed ^ 404),
            (BankArchetype::CoprimeGeo, big_b, seed ^ 505),
            (BankArchetype::CompactSmall, med_b, seed ^ 606),
        ]
    };

    let f2_cap = if intensity >= 2 {
        160_000
    } else if intensity == 1 {
        90_000
    } else {
        50_000
    };
    let beam_w = if intensity >= 2 {
        220
    } else if intensity == 1 {
        140
    } else {
        80
    };

    let mut best: Option<Program> = None;
    for (arch, bsize, s) in configs {
        let core_size = if bsize >= 34 { bsize - 5 } else { bsize };
        let bank = construct_bank(p, arch, core_size, s);
        if let Some(prog) = solve_with_bank(
            p,
            bank,
            f2_cap,
            beam_w,
            bsize >= 34,
            intensity >= 1,
            s,
        ) {
            if best.as_ref().is_none_or(|b| prog.len() < b.len()) {
                best = Some(prog);
            }
        }
    }
    best
}
