//! 44-Register Shared-Bank + Two-Pointer f2_sorted Approximation + Fast Barrett MITM
//! + Backward Beam-Dictionary + Multi-Term Residual Decomposition + Phased Bank Refresh.

use crate::dag::{FastBloom, FastDiv, FastU64Map, mix64};
use referee::{Coverage, Inst, Op, Program, Puzzle, evaluate, verify};
use std::collections::HashMap;

pub const MAX_BANK: usize = 44; // r0..r43 = 44 bank regs, r44..r47 = 4 scratch regs!
const SC0: u8 = 44;
const SC1: u8 = 45;
const SC2: u8 = 46;
const SC3: u8 = 47;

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
    pub rc: u8,        // 255 => self-op (f1 op f1)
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
    /// 4 ops: ((f2 * bank[mul_r]) +/- bank[add_r]) (uses ONLY 1 scratch reg!)
    F4MulBankAddBank {
        f2_idx: u32,
        mul_r: u8,
        add_r: u8,
        sub: bool,
    },
    /// 4 ops: f2 op f1 (uses 2 scratch regs!)
    F4F2OpF1 {
        f2_idx: u32,
        op: Op,
        f1_idx: u32,
        f1_first: bool,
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
            FwdExpr::F4MulBankAddBank { .. } | FwdExpr::F4F2OpF1 { .. } => 4,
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
        r: Option<(FwdExpr, bool)>,
        div_by: Option<u8>,
    },
    /// T = ((q1 * d1) +/- (q2 * d2 +/- r2)) [/ bank[div_by]] — uses 4 scratch regs SC0..SC3!
    TwoTermMulAdd {
        q1: FwdExpr,
        d1: FwdExpr,
        q2: FwdExpr,
        d2: FwdExpr,
        r2: Option<(FwdExpr, bool)>,
        sub_second: bool,
        div_by: Option<u8>,
    },
    /// Forward chain from `start` applying `steps` in forward order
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
            TargetPlan::TwoTermMulAdd {
                q1,
                d1,
                q2,
                d2,
                r2,
                div_by,
                ..
            } => {
                q1.cost()
                    + d1.cost()
                    + 1
                    + q2.cost()
                    + d2.cost()
                    + 1
                    + r2.map_or(0, |(re, _)| re.cost() + 1)
                    + 1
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
    pub f1_sorted: Vec<(u64, u32)>,
    pub f2: Vec<F2Entry>,
    pub f2_map: FastU64Map<u32>,
    pub f2_bloom: FastBloom,
    pub f2_sorted: Vec<(u64, u32)>,
    pub mod_f0: Vec<Vec<(u64, u8)>>,
    pub mod_f1: Vec<Vec<(u64, u32)>>,
    pub max_f0: u64,
    pub max_f1: u64,
    pub max_f2: u64,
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
                if v <= 32 {
                    small_mults.push((v, i as u8));
                }
            }
        }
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
        let mut f1_sorted = Vec::with_capacity(f1.len());
        for (idx, e) in f1.iter().enumerate() {
            f1_bloom.insert(e.val);
            f1_sorted.push((e.val, idx as u32));
            if e.val >= 2 {
                f1_divs.push((FastDiv::new(e.val), idx as u32));
            }
        }
        f1_sorted.sort_unstable_by_key(|&(v, _)| v);

        // Build F2
        let est_f2 = (f1.len() * b * 3).min(500_000);
        let mut f2 = Vec::with_capacity(est_f2);
        let mut f2_map = FastU64Map::with_capacity(est_f2);
        let mut max_f2 = 0u64;

        for (p_idx, pe) in f1.iter().enumerate() {
            let pv = pe.val;
            let pidx = p_idx as u32;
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
        let mut f2_sorted = Vec::with_capacity(f2.len());
        for (idx, e) in f2.iter().enumerate() {
            f2_bloom.insert(e.val);
            f2_sorted.push((e.val, idx as u32));
        }
        f2_sorted.sort_unstable_by_key(|&(v, _)| v);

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
            f1_sorted,
            f2,
            f2_map,
            f2_bloom,
            f2_sorted,
            mod_f0,
            mod_f1,
            max_f0,
            max_f1,
            max_f2,
            small_mults,
        }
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

    #[inline(always)]
    pub fn lookup_le2(&self, v: u64) -> Option<FwdExpr> {
        if let Some(e) = self.lookup_le1(v) {
            return Some(e);
        }
        if v <= self.max_f2 && self.f2_bloom.might_contain(v) {
            if let Some(i) = self.f2_map.get(v) {
                return Some(FwdExpr::F2(i));
            }
        }
        None
    }

    #[inline]
    pub fn lookup_le3(&self, v: u64, check_f1_tree: bool) -> Option<FwdExpr> {
        if let Some(e) = self.lookup_le2(v) {
            return Some(e);
        }
        let limit = self.bank.limit;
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
        for (c, &cv) in self.bank.vals.iter().enumerate() {
            let rc = c as u8;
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
        if check_f1_tree {
            if v <= self.max_f1.saturating_mul(2) {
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

    /// Ultra-fast 4-op probe for residuals: checks `v = (f2 * bank[ri]) +/- bank[rj]` via `mod_f0` (~200 ns!)
    /// and optionally `v = f2 op f1` (~15 us!).
    pub fn lookup_f4_fast(&self, v: u64, check_f2_op_f1: bool) -> Option<FwdExpr> {
        let limit = self.bank.limit;
        for (di, &(fd, ri)) in self.f0_divs.iter().enumerate() {
            let d = fd.d;
            let r = fd.rem(v);
            let m0 = &self.mod_f0[di];
            // v - bank[rj] divisible by d
            let pos = m0.partition_point(|&(mr, _)| mr < r);
            let mut k = pos;
            while k < m0.len() && m0[k].0 == r {
                let rj = m0[k].1;
                let vj = self.bank.vals[rj as usize];
                if v > vj {
                    let q = (v - vj) / d;
                    if q <= self.max_f2 && self.f2_bloom.might_contain(q) {
                        if let Some(f2_idx) = self.f2_map.get(q) {
                            return Some(FwdExpr::F4MulBankAddBank {
                                f2_idx,
                                mul_r: ri,
                                add_r: rj,
                                sub: false,
                            });
                        }
                    }
                }
                k += 1;
            }
            // v + bank[rj] divisible by d
            let tr = if r == 0 { 0 } else { d - r };
            let pos2 = m0.partition_point(|&(mr, _)| mr < tr);
            let mut k2 = pos2;
            while k2 < m0.len() && m0[k2].0 == tr {
                let rj = m0[k2].1;
                let vj = self.bank.vals[rj as usize];
                if v <= limit - vj {
                    let q = (v + vj) / d;
                    if q <= self.max_f2 && self.f2_bloom.might_contain(q) {
                        if let Some(f2_idx) = self.f2_map.get(q) {
                            return Some(FwdExpr::F4MulBankAddBank {
                                f2_idx,
                                mul_r: ri,
                                add_r: rj,
                                sub: true,
                            });
                        }
                    }
                }
                k2 += 1;
            }
        }
        if check_f2_op_f1 {
            for (i, pe) in self.f1.iter().enumerate() {
                let pv = pe.val;
                if v > pv {
                    let x = v - pv;
                    if x <= self.max_f2 && self.f2_bloom.might_contain(x) {
                        if let Some(f2_idx) = self.f2_map.get(x) {
                            return Some(FwdExpr::F4F2OpF1 {
                                f2_idx,
                                op: Op::Add,
                                f1_idx: i as u32,
                                f1_first: false,
                            });
                        }
                    }
                }
                if v <= limit - pv {
                    let x = v + pv;
                    if x <= self.max_f2 && self.f2_bloom.might_contain(x) {
                        if let Some(f2_idx) = self.f2_map.get(x) {
                            return Some(FwdExpr::F4F2OpF1 {
                                f2_idx,
                                op: Op::Sub,
                                f1_idx: i as u32,
                                f1_first: false,
                            });
                        }
                    }
                }
                if pv > 1 && v.is_multiple_of(pv) {
                    let x = v / pv;
                    if x <= self.max_f2 && self.f2_bloom.might_contain(x) {
                        if let Some(f2_idx) = self.f2_map.get(x) {
                            return Some(FwdExpr::F4F2OpF1 {
                                f2_idx,
                                op: Op::Mul,
                                f1_idx: i as u32,
                                f1_first: false,
                            });
                        }
                    }
                }
            }
        }
        None
    }

    /// Emit `FwdExpr` into `dst` (using `tmp` at most for F3Tree / F4F2OpF1).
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
            FwdExpr::F4MulBankAddBank {
                f2_idx,
                mul_r,
                add_r,
                sub,
            } => {
                self.emit_fwd(FwdExpr::F2(f2_idx), dst, tmp, out);
                out.push(Inst(Op::Mul, dst, mul_r, dst));
                out.push(Inst(if sub { Op::Sub } else { Op::Add }, dst, add_r, dst));
                dst
            }
            FwdExpr::F4F2OpF1 {
                f2_idx,
                op,
                f1_idx,
                f1_first,
            } => {
                self.emit_fwd(FwdExpr::F2(f2_idx), dst, tmp, out);
                let rf = self.emit_fwd(FwdExpr::F1(f1_idx), tmp, dst, out);
                if f1_first {
                    out.push(Inst(op, rf, dst, dst));
                } else {
                    out.push(Inst(op, dst, rf, dst));
                }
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
            TargetPlan::TwoTermMulAdd {
                q1,
                d1,
                q2,
                d2,
                r2,
                sub_second,
                div_by,
            } => {
                // Term 1 -> SC0
                let rq1 = self.emit_fwd(*q1, SC0, SC1, out);
                let rd1 = self.emit_fwd(*d1, SC1, SC2, out);
                out.push(Inst(Op::Mul, rq1, rd1, SC0));
                // Term 2 -> SC1 (uses SC1, SC2, SC3 — NEVER touches SC0!)
                let rq2 = self.emit_fwd(*q2, SC1, SC2, out);
                let rd2 = self.emit_fwd(*d2, SC2, SC3, out);
                out.push(Inst(Op::Mul, rq2, rd2, SC1));
                if let Some((re2, is_sub2)) = r2 {
                    let rr2 = self.emit_fwd(*re2, SC2, SC3, out);
                    out.push(Inst(if *is_sub2 { Op::Sub } else { Op::Add }, SC1, rr2, SC1));
                }
                out.push(Inst(if *sub_second { Op::Sub } else { Op::Add }, SC0, SC1, SC0));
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

        // 2. Exact 4-op check: F2 op F1 or F4MulBankAddBank
        if best_cost > 4 {
            if let Some(e4) = self.lookup_f4_fast(t, true) {
                return Some(TargetPlan::Fwd(e4));
            }
        }

        // 2b. Exact 5-op check: F2 +/- F2 (two-pointer on f2_sorted, ~0.2ms, 41 bits of entropy!)
        if best_cost > 5 {
            if let Some(p5) = self.lookup_f2_add_sub_f2(t) {
                best_cost = 5;
                best = Some(p5);
            }
        }

        // 3. Two-Pointer f2_sorted Approximation + Barrett MulAdd MITM Scan!
        if best_cost > 4 && allow_mul_add_f2 {
            self.scan_two_pointer_approx(t, None, &mut best, &mut best_cost);
            if best_cost > 4 {
                self.scan_mul_add_f1(t, None, &mut best, &mut best_cost);
            }
            if best_cost > 6 && !f2_scan_divs.is_empty() {
                self.scan_mul_add_f2(t, None, f2_scan_divs, &mut best, &mut best_cost);
            }
            // Exact division wrapper: try T * m for up to 4 smallest bank multipliers!
            if best_cost > 6 {
                for &(mv, mr) in self.small_mults.iter().take(4) {
                    if mv <= limit / t {
                        let tm = t * mv;
                        self.scan_two_pointer_approx(tm, Some(mr), &mut best, &mut best_cost);
                        if best_cost > 6 {
                            self.scan_mul_add_f1(tm, Some(mr), &mut best, &mut best_cost);
                        }
                    }
                }
            }
        }

        // 4. General Multi-Scale Backward Beam + F2/F3/F4 MITM!
        if best_cost > 4 && beam_width > 0 {
            self.backward_beam_search(t, beam_width, &mut best, &mut best_cost);
        }

        best
    }

    /// Ultra-fast Two-Pointer & Binary-Search approximation over `f2_sorted`:
    /// Finds `T = Q * B +/- R` across:
    ///   (A) B in F0, Q in F2 (3 + 1 + cost(R))
    ///   (B) B in F1, Q in F2 (4 + 1 + cost(R))
    ///   (C) B in F2, Q in F2 (5 + 1 + cost(R))
    /// Plus probes `R in F3 / F4` AND 2-term `R = Q2 * B2 +/- R2` on the top smallest residuals!
    fn scan_two_pointer_approx(
        &self,
        t: u64,
        div_by: Option<u8>,
        best: &mut Option<TargetPlan>,
        best_cost: &mut usize,
    ) {
        if self.f2_sorted.is_empty() {
            return;
        }
        let extra = usize::from(div_by.is_some());
        let limit = self.bank.limit;
        let f2s = &self.f2_sorted;
        let n2 = f2s.len();
        let t128 = t as u128;
        let lim128 = limit as u128;

        let mut top_f0_res: Vec<(u64, FwdExpr, FwdExpr, bool)> = Vec::with_capacity(64);
        let mut top_f1_res: Vec<(u64, FwdExpr, FwdExpr, bool)> = Vec::with_capacity(64);
        let mut top_f2_res: Vec<(u64, FwdExpr, FwdExpr, bool)> = Vec::with_capacity(64);

        // (A) B in F0, Q in F2
        if 3 + extra < *best_cost {
            for (bi, &bv) in self.bank.vals.iter().enumerate() {
                if bv < 2 || bv >= t {
                    continue;
                }
                let q_est = t / bv;
                let pos = f2s.partition_point(|&(v, _)| v < q_est);
                let lo = pos.saturating_sub(4);
                let hi = (pos + 5).min(n2);
                let d_expr = FwdExpr::F0(bi as u8);
                for k in lo..hi {
                    let (qv, q_idx) = f2s[k];
                    let prod = (qv as u128) * (bv as u128);
                    if prod > lim128 {
                        break;
                    }
                    let q_expr = FwdExpr::F2(q_idx);
                    if prod == t128 {
                        let c = 3 + extra;
                        if c < *best_cost {
                            *best_cost = c;
                            *best = Some(TargetPlan::MulAdd {
                                q: q_expr,
                                d: d_expr,
                                r: None,
                                div_by,
                            });
                        }
                        continue;
                    }
                    let (r, is_sub) = if prod < t128 {
                        ((t128 - prod) as u64, false)
                    } else {
                        ((prod - t128) as u64, true)
                    };
                    if let Some(re) = self.lookup_le2(r) {
                        let c = 4 + extra + re.cost();
                        if c < *best_cost {
                            *best_cost = c;
                            *best = Some(TargetPlan::MulAdd {
                                q: q_expr,
                                d: d_expr,
                                r: Some((re, is_sub)),
                                div_by,
                            });
                        }
                    } else if 7 + extra < *best_cost {
                        top_f0_res.push((r, q_expr, d_expr, is_sub));
                    }
                }
            }
        }

        // (B) B in F1, Q in F2 via O(|F1| + |F2|) two-pointer!
        if 4 + extra < *best_cost && !self.f1_sorted.is_empty() {
            let mut j = n2 - 1;
            let mut max_kept_r = u64::MAX;
            for &(bv, b_idx) in &self.f1_sorted {
                if bv < 2 || bv >= t {
                    continue;
                }
                let bv128 = bv as u128;
                while j > 0 && (f2s[j].0 as u128) * bv128 > t128 {
                    j -= 1;
                }
                let d_expr = FwdExpr::F1(b_idx);
                for k in [j, j + 1] {
                    if k >= n2 {
                        continue;
                    }
                    let (qv, q_idx) = f2s[k];
                    let prod = (qv as u128) * bv128;
                    if prod > lim128 {
                        continue;
                    }
                    let q_expr = FwdExpr::F2(q_idx);
                    if prod == t128 {
                        let c = 4 + extra;
                        if c < *best_cost {
                            *best_cost = c;
                            *best = Some(TargetPlan::MulAdd {
                                q: q_expr,
                                d: d_expr,
                                r: None,
                                div_by,
                            });
                        }
                        continue;
                    }
                    let (r, is_sub) = if prod < t128 {
                        ((t128 - prod) as u64, false)
                    } else {
                        ((prod - t128) as u64, true)
                    };
                    if let Some(re) = self.lookup_le2(r) {
                        let c = 5 + extra + re.cost();
                        if c < *best_cost {
                            *best_cost = c;
                            *best = Some(TargetPlan::MulAdd {
                                q: q_expr,
                                d: d_expr,
                                r: Some((re, is_sub)),
                                div_by,
                            });
                        }
                    } else if 8 + extra < *best_cost && r < max_kept_r {
                        top_f1_res.push((r, q_expr, d_expr, is_sub));
                        if top_f1_res.len() >= 128 {
                            top_f1_res.select_nth_unstable_by_key(48, |x| x.0);
                            top_f1_res.truncate(48);
                            max_kept_r = top_f1_res.iter().map(|x| x.0).max().unwrap_or(u64::MAX);
                        }
                    }
                }
            }
        }

        // (C) B in F2, Q in F2 via O(|F2|) two-pointer!
        if 5 + extra < *best_cost && n2 >= 2 {
            let max_v = f2s[n2 - 1].0 as u128;
            let min_a = (t128 / max_v.max(1)).max(2) as u64;
            let sqrt_t = t.isqrt();
            let start_i = f2s.partition_point(|&(v, _)| v < min_a);
            let mut j = n2 - 1;
            let mut max_kept_r = u64::MAX;

            for i in start_i..n2 {
                let (av, a_idx) = f2s[i];
                if av > sqrt_t {
                    break;
                }
                let av128 = av as u128;
                while j > i && (f2s[j].0 as u128) * av128 > t128 {
                    j -= 1;
                }
                let check_f2_r = 8 + extra < *best_cost;
                let a_expr = FwdExpr::F2(a_idx);
                for k in [j, j + 1] {
                    if k >= n2 || k < i {
                        continue;
                    }
                    let (bv, b_idx) = f2s[k];
                    let prod = av128 * (bv as u128);
                    if prod > lim128 {
                        continue;
                    }
                    let b_expr = FwdExpr::F2(b_idx);
                    if prod == t128 {
                        let c = 5 + extra;
                        if c < *best_cost {
                            *best_cost = c;
                            *best = Some(TargetPlan::MulAdd {
                                q: a_expr,
                                d: b_expr,
                                r: None,
                                div_by,
                            });
                        }
                        continue;
                    }
                    let (r, is_sub) = if prod < t128 {
                        ((t128 - prod) as u64, false)
                    } else {
                        ((prod - t128) as u64, true)
                    };
                    let re_opt = if r <= self.max_f0 && self.f0_map.contains(r) {
                        self.f0_map.get(r).map(FwdExpr::F0)
                    } else if r <= self.max_f1 && self.f1_bloom.might_contain(r) {
                        self.f1_map.get(r).map(FwdExpr::F1)
                    } else if check_f2_r && r <= self.max_f2 && self.f2_bloom.might_contain(r) {
                        self.f2_map.get(r).map(FwdExpr::F2)
                    } else {
                        None
                    };
                    if let Some(re) = re_opt {
                        let c = 6 + extra + re.cost();
                        if c < *best_cost {
                            *best_cost = c;
                            *best = Some(TargetPlan::MulAdd {
                                q: a_expr,
                                d: b_expr,
                                r: Some((re, is_sub)),
                                div_by,
                            });
                        }
                    } else if 9 + extra < *best_cost && r < max_kept_r {
                        top_f2_res.push((r, a_expr, b_expr, is_sub));
                        if top_f2_res.len() >= 128 {
                            top_f2_res.select_nth_unstable_by_key(48, |x| x.0);
                            top_f2_res.truncate(48);
                            max_kept_r = top_f2_res.iter().map(|x| x.0).max().unwrap_or(u64::MAX);
                        }
                    }
                }
            }
        }

        // Probe F3, F4, and 2nd-stage Q2*B2 +/- R2 on top smallest residuals!
        // Tier A (base 3 + extra, +1 for +/- R => F3 gives 7+extra, F4 gives 8+extra, TwoTerm gives 7..9+extra!)
        if 7 + extra < *best_cost && !top_f0_res.is_empty() {
            top_f0_res.sort_unstable_by_key(|x| x.0);
            for (r, q1, d1, sub1) in top_f0_res.into_iter().take(48) {
                if 7 + extra >= *best_cost {
                    break;
                }
                if let Some(re) = self.lookup_le3(r, false) {
                    let c = 4 + extra + re.cost();
                    if c < *best_cost {
                        *best_cost = c;
                        *best = Some(TargetPlan::MulAdd {
                            q: q1,
                            d: d1,
                            r: Some((re, sub1)),
                            div_by,
                        });
                    }
                } else if 8 + extra < *best_cost {
                    if let Some(re4) = self.lookup_f4_fast(r, false) {
                        let c = 4 + extra + re4.cost();
                        if c < *best_cost {
                            *best_cost = c;
                            *best = Some(TargetPlan::MulAdd {
                                q: q1,
                                d: d1,
                                r: Some((re4, sub1)),
                                div_by,
                            });
                        }
                    } else if 8 + extra < *best_cost {
                        // Try 2nd-stage B2 in F0, Q2 in F2 for r: Q2*B2 +/- R2 (R2 in F0/F1)!
                        self.try_second_term_f0(r, q1, d1, sub1, div_by, 4 + extra, best, best_cost);
                    }
                }
            }
        }

        // Tier B (base 4 + extra, +1 for +/- R => F3 gives 8+extra, F4 gives 9+extra!)
        if 8 + extra < *best_cost && !top_f1_res.is_empty() {
            top_f1_res.sort_unstable_by_key(|x| x.0);
            for (r, q1, d1, sub1) in top_f1_res.into_iter().take(48) {
                if 8 + extra >= *best_cost {
                    break;
                }
                if let Some(re) = self.lookup_le3(r, false) {
                    let c = 5 + extra + re.cost();
                    if c < *best_cost {
                        *best_cost = c;
                        *best = Some(TargetPlan::MulAdd {
                            q: q1,
                            d: d1,
                            r: Some((re, sub1)),
                            div_by,
                        });
                    }
                } else if 9 + extra < *best_cost {
                    if let Some(re4) = self.lookup_f4_fast(r, false) {
                        let c = 5 + extra + re4.cost();
                        if c < *best_cost {
                            *best_cost = c;
                            *best = Some(TargetPlan::MulAdd {
                                q: q1,
                                d: d1,
                                r: Some((re4, sub1)),
                                div_by,
                            });
                        }
                    } else {
                        self.try_second_term_f0(r, q1, d1, sub1, div_by, 5 + extra, best, best_cost);
                    }
                }
            }
        }

        // Tier C (base 5 + extra, +1 for +/- R => F3 gives 9+extra!)
        if 9 + extra < *best_cost && !top_f2_res.is_empty() {
            top_f2_res.sort_unstable_by_key(|x| x.0);
            for (r, q1, d1, sub1) in top_f2_res.into_iter().take(48) {
                if 9 + extra >= *best_cost {
                    break;
                }
                if let Some(re) = self.lookup_le3(r, false) {
                    let c = 6 + extra + re.cost();
                    if c < *best_cost {
                        *best_cost = c;
                        *best = Some(TargetPlan::MulAdd {
                            q: q1,
                            d: d1,
                            r: Some((re, sub1)),
                            div_by,
                        });
                    }
                } else if 10 + extra < *best_cost {
                    if let Some(re4) = self.lookup_f4_fast(r, false) {
                        let c = 6 + extra + re4.cost();
                        if c < *best_cost {
                            *best_cost = c;
                            *best = Some(TargetPlan::MulAdd {
                                q: q1,
                                d: d1,
                                r: Some((re4, sub1)),
                                div_by,
                            });
                        }
                    }
                }
            }
        }
    }

    fn try_second_term_f0(
        &self,
        r: u64,
        q1: FwdExpr,
        d1: FwdExpr,
        sub1: bool,
        div_by: Option<u8>,
        base_plus_combine: usize, // cost of term1 + +/- + div_by
        best: &mut Option<TargetPlan>,
        best_cost: &mut usize,
    ) {
        if base_plus_combine + 3 >= *best_cost {
            return;
        }
        let f2s = &self.f2_sorted;
        let n2 = f2s.len();
        let r128 = r as u128;
        let lim128 = self.bank.limit as u128;
        for (bi, &bv) in self.bank.vals.iter().enumerate() {
            if bv < 2 || bv >= r {
                continue;
            }
            let q_est = r / bv;
            let pos = f2s.partition_point(|&(v, _)| v < q_est);
            let lo = pos.saturating_sub(2);
            let hi = (pos + 3).min(n2);
            let d2 = FwdExpr::F0(bi as u8);
            for k in lo..hi {
                let (qv, q_idx) = f2s[k];
                let prod = (qv as u128) * (bv as u128);
                if prod > lim128 {
                    break;
                }
                let q2 = FwdExpr::F2(q_idx);
                if prod == r128 {
                    let c = base_plus_combine + 3;
                    if c < *best_cost {
                        *best_cost = c;
                        *best = Some(TargetPlan::TwoTermMulAdd {
                            q1,
                            d1,
                            q2,
                            d2,
                            r2: None,
                            sub_second: sub1,
                            div_by,
                        });
                    }
                    continue;
                }
                let (rem2, sub2) = if prod < r128 {
                    ((r128 - prod) as u64, false)
                } else {
                    ((prod - r128) as u64, true)
                };
                if let Some(re2) = self.lookup_le1(rem2) {
                    let c = base_plus_combine + 4 + re2.cost();
                    if c < *best_cost {
                        *best_cost = c;
                        *best = Some(TargetPlan::TwoTermMulAdd {
                            q1,
                            d1,
                            q2,
                            d2,
                            r2: Some((re2, sub2)),
                            sub_second: sub1,
                            div_by,
                        });
                    }
                }
            }
        }
    }

    /// Exact 5-op MITM: `v = F2_a + F2_b` or `F2_a - F2_b` via O(|F2|) two-pointer on `f2_sorted`!
    pub fn lookup_f2_add_sub_f2(&self, v: u64) -> Option<TargetPlan> {
        let f2s = &self.f2_sorted;
        let n = f2s.len();
        if n < 2 {
            return None;
        }
        // Check a + b = v (only if v <= 2 * max_f2)
        if v <= self.max_f2.saturating_mul(2) {
            let mut lo = 0usize;
            let mut hi = f2s.partition_point(|&(x, _)| x < v).min(n - 1);
            while lo <= hi {
                let s = f2s[lo].0.saturating_add(f2s[hi].0);
                if s == v {
                    return Some(TargetPlan::Combine {
                        a: FwdExpr::F2(f2s[lo].1),
                        op: Op::Add,
                        b: FwdExpr::F2(f2s[hi].1),
                    });
                } else if s < v {
                    lo += 1;
                } else {
                    if hi == 0 {
                        break;
                    }
                    hi -= 1;
                }
            }
        }
        // Check a - b = v => a = v + b (only if v < max_f2)
        if v < self.max_f2 {
            let mut j = f2s.partition_point(|&(x, _)| x <= v);
            let mut i = 0usize;
            while j < n {
                let target_b = f2s[j].0 - v;
                while i < j && f2s[i].0 < target_b {
                    i += 1;
                }
                if i < j && f2s[i].0 == target_b {
                    return Some(TargetPlan::Combine {
                        a: FwdExpr::F2(f2s[j].1),
                        op: Op::Sub,
                        b: FwdExpr::F2(f2s[i].1),
                    });
                }
                j += 1;
            }
        }
        None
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
                if 2 + extra < *best_cost {
                    let allow_f3 = 5 + extra < *best_cost;
                    let qe = if allow_f3 {
                        self.lookup_le3(q0, false)
                    } else {
                        self.lookup_le2(q0)
                    }
                    .or_else(|| {
                        if 6 + extra < *best_cost {
                            self.lookup_f4_fast(q0, true)
                        } else {
                            None
                        }
                    });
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
            if let Some(re) = self.lookup_le2(r) {
                let base = 3 + re.cost() + extra;
                if base < *best_cost {
                    let allow_f3 = base + 3 < *best_cost;
                    let qe = if allow_f3 {
                        self.lookup_le3(q0, false)
                    } else {
                        self.lookup_le2(q0)
                    }
                    .or_else(|| {
                        if re.cost() == 0 && base + 4 < *best_cost {
                            self.lookup_f4_fast(q0, true)
                        } else {
                            None
                        }
                    });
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
                if let Some(re) = self.lookup_le2(r2) {
                    let base = 3 + re.cost() + extra;
                    if base < *best_cost {
                        let q1 = q0 + 1;
                        let allow_f3 = base + 3 < *best_cost;
                        let qe = if allow_f3 {
                            self.lookup_le3(q1, false)
                        } else {
                            self.lookup_le2(q1)
                        }
                        .or_else(|| {
                            if re.cost() == 0 && base + 4 < *best_cost {
                                self.lookup_f4_fast(q1, true)
                            } else {
                                None
                            }
                        });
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
        if 4 + extra >= *best_cost {
            return;
        }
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
                let base = 3 + extra;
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

    fn backward_beam_search(
        &self,
        t: u64,
        beam_width: usize,
        best: &mut Option<TargetPlan>,
        best_cost: &mut usize,
    ) {
        #[derive(Clone, Copy)]
        struct BState {
            val: u64,
            rev_steps: [BackStep; 8],
            len: u8,
        }

        let max_depth = (*best_cost).saturating_sub(1).min(8);
        if max_depth == 0 {
            return;
        }
        let mut layers: Vec<Vec<BState>> = (0..=max_depth)
            .map(|_| Vec::with_capacity(beam_width * 4))
            .collect();
        layers[0].push(BState {
            val: t,
            rev_steps: [BackStep::Double; 8],
            len: 0,
        });
        let mut seen: FastU64Map<u8> = FastU64Map::with_capacity(beam_width * 12);
        seen.insert(t, 1); // store depth + 1 (so 0 = unseen)

        let limit = self.bank.limit;

        for c in 0..=max_depth {
            if c >= *best_cost {
                break;
            }
            if layers[c].is_empty() {
                continue;
            }
            if layers[c].len() > beam_width {
                layers[c].sort_unstable_by_key(|s| s.val);
                layers[c].dedup_by_key(|s| s.val);
                if layers[c].len() > beam_width {
                    // Structural Value Heuristic: log2(eff) - trailing_zeros - smooth_bonus!
                    let keep_small = (beam_width * 2) / 3;
                    let mut rest = layers[c].split_off(keep_small);
                    rest.sort_unstable_by_key(|s| {
                        let v = s.val;
                        let mut eff = v;
                        for &(fd, _) in self.f0_divs.iter().take(18) {
                            if fd.d <= v && fd.rem(v) == 0 {
                                eff = v / fd.d;
                                break;
                            }
                        }
                        let tz = v.trailing_zeros().min(12) as i64;
                        let bits = (eff.ilog2() as i64) * 16;
                        let sm_bonus = i64::from(v % 3 == 0) * 6 + i64::from(v % 5 == 0) * 5;
                        (bits - tz * 4 - sm_bonus, eff)
                    });
                    rest.truncate(beam_width - keep_small);
                    layers[c].extend(rest);
                }
            }

            let states = std::mem::take(&mut layers[c]);
            for (si, st) in states.iter().enumerate() {
                let u = st.val;
                let max_fwd = (*best_cost).saturating_sub(c + 1);
                let check_f1_tree = si < 6 && u <= self.max_f1.saturating_mul(self.max_f1).min(limit);
                let hit = if max_fwd >= 3 {
                    self.lookup_le3(u, check_f1_tree)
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
                        let mut steps: Vec<BackStep> = st.rev_steps[..st.len as usize].to_vec();
                        steps.reverse();
                        *best = Some(TargetPlan::Chain { start: fwd, steps });
                    }
                } else if max_fwd >= 4 && si < 24 {
                    if let Some(e4) = self.lookup_f4_fast(u, c <= 3 && si < 16) {
                        let tot = c + 4;
                        if tot < *best_cost {
                            *best_cost = tot;
                            let mut steps: Vec<BackStep> = st.rev_steps[..st.len as usize].to_vec();
                            steps.reverse();
                            *best = Some(TargetPlan::Chain { start: e4, steps });
                        }
                    }
                }
            }

            if c + 1 >= *best_cost {
                break;
            }

            for (si, st) in states.iter().enumerate() {
                if st.len >= 8 {
                    continue;
                }
                let u = st.val;
                let mut push_child = |nc: usize, nv: u64, step: BackStep| {
                    if nc > max_depth || nc >= *best_cost || nv == 0 || nv > limit {
                        return;
                    }
                    let nc1 = (nc + 1) as u8;
                    if let Some(old_c1) = seen.get(nv) {
                        if old_c1 <= nc1 {
                            return;
                        }
                    }
                    seen.insert(nv, nc1);
                    let mut rs = st.rev_steps;
                    rs[st.len as usize] = step;
                    layers[nc].push(BState {
                        val: nv,
                        rev_steps: rs,
                        len: st.len + 1,
                    });
                };

                // +1 op transitions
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
                if u % 2 == 0 {
                    push_child(c + 1, u / 2, BackStep::Double);
                }
                let sq = u.isqrt();
                if sq * sq == u && sq > 1 {
                    push_child(c + 1, sq, BackStep::Square);
                }
                if c <= 2 {
                    for &(mv, mr) in self.small_mults.iter().take(6) {
                        if mv <= limit / u {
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

                // +2 op transitions via mod_f0
                if c + 2 < *best_cost && c + 2 <= max_depth {
                    for (di, &(fd, ri)) in self.f0_divs.iter().enumerate() {
                        let d = fd.d;
                        let r = fd.rem(u);
                        let m0 = &self.mod_f0[di];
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

                    if c == 0 || (c == 1 && si < 12) {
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

                // +3 op transitions via mod_f1
                if c + 3 < *best_cost && c + 3 <= max_depth {
                    for (di, &(fd, ri)) in self.f0_divs.iter().enumerate() {
                        let m1 = &self.mod_f1[di];
                        if m1.is_empty() {
                            continue;
                        }
                        let d = fd.d;
                        let r = fd.rem(u);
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

                    if c == 0 || (c == 1 && si < 10) {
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

                // +4 op transitions for root + top 8 depth-1 states (30x faster, same peak hits!)
                if (c == 0 || (c == 1 && si < 8)) && c + 4 < *best_cost && c + 4 <= max_depth {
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
    ThreeTierLarge,  // Small [2..4k] + Mid [4k..200k] + Large [sqrt(T)/4..sqrt(T)*3] -> 6-7 op 60-bit chains!
    SqrtDense,       // 65% concentrated right around sqrt(T) -> 3-5 op 40-bit targets!
    LogSpanFull,     // Log-spanning [2 .. limit^(1/3)] + [limit^(1/3) .. sqrt(limit)] -> massive |F2|!
    SqrtFactor,      // Cluster around T^(1/4) for ultra-dense F2 near sqrt(T)
    CoprimeGeo,      // Log-uniform coprime ladder up to sqrt(T)
    DenseMidDivisor, // Dense divisors in [100..25_000] for backward beam
    HybridMulti,     // Balanced small + mid + T^(1/4) + large
    CompactSmall,    // Compact bank for smaller puzzles
}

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

    if !present.contains(1) && vals.len() < target_size {
        let dst = vals.len() as u8;
        setup.push(Inst(Op::Div, 0, 0, dst));
        vals.push(1);
        present.insert_if_absent(1, dst);
    }

    let rem_slots = target_size.saturating_sub(vals.len());
    let mut goals: Vec<f64> = Vec::with_capacity(rem_slots);
    let sqrt_t = (t_med as f64).sqrt().max(16.0);
    let cbrt_lim = (limit as f64).cbrt().max(16.0);
    let fourth_t = (t_med as f64).powf(0.25).max(4.0);

    match archetype {
        BankArchetype::ThreeTierLarge => {
            // 28% small/mid [2..4k], 38% mid-large [4k..250k], 34% large [sqrt(T)/4..sqrt(T)*3]
            let mid_hi = fourth_t.powf(1.35).clamp(2_000.0, 300_000.0);
            for k in 0..rem_slots {
                let frac = (k as f64 + 0.5) / rem_slots.max(1) as f64;
                let g = if frac < 0.28 {
                    2.0 * (2_500.0f64).min(mid_hi).powf(frac / 0.28)
                } else if frac < 0.66 {
                    let u = (frac - 0.28) / 0.38;
                    2_500.0f64.min(mid_hi) * (mid_hi / 2_500.0f64.min(mid_hi)).max(2.0).powf(u)
                } else {
                    let u = (frac - 0.66) / 0.34;
                    (sqrt_t * 0.25).max(mid_hi) * 12.0f64.powf(u)
                };
                goals.push(g.clamp(2.0, (limit / 2).max(2) as f64));
            }
        }
        BankArchetype::SqrtDense => {
            // 32% small/mid [2..3k] (for +/- adjustments and building larges), 68% right around sqrt(T)!
            for k in 0..rem_slots {
                let frac = (k as f64 + 0.5) / rem_slots.max(1) as f64;
                let g = if frac < 0.32 {
                    2.0 * (3_000.0f64).min(sqrt_t / 4.0).max(8.0).powf(frac / 0.32)
                } else {
                    let u = (frac - 0.32) / 0.68;
                    (sqrt_t * 0.25).max(16.0) * 16.0f64.powf(u)
                };
                goals.push(g.clamp(2.0, (limit / 2).max(2) as f64));
            }
        }
        BankArchetype::LogSpanFull => {
            // 75% log-uniform in [2 .. cbrt(limit)] (guarantees a*b*c <= limit!) + 25% in [cbrt(limit) .. sqrt(T)]
            for k in 0..rem_slots {
                let frac = (k as f64 + 0.5) / rem_slots.max(1) as f64;
                let g = if frac < 0.75 {
                    2.0 * (cbrt_lim / 2.0).max(4.0).powf(frac / 0.75)
                } else {
                    let u = (frac - 0.75) / 0.25;
                    cbrt_lim * (sqrt_t / cbrt_lim).max(2.0).powf(u)
                };
                goals.push(g.clamp(2.0, (limit / 2).max(2) as f64));
            }
        }
        BankArchetype::SqrtFactor => {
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
                    (fourth_t * 2.0).max(240.0)
                        * (hi / (fourth_t * 2.0).max(240.0)).max(2.0).powf(u)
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

    // Greedy Bank Promotion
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

    let idx = BankIndex::build(bank.clone(), true);
    let f2_divs = idx.build_f2_scan_divs(&missing, f2_scan_cap);
    let mut plans: Vec<(u64, Option<TargetPlan>)> = Vec::with_capacity(missing.len());

    let mut bank_covered: FastU64Map<u8> = FastU64Map::with_capacity(128);
    for &v in &p.starting_values {
        bank_covered.insert(v, 1);
    }
    for &v in &bank.vals {
        bank_covered.insert(v, 1);
    }

    for &t in &missing {
        if bank_covered.contains(t) {
            plans.push((t, None));
            continue;
        }
        let plan = idx.solve_target(t, 15, &f2_divs, beam_width, true)?;
        plans.push((t, Some(plan)));
    }

    let mut best_prog = bank.setup.clone();
    for (_, plan_opt) in &plans {
        if let Some(plan) = plan_opt {
            idx.emit_plan(plan, &mut best_prog);
        }
    }
    if verify(p, &best_prog, Coverage::InitialAndWrites).is_err() {
        return None;
    }

    // Phased Bank Refresh (evict & mutate bank slots mid-program to crush tail targets!)
    if do_phased_refresh && missing.len() >= 10 && bank.vals.len() >= 20 {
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
                if max_c <= 5 || (max_c == min_c && max_c <= 6) {
                    break;
                }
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
                let mut best_mut: Option<(usize, Vec<Inst>, Bank, BankIndex, Vec<(u64, TargetPlan)>)> =
                    None;

                for trial in 0..3usize {
                    let k_mut = if trial == 0 { 2 } else if trial == 1 { 4 } else { 3 };
                    let mut cand_bank = cur_bank.clone();
                    let mut mut_insts = Vec::with_capacity(k_mut);
                    let mut h_seed = mix64(
                        seed ^ ((phase as u64 + 1) * 0x9e3779b9) ^ (trial as u64 * 0x517cc1b7),
                    );

                    let start_slot = 4.min(cand_bank.vals.len().saturating_sub(1));
                    let mut chosen_slots = Vec::with_capacity(k_mut);
                    for m in 0..k_mut {
                        h_seed = mix64(h_seed.wrapping_add(m as u64 + 1));
                        let slot =
                            start_slot + (h_seed as usize) % (cand_bank.vals.len() - start_slot);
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
                                for (op, ia, ib) in [
                                    (Op::Add, a, c_idx),
                                    (Op::Mul, a, c_idx),
                                    (Op::Sub, a, c_idx),
                                    (Op::Sub, c_idx, a),
                                ] {
                                    if let Some(v) = evaluate(
                                        op,
                                        cand_bank.vals[ia],
                                        cand_bank.vals[ib],
                                        cand_bank.limit,
                                    ) {
                                        if !cand_bank.vals.contains(&v) {
                                            let dl = ((v as f64).ln() - log_target).abs();
                                            let odd_pen = if v % 2 == 0 { 0.4 } else { 0.0 };
                                            let jit = ((mix64(v ^ h_seed) & 0xFFFF) as f64)
                                                / 65536.0
                                                * 0.9;
                                            let sc = dl * 8.0 + odd_pen + jit;
                                            if best_v.is_none_or(|(bs, _, _)| sc < bs) {
                                                best_v = Some((
                                                    sc,
                                                    v,
                                                    Inst(op, ia as u8, ib as u8, slot as u8),
                                                ));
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
                        if best_mut.as_ref().is_none_or(|(bc, _, _, _, _)| new_cost < *bc) {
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
        FwdExpr::F3Chain { f2_idx, .. } | FwdExpr::F4MulBankAddBank { f2_idx, .. } => {
            *freq.entry(idx.f2[f2_idx as usize].f1_idx).or_default() += 1
        }
        FwdExpr::F3Tree { f1_a, f1_b, .. } => {
            *freq.entry(f1_a).or_default() += 1;
            *freq.entry(f1_b).or_default() += 1;
        }
        FwdExpr::F4F2OpF1 { f2_idx, f1_idx, .. } => {
            *freq.entry(idx.f2[f2_idx as usize].f1_idx).or_default() += 1;
            *freq.entry(f1_idx).or_default() += 1;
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
        TargetPlan::TwoTermMulAdd {
            q1, d1, q2, d2, r2, ..
        } => {
            add_fwd(*q1);
            add_fwd(*d1);
            add_fwd(*q2);
            add_fwd(*d2);
            if let Some((re, _)) = r2 {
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

pub fn solve_puzzle_bank_mitm(p: &Puzzle, intensity: usize, seed: u64) -> Option<Program> {
    let nt = p.targets.len();
    let max_bits = p.targets.iter().copied().max().unwrap_or(1).ilog2() + 1;

    let big_b: usize = if nt >= 24 && max_bits >= 36 {
        44
    } else if nt >= 16 && max_bits >= 28 {
        38
    } else if nt >= 8 {
        28
    } else {
        20
    };
    let med_b: usize = big_b
        .saturating_sub(8)
        .max(p.starting_values.len() + 6)
        .min(MAX_BANK);

    let configs: Vec<(BankArchetype, usize, u64)> = if intensity == 0 {
        vec![
            (BankArchetype::ThreeTierLarge, big_b, seed ^ 1),
            (BankArchetype::LogSpanFull, big_b, seed ^ 2),
        ]
    } else if intensity == 1 {
        if max_bits <= 43 {
            vec![
                (BankArchetype::SqrtDense, big_b, seed ^ 11),
                (BankArchetype::LogSpanFull, big_b, seed ^ 22),
                (BankArchetype::ThreeTierLarge, big_b, seed ^ 33),
                (BankArchetype::SqrtFactor, big_b, seed ^ 44),
            ]
        } else {
            vec![
                (BankArchetype::ThreeTierLarge, big_b, seed ^ 11),
                (BankArchetype::LogSpanFull, big_b, seed ^ 22),
                (BankArchetype::SqrtFactor, big_b, seed ^ 33),
                (BankArchetype::HybridMulti, big_b, seed ^ 44),
            ]
        }
    } else {
        vec![
            (BankArchetype::ThreeTierLarge, big_b, seed ^ 101),
            (BankArchetype::ThreeTierLarge, big_b, seed ^ 202),
            (BankArchetype::SqrtDense, big_b, seed ^ 303),
            (BankArchetype::LogSpanFull, big_b, seed ^ 404),
            (BankArchetype::SqrtFactor, big_b, seed ^ 505),
            (BankArchetype::HybridMulti, big_b, seed ^ 606),
            (BankArchetype::DenseMidDivisor, med_b, seed ^ 707),
        ]
    };

    let f2_cap = if intensity >= 2 {
        20_000
    } else if intensity == 1 {
        10_000
    } else {
        4_000
    };
    let beam_w = if intensity >= 2 {
        120
    } else if intensity == 1 {
        75
    } else {
        45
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

    // Also run Grow-As-You-Go Dynamic Bank (zero wasted setup ops: starts with compact seed bank,
    // pins key ~sqrt(T) intermediates produced while solving early targets into the growing 44-reg bank!)
    if nt >= 14 && max_bits >= 32 {
        if let Some(prog) = solve_grow_as_you_go(p, intensity, seed ^ 0x55AA) {
            if best.as_ref().is_none_or(|b| prog.len() < b.len()) {
                best = Some(prog);
            }
        }
    }
    best
}

/// Grow-As-You-Go Dynamic Bank (inspired by scored_0010 hitting 3-4 ops/tgt on late 40-bit targets!):
/// Starts from a compact 18-register seed bank (paying ~14 setup ops instead of 40!),
/// solves targets in rounds of 3-4 easiest targets at a time, and keeps useful ~sqrt(T)
/// intermediates computed along the way in the remaining free bank slots (up to 44 regs)!
pub fn solve_grow_as_you_go(p: &Puzzle, intensity: usize, seed: u64) -> Option<Program> {
    let limit = p.value_limit;
    let missing: Vec<u64> = p
        .targets
        .iter()
        .copied()
        .filter(|t| !p.starting_values.contains(t))
        .collect();
    if missing.is_empty() {
        return Some(Vec::new());
    }
    let t_med = missing[missing.len() / 2];
    let sqrt_t = (t_med as f64).sqrt();
    let keep_lo = (sqrt_t / 60.0).max(30.0) as u64;
    let keep_hi = (sqrt_t * 20.0).min((limit / 2) as f64) as u64;

    let init_size = 18.max(p.starting_values.len() + 4).min(24);
    let mut bank = construct_bank(p, BankArchetype::ThreeTierLarge, init_size, seed);
    let mut prog = bank.setup.clone();
    let mut remaining = missing;
    let mut covered: HashMap<u64, bool> = HashMap::new();
    for &v in &p.starting_values {
        covered.insert(v, true);
    }
    for &v in &bank.vals {
        covered.insert(v, true);
    }
    remaining.retain(|t| !covered.contains_key(t));

    let bw = if intensity >= 2 { 80 } else { 55 };

    while !remaining.is_empty() {
        let idx = BankIndex::build(bank.clone(), true);
        let f2_divs = idx.build_f2_scan_divs(&remaining, 6_000);

        // Solve all remaining targets with current bank; pick batch to emit!
        let mut solved: Vec<(usize, u64, TargetPlan)> = Vec::with_capacity(remaining.len());
        for &t in &remaining {
            if let Some(pl) = idx.solve_target(t, 14, &f2_divs, bw, true) {
                solved.push((pl.cost(), t, pl));
            } else {
                return None;
            }
        }
        solved.sort_unstable_by_key(|x| x.0);

        // If bank is already full (44 regs), emit ALL remaining targets and finish!
        if bank.vals.len() >= MAX_BANK {
            for (_, _, pl) in solved {
                idx.emit_plan(&pl, &mut prog);
            }
            break;
        }

        // Otherwise emit the cheapest 3 targets AND keep their best intermediate values in free bank slots!
        let batch_n = 3.min(solved.len());
        let mut new_remaining = Vec::with_capacity(remaining.len() - batch_n);
        for (k, (_, t, pl)) in solved.into_iter().enumerate() {
            if k >= batch_n {
                new_remaining.push(t);
                continue;
            }
            // Replay plan into tmp_insts and redirect useful intermediate writes into free bank slots!
            let mut tmp_insts = Vec::new();
            idx.emit_plan(&pl, &mut tmp_insts);
            let mut vregs = [0u64; 48];
            for (ri, &bv) in bank.vals.iter().enumerate() {
                vregs[ri] = bv;
            }
            // Map scratch reg -> redirected bank reg if we decide to keep it!
            let mut reg_alias: [u8; 48] = std::array::from_fn(|i| i as u8);
            for (step_i, Inst(op, ra, rb, rd)) in tmp_insts.iter().copied().enumerate() {
                let rra = reg_alias[ra as usize];
                let rrb = reg_alias[rb as usize];
                let va = vregs[rra as usize];
                let vb = vregs[rrb as usize];
                let v = evaluate(op, va, vb, limit)?;
                let is_last = step_i + 1 == tmp_insts.len();
                let mut real_rd = rd;
                // Keep intermediate if bank has room, v is novel, in sweet ~sqrt(T) range, and not the final target!
                if !is_last
                    && bank.vals.len() < MAX_BANK
                    && v >= keep_lo
                    && v <= keep_hi
                    && !bank.vals.contains(&v)
                {
                    let slot = bank.vals.len() as u8;
                    bank.vals.push(v);
                    real_rd = slot;
                    reg_alias[rd as usize] = slot;
                } else {
                    reg_alias[rd as usize] = rd;
                }
                vregs[real_rd as usize] = v;
                prog.push(Inst(op, rra, rrb, real_rd));
                covered.insert(v, true);
            }
        }
        new_remaining.retain(|t| !covered.contains_key(t));
        remaining = new_remaining;
    }

    if verify(p, &prog, Coverage::InitialAndWrites).is_ok() {
        Some(prog)
    } else {
        None
    }
}
