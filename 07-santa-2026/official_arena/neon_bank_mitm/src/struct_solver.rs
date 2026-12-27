//! Planted-DAG, Hidden-Trunk, Continued-Fraction Rational Clustering,
//! Smooth-Offset Multiplicative Tree, Exact-Tiny BFS, and Two-Phase Mixed Hybrid Solver.

use crate::bank_mitm::{
    Bank, BankArchetype, BankIndex, MAX_BANK, construct_bank, solve_with_bank,
};
use crate::dag::{Dag, Expr, FastBloom, FastDiv, FastU64Map, compact_program};
use referee::{Coverage, Inst, MAX_OPS, Op, Program, Puzzle, REGISTERS, evaluate, verify};
use std::collections::{HashMap, HashSet, VecDeque};

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Exact BFS / Bidirectional solver for `tiny` puzzles (max_target <= 64, n_targets <= 6).
pub fn solve_tiny_exact(p: &Puzzle) -> Option<Program> {
    let max_t = *p.targets.iter().max().unwrap_or(&0);
    if max_t > 80 || p.targets.len() > 6 || p.value_limit > 256 {
        return None;
    }
    let limit = p.value_limit;
    let target_mask_all = (1u64 << p.targets.len()) - 1;
    let init_set = {
        let mut s = p.starting_values.clone();
        s.sort_unstable();
        s.dedup();
        s
    };
    let mut init_cov = 0u64;
    for (i, &t) in p.targets.iter().enumerate() {
        if init_set.contains(&t) {
            init_cov |= 1u64 << i;
        }
    }
    if init_cov == target_mask_all {
        return Some(Vec::new());
    }

    // State: sorted set of available values (since max_ops <= 12, len <= 16, well within 48 regs!)
    #[derive(Clone, PartialEq, Eq, Hash)]
    struct State {
        vals: Vec<u64>,
    }

    let start = State { vals: init_set };
    let mut parent: HashMap<State, Option<(State, Expr)>> = HashMap::new();
    let mut q: VecDeque<(State, usize)> = VecDeque::new();
    parent.insert(start.clone(), None);
    q.push_back((start, 0));

    let max_nodes = 120_000usize;
    let max_depth = 10usize;

    while let Some((st, d)) = q.pop_front() {
        if d >= max_depth || parent.len() > max_nodes {
            continue;
        }
        let n = st.vals.len();
        for i in 0..n {
            let a = st.vals[i];
            for j in i..n {
                let b = st.vals[j];
                let cands = [
                    (Op::Add, a, b),
                    (Op::Mul, a, b),
                    (Op::Sub, b, a),
                    (Op::Div, b, a),
                    (Op::Div, a, b),
                ];
                for (op, x, y) in cands {
                    let Some(v) = evaluate(op, x, y, limit) else {
                        continue;
                    };
                    if st.vals.binary_search(&v).is_ok() {
                        continue;
                    }
                    let mut nvals = st.vals.clone();
                    let pos = nvals.binary_search(&v).unwrap_err();
                    nvals.insert(pos, v);

                    // Check target coverage
                    let mut cov = 0u64;
                    for (ti, &t) in p.targets.iter().enumerate() {
                        if nvals.binary_search(&t).is_ok() {
                            cov |= 1u64 << ti;
                        }
                    }
                    let expr = Expr(op, x, y);
                    if cov == target_mask_all {
                        // Reconstruct DAG!
                        let mut exprs = vec![expr];
                        let mut cur = st.clone();
                        while let Some(Some((prev, e))) = parent.get(&cur) {
                            exprs.push(*e);
                            cur = prev.clone();
                        }
                        exprs.reverse();
                        let mut dag = Dag::new(p);
                        for e in exprs {
                            dag.push(e)?;
                        }
                        let prog = dag.schedule()?;
                        if verify(p, &prog, Coverage::InitialAndWrites).is_ok() {
                            return Some(prog);
                        }
                    }
                    let nst = State { vals: nvals };
                    if !parent.contains_key(&nst) && parent.len() < max_nodes {
                        parent.insert(nst.clone(), Some((st.clone(), expr)));
                        q.push_back((nst, d + 1));
                    }
                }
            }
        }
    }
    None
}

/// Continued-fraction convergents of a/b with denominator <= max_q and numerator <= max_p.
fn cf_convergents(mut a: u64, mut b: u64, max_p: u64, max_q: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::with_capacity(12);
    let (mut p0, mut p1) = (0u128, 1u128);
    let (mut q0, mut q1) = (1u128, 0u128);
    while b != 0 {
        let k = (a / b) as u128;
        let rem = a % b;
        // Also check semiconvergents? Keep main convergents (super clean and fast)
        let p2 = k * p1 + p0;
        let q2 = k * q1 + q0;
        if p2 > max_p as u128 || q2 > max_q as u128 {
            // Try bounded semiconvergent
            let mut k_lim = u128::MAX;
            if p1 > 0 && max_p as u128 >= p0 {
                k_lim = k_lim.min((max_p as u128 - p0) / p1);
            }
            if q1 > 0 && max_q as u128 >= q0 {
                k_lim = k_lim.min((max_q as u128 - q0) / q1);
            }
            if k_lim >= 1 && k_lim < k {
                let ps = k_lim * p1 + p0;
                let qs = k_lim * q1 + q0;
                if ps >= 1 && qs >= 1 && ps <= max_p as u128 && qs <= max_q as u128 {
                    out.push((ps as u64, qs as u64));
                }
            }
            break;
        }
        if p2 >= 1 && q2 >= 1 {
            out.push((p2 as u64, q2 as u64));
        }
        p0 = p1;
        p1 = p2;
        q0 = q1;
        q1 = q2;
        a = b;
        b = rem;
    }
    out
}

const SMALL_PRIMES: [u64; 25] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
];

/// Divide out small primes <= 97 and return (remaining_cofactor, factor_list).
fn smooth_decompose(mut n: u64) -> (u64, Vec<u64>) {
    let mut facs = Vec::new();
    for &p in &SMALL_PRIMES {
        while n % p == 0 {
            facs.push(p);
            n /= p;
        }
        if n == 1 {
            break;
        }
    }
    (n, facs)
}

/// Mine hidden shared trunk anchors (like X in T[3]=X-4, T[6]=2X, T[7]=17X, T[8]=70X)
/// and shared smooth multiplicative factors!
pub fn mine_hidden_trunks(p: &Puzzle) -> Vec<u64> {
    let ts = &p.targets;
    let n = ts.len();
    let limit = p.value_limit;
    let mut votes: HashMap<u64, u64> = HashMap::new();

    // 1. Pairwise GCDs and Continued-Fraction Rational Trunk Recovery
    for i in 0..n {
        let a = ts[i];
        if a < 100 {
            continue;
        }
        for j in (i + 1)..n {
            let b = ts[j];
            let g = gcd(a, b);
            if g >= 64 && g < a {
                *votes.entry(g).or_default() += 4 + (g.ilog2() as u64 / 4);
            }
            // Exact or near integer multiple b = q * a + r
            let q = (b + a / 2) / a;
            if q >= 2 && q <= 512 {
                let prod = (q as u128) * (a as u128);
                let diff = prod.abs_diff(b as u128);
                let tol = ((q as u128) * 1500).max((a as u128) / 2000);
                if diff <= tol {
                    // Check exact-shift trunk X = a + round((b - q*a) / q) = round(b / q)!
                    let x_est = ((b as u128) + (q as u128) / 2) / (q as u128);
                    if x_est >= 64 && x_est <= limit as u128 {
                        let x = x_est as u64;
                        if x != a {
                            let bonus = if b.is_multiple_of(q) { 8 } else { 3 };
                            *votes.entry(x).or_default() += bonus;
                        }
                    }
                }
            }
            // Continued-fraction rational ratio b/a ~= p_r / q_r
            for (pr, qr) in cf_convergents(b, a, 200, 48) {
                if qr < 2 || pr <= qr {
                    continue;
                }
                let lhs = (qr as u128) * (b as u128);
                let rhs = (pr as u128) * (a as u128);
                let err = lhs.abs_diff(rhs);
                // Normalized trunk error |b/pr - a/qr| = err / (pr * qr)
                let norm_err = err / ((pr as u128) * (qr as u128)).max(1);
                let tol = 1200u128.max((a as u128) / ((qr as u128) * 4000).max(1));
                if norm_err <= tol {
                    let x1 = a / qr;
                    let x2 = b / pr;
                    if a.is_multiple_of(qr) && x1 >= 64 {
                        *votes.entry(x1).or_default() += 6;
                    }
                    if b.is_multiple_of(pr) && x2 >= 64 {
                        *votes.entry(x2).or_default() += 6;
                    }
                    let x_avg = ((x1 as u128 + x2 as u128) / 2) as u64;
                    if x_avg >= 64 && x_avg != a && x_avg != b {
                        *votes.entry(x_avg).or_default() += 2;
                    }
                }
            }
        }
    }

    // 2. Smooth-offset shared anchors: for each target, find smoothest T +/- d (|d| <= 48)
    let mut smooth_neighbors: Vec<u64> = Vec::new();
    for &t in ts {
        if t < 1000 {
            continue;
        }
        let (r0, _) = smooth_decompose(t);
        let mut best = (r0, t);
        for d in 1..=48u64 {
            if t > d {
                let v = t - d;
                let (rem, _) = smooth_decompose(v);
                if rem < best.0 {
                    best = (rem, v);
                }
            }
            if t <= limit - d {
                let v = t + d;
                let (rem, _) = smooth_decompose(v);
                if rem < best.0 {
                    best = (rem, v);
                }
            }
        }
        if best.0 == 1 || (best.0 < 1000 && best.1 != t) {
            smooth_neighbors.push(best.1);
            if best.1 != t {
                *votes.entry(best.1).or_default() += 3;
            }
        }
    }
    // Pairwise GCDs of smooth neighbors reveal shared multiplicative sub-products!
    for i in 0..smooth_neighbors.len() {
        for j in (i + 1)..smooth_neighbors.len() {
            let g = gcd(smooth_neighbors[i], smooth_neighbors[j]);
            if g >= 64 {
                *votes.entry(g).or_default() += 2;
            }
        }
    }

    // Filter out existing targets/starts and rank top hidden trunks
    let existing: HashSet<u64> = ts
        .iter()
        .chain(p.starting_values.iter())
        .copied()
        .collect();
    let mut ranked: Vec<(u64, u64)> = votes
        .into_iter()
        .filter(|&(v, w)| w >= 6 && !existing.contains(&v) && v >= 64 && v <= limit)
        .collect();
    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));

    // Keep distinct-scale trunks (avoid near-duplicate estimates within 1% of an already picked trunk!)
    let mut out = Vec::new();
    for (v, _) in ranked {
        let too_close = out.iter().any(|&ex: &u64| {
            let d = ex.abs_diff(v);
            d > 0 && d * 500 < ex.min(v)
        });
        if !too_close {
            out.push(v);
            if out.len() >= 8 {
                break;
            }
        }
    }
    out
}

/// Fast incremental live-register bank for Planted-DAG / Shared / Multiplicative puzzles!
/// Maintains up to 44 pinned registers (`r0..r43`) + 4 scratch registers (`r44..r47`).
struct PinnedEngine {
    vals: Vec<u64>,
    val_to_reg: FastU64Map<u8>,
    prog: Vec<Inst>,
    covered: HashSet<u64>,
    limit: u64,
    max_regs: usize, // <= 44
}

const PSC0: u8 = 44;
const PSC1: u8 = 45;
const PSC2: u8 = 46;
const PSC3: u8 = 47;

#[derive(Clone, Copy)]
struct PF1 {
    val: u64,
    op: Op,
    ra: u8,
    rb: u8,
}

impl PinnedEngine {
    fn new(p: &Puzzle, max_regs: usize) -> Self {
        let mut vals = p.starting_values.clone();
        let mut val_to_reg = FastU64Map::with_capacity(64);
        let mut covered = HashSet::new();
        for (i, &v) in vals.iter().enumerate() {
            val_to_reg.insert_if_absent(v, i as u8);
            covered.insert(v);
        }
        Self {
            vals,
            val_to_reg,
            prog: Vec::with_capacity(256),
            covered,
            limit: p.value_limit,
            max_regs: max_regs.min(44),
        }
    }

    fn emit_inst(&mut self, op: Op, ra: u8, rb: u8, dst: u8, expected_val: u64) {
        self.prog.push(Inst(op, ra, rb, dst));
        self.covered.insert(expected_val);
    }

    /// Pin a newly computed value (currently in `src_reg` or computed by `op, ra, rb`) into the bank!
    /// If bank is full, evicts the slot with lowest affinity to `remaining` targets.
    fn pick_pin_slot(&self, remaining: &[u64], protected_prefix: usize) -> u8 {
        if self.vals.len() < self.max_regs {
            return self.vals.len() as u8;
        }
        let start = protected_prefix.min(self.vals.len().saturating_sub(1));
        let mut best_slot = start;
        let mut best_score = u64::MAX;
        for s in start..self.vals.len() {
            let v = self.vals[s];
            let mut score = 0u64;
            // Protect small useful constants (1..=35)
            if v <= 35 {
                score += 50;
            }
            for &t in remaining {
                if t == v {
                    score += 10_000;
                    continue;
                }
                if t > v {
                    let q = (t + v / 2) / v;
                    if q <= 500 {
                        let err = ((q as u128) * (v as u128)).abs_diff(t as u128);
                        if err <= ((q as u128) * 5000).max((v as u128) / 500) {
                            score += 20;
                        }
                    }
                    if t - v <= 100_000 {
                        score += 25;
                    }
                    if t.is_multiple_of(v) {
                        score += 30;
                    }
                } else if v - t <= 100_000 {
                    score += 25;
                }
            }
            if score < best_score {
                best_score = score;
                best_slot = s;
            }
        }
        best_slot as u8
    }

    fn pin_compute(&mut self, op: Op, ra: u8, rb: u8, remaining: &[u64], protected: usize) -> Option<u8> {
        let va = self.vals[ra as usize];
        let vb = self.vals[rb as usize];
        let v = evaluate(op, va, vb, self.limit)?;
        if let Some(r) = self.val_to_reg.get(v) {
            return Some(r);
        }
        let slot = self.pick_pin_slot(remaining, protected);
        self.emit_inst(op, ra, rb, slot, v);
        if (slot as usize) == self.vals.len() {
            self.vals.push(v);
        } else {
            self.vals[slot as usize] = v;
        }
        self.rebuild_map();
        Some(slot)
    }

    fn rebuild_map(&mut self) {
        self.val_to_reg = FastU64Map::with_capacity(self.vals.len() * 2 + 16);
        for (i, &v) in self.vals.iter().enumerate() {
            self.val_to_reg.insert_if_absent(v, i as u8);
        }
    }

    /// Build F1 table over current `self.vals` (takes ~0.04 ms!).
    fn build_f1(&self) -> (Vec<PF1>, FastU64Map<u32>, FastBloom) {
        let n = self.vals.len();
        let mut f1 = Vec::with_capacity(n * n * 2);
        let mut f1_map = FastU64Map::with_capacity(n * n * 2);
        let limit = self.limit;
        let mut add = |op: Op, ra: u8, rb: u8, va: u64, vb: u64| {
            if let Some(v) = evaluate(op, va, vb, limit) {
                if !self.val_to_reg.contains(v) && f1_map.insert_if_absent(v, f1.len() as u32) {
                    f1.push(PF1 { val: v, op, ra, rb });
                }
            }
        };
        for i in 0..n {
            let va = self.vals[i];
            for j in i..n {
                let vb = self.vals[j];
                add(Op::Add, i as u8, j as u8, va, vb);
                add(Op::Mul, i as u8, j as u8, va, vb);
                if va > vb {
                    add(Op::Sub, i as u8, j as u8, va, vb);
                    if va.is_multiple_of(vb) {
                        add(Op::Div, i as u8, j as u8, va, vb);
                    }
                } else if vb > va {
                    add(Op::Sub, j as u8, i as u8, vb, va);
                    if vb.is_multiple_of(va) {
                        add(Op::Div, j as u8, i as u8, vb, va);
                    }
                } else if !self.val_to_reg.contains(1) {
                    add(Op::Div, i as u8, j as u8, va, vb);
                }
            }
        }
        let mut bloom = FastBloom::new(f1.len().max(64));
        for e in &f1 {
            bloom.insert(e.val);
        }
        (f1, f1_map, bloom)
    }

    /// Ensure small positive integer `k` is computed into `dst` (using `tmp` if needed),
    /// returning the register holding `k` (or existing bank reg if already in bank!).
    /// Never overwrites `r0..r43`.
    fn emit_small_into(&mut self, k: u64, dst: u8, tmp: u8, f1: &[PF1], f1_map: &FastU64Map<u32>) -> Option<u8> {
        if let Some(r) = self.val_to_reg.get(k) {
            return Some(r);
        }
        if let Some(idx) = f1_map.get(k) {
            let e = f1[idx as usize];
            self.emit_inst(e.op, e.ra, e.rb, dst, k);
            return Some(dst);
        }
        // Check 2-op from bank
        for (c, &cv) in self.vals.iter().enumerate() {
            let rc = c as u8;
            if k > cv {
                if let Some(idx) = f1_map.get(k - cv) {
                    let e = f1[idx as usize];
                    self.emit_inst(e.op, e.ra, e.rb, dst, e.val);
                    self.emit_inst(Op::Add, dst, rc, dst, k);
                    return Some(dst);
                }
            }
            if k <= self.limit - cv {
                if let Some(idx) = f1_map.get(k + cv) {
                    let e = f1[idx as usize];
                    self.emit_inst(e.op, e.ra, e.rb, dst, e.val);
                    self.emit_inst(Op::Sub, dst, rc, dst, k);
                    return Some(dst);
                }
            }
            if cv > k {
                if let Some(idx) = f1_map.get(cv - k) {
                    let e = f1[idx as usize];
                    self.emit_inst(e.op, e.ra, e.rb, dst, e.val);
                    self.emit_inst(Op::Sub, rc, dst, dst, k);
                    return Some(dst);
                }
            }
            if cv > 1 && k.is_multiple_of(cv) {
                if let Some(idx) = f1_map.get(k / cv) {
                    let e = f1[idx as usize];
                    self.emit_inst(e.op, e.ra, e.rb, dst, e.val);
                    self.emit_inst(Op::Mul, dst, rc, dst, k);
                    return Some(dst);
                }
            }
        }
        // Fallback: binary addition chain using `1` (which is always guaranteed in bank!)
        let one_r = self.val_to_reg.get(1)?;
        let bits = k.ilog2();
        // Start from largest bank value <= k? Or binary prefix from 1
        let mut cur_r = one_r;
        let mut cur_v = 1u64;
        for sh in (0..bits).rev() {
            cur_v *= 2;
            self.emit_inst(Op::Add, cur_r, cur_r, dst, cur_v);
            cur_r = dst;
            if (k >> sh) & 1 != 0 {
                cur_v += 1;
                self.emit_inst(Op::Add, dst, one_r, dst, cur_v);
            }
        }
        let _ = tmp;
        Some(dst)
    }

    /// Estimate exact op cost to synthesize `k` from current bank (<= 3 exact, else binary upper bound).
    fn est_small_cost(&self, k: u64, f1_map: &FastU64Map<u32>, f1_bloom: &FastBloom) -> usize {
        if self.val_to_reg.contains(k) {
            return 0;
        }
        if f1_bloom.might_contain(k) && f1_map.contains(k) {
            return 1;
        }
        for &cv in &self.vals {
            if k > cv && f1_bloom.might_contain(k - cv) && f1_map.contains(k - cv) {
                return 2;
            }
            if k <= self.limit - cv && f1_bloom.might_contain(k + cv) && f1_map.contains(k + cv) {
                return 2;
            }
            if cv > k && f1_bloom.might_contain(cv - k) && f1_map.contains(cv - k) {
                return 2;
            }
            if cv > 1 && k.is_multiple_of(cv) && f1_bloom.might_contain(k / cv) && f1_map.contains(k / cv) {
                return 2;
            }
        }
        // Binary chain estimate
        (k.ilog2() as usize) + (k.count_ones() as usize).saturating_sub(1)
    }

    /// Check if `t` is reachable in 2 ops from `self.vals` via F1.
    /// Returns `(f1_idx, op, bank_reg, bank_first)` where `bank_reg == 255` means self-op!
    fn find_2op(&self, t: u64, f1: &[PF1], f1_map: &FastU64Map<u32>, f1_bloom: &FastBloom) -> Option<(u32, Op, u8, bool)> {
        if t % 2 == 0 {
            let h = t / 2;
            if f1_bloom.might_contain(h) {
                if let Some(i) = f1_map.get(h) {
                    return Some((i, Op::Add, 255, false));
                }
            }
        }
        let sq = t.isqrt();
        if sq * sq == t && f1_bloom.might_contain(sq) {
            if let Some(i) = f1_map.get(sq) {
                return Some((i, Op::Mul, 255, false));
            }
        }
        let limit = self.limit;
        for (c, &cv) in self.vals.iter().enumerate() {
            let rc = c as u8;
            if t > cv {
                let x = t - cv;
                if f1_bloom.might_contain(x) {
                    if let Some(i) = f1_map.get(x) {
                        return Some((i, Op::Add, rc, false));
                    }
                }
            }
            if t <= limit - cv {
                let x = t + cv;
                if f1_bloom.might_contain(x) {
                    if let Some(i) = f1_map.get(x) {
                        return Some((i, Op::Sub, rc, false));
                    }
                }
            }
            if cv > t {
                let x = cv - t;
                if f1_bloom.might_contain(x) {
                    if let Some(i) = f1_map.get(x) {
                        return Some((i, Op::Sub, rc, true));
                    }
                }
            }
            if cv > 1 && t.is_multiple_of(cv) {
                let x = t / cv;
                if f1_bloom.might_contain(x) {
                    if let Some(i) = f1_map.get(x) {
                        return Some((i, Op::Mul, rc, false));
                    }
                }
            }
            if cv > 1 && cv <= limit / t {
                let x = t * cv;
                if f1_bloom.might_contain(x) {
                    if let Some(i) = f1_map.get(x) {
                        return Some((i, Op::Div, rc, false));
                    }
                }
            }
            if cv > t && cv.is_multiple_of(t) {
                let x = cv / t;
                if f1_bloom.might_contain(x) {
                    if let Some(i) = f1_map.get(x) {
                        return Some((i, Op::Div, rc, true));
                    }
                }
            }
        }
        let _ = f1;
        None
    }

    /// Check if `t` is reachable in 3 ops from `self.vals` (`f1_a op f1_b` OR `(2op) op bank[r]`)!
    fn find_3op(&self, t: u64, f1: &[PF1], f1_map: &FastU64Map<u32>, f1_bloom: &FastBloom) -> Option<Vec<(Op, u8, u8, u8, u64)>> {
        let limit = self.limit;
        // A. F1 op F1
        for (i, e) in f1.iter().enumerate() {
            let a = e.val;
            if t > a {
                let b = t - a;
                if f1_bloom.might_contain(b) {
                    if let Some(j) = f1_map.get(b) {
                        let ej = f1[j as usize];
                        return Some(vec![
                            (e.op, e.ra, e.rb, PSC0, a),
                            (ej.op, ej.ra, ej.rb, PSC1, b),
                            (Op::Add, PSC0, PSC1, PSC0, t),
                        ]);
                    }
                }
            }
            if t <= limit - a {
                let b = t + a;
                if f1_bloom.might_contain(b) {
                    if let Some(j) = f1_map.get(b) {
                        let ej = f1[j as usize];
                        return Some(vec![
                            (ej.op, ej.ra, ej.rb, PSC0, b),
                            (e.op, e.ra, e.rb, PSC1, a),
                            (Op::Sub, PSC0, PSC1, PSC0, t),
                        ]);
                    }
                }
            }
            if a > 1 && t.is_multiple_of(a) {
                let b = t / a;
                if f1_bloom.might_contain(b) {
                    if let Some(j) = f1_map.get(b) {
                        let ej = f1[j as usize];
                        return Some(vec![
                            (e.op, e.ra, e.rb, PSC0, a),
                            (ej.op, ej.ra, ej.rb, PSC1, b),
                            (Op::Mul, PSC0, PSC1, PSC0, t),
                        ]);
                    }
                }
            }
            if a > 1 && a <= limit / t {
                let b = t * a;
                if f1_bloom.might_contain(b) {
                    if let Some(j) = f1_map.get(b) {
                        let ej = f1[j as usize];
                        return Some(vec![
                            (ej.op, ej.ra, ej.rb, PSC0, b),
                            (e.op, e.ra, e.rb, PSC1, a),
                            (Op::Div, PSC0, PSC1, PSC0, t),
                        ]);
                    }
                }
            }
            let _ = i;
        }
        // B. 1 backward step with bank[r] -> 2-op!
        let mut back1: Vec<(u64, Op, u8, bool)> = Vec::with_capacity(self.vals.len() * 3 + 2);
        if t % 2 == 0 {
            back1.push((t / 2, Op::Add, 255, false));
        }
        let sq = t.isqrt();
        if sq * sq == t {
            back1.push((sq, Op::Mul, 255, false));
        }
        for (c, &cv) in self.vals.iter().enumerate() {
            let rc = c as u8;
            if t > cv {
                back1.push((t - cv, Op::Add, rc, false));
            }
            if t <= limit - cv {
                back1.push((t + cv, Op::Sub, rc, false));
            }
            if cv > t {
                back1.push((cv - t, Op::Sub, rc, true));
            }
            if cv > 1 && t.is_multiple_of(cv) {
                back1.push((t / cv, Op::Mul, rc, false));
            }
            if cv > 1 && cv <= limit / t {
                back1.push((t * cv, Op::Div, rc, false));
            }
        }
        for (u, op3, r3, r3_first) in back1 {
            if let Some((f1_idx, op2, r2, r2_first)) = self.find_2op(u, f1, f1_map, f1_bloom) {
                let e1 = f1[f1_idx as usize];
                let mut steps = Vec::with_capacity(3);
                steps.push((e1.op, e1.ra, e1.rb, PSC0, e1.val));
                let (a2, b2) = if r2 == 255 {
                    (PSC0, PSC0)
                } else if r2_first {
                    (r2, PSC0)
                } else {
                    (PSC0, r2)
                };
                steps.push((op2, a2, b2, PSC0, u));
                let (a3, b3) = if r3 == 255 {
                    (PSC0, PSC0)
                } else if r3_first {
                    (r3, PSC0)
                } else {
                    (PSC0, r3)
                };
                steps.push((op3, a3, b3, PSC0, t));
                return Some(steps);
            }
        }
        None
    }

    /// Find best rational/affine link `m * t = n * live[r] +/- d` from any live register!
    fn find_best_affine_link(
        &self,
        t: u64,
        f1_map: &FastU64Map<u32>,
        f1_bloom: &FastBloom,
    ) -> Option<(usize, u8, u64, u64, u64, bool)> {
        // Returns (est_cost, reg_idx, m_div, n_mul, d_off, is_sub_d)
        let limit = self.limit;
        let mut best: Option<(usize, u8, u64, u64, u64, bool)> = None;
        for (ri, &lv) in self.vals.iter().enumerate() {
            if lv < 100 {
                continue;
            }
            // Also check close direct difference (m=1, n=1)
            let direct_d = t.abs_diff(lv);
            if direct_d > 0 && direct_d < t / 4 {
                let c = self.est_small_cost(direct_d, f1_map, f1_bloom) + 1;
                if best.is_none_or(|b| c < b.0) {
                    best = Some((c, ri as u8, 1, 1, direct_d, lv > t));
                }
            }
            // Check integer multiple t ~= n * lv (m=1)
            if t > lv {
                let n = (t + lv / 2) / lv;
                if n >= 2 && n <= 2000 {
                    if let Some(prod) = lv.checked_mul(n).filter(|&v| v <= limit) {
                        let d = prod.abs_diff(t);
                        if d < lv / 4 || d < 50_000 {
                            let c = self.est_small_cost(n, f1_map, f1_bloom)
                                + 1
                                + if d == 0 {
                                    0
                                } else {
                                    self.est_small_cost(d, f1_map, f1_bloom) + 1
                                };
                            if best.is_none_or(|b| c < b.0) {
                                best = Some((c, ri as u8, 1, n, d, prod > t));
                            }
                        }
                    }
                }
            }
            // Check rational ratio m * t ~= n * lv via continued fractions!
            for (n, m) in cf_convergents(t, lv, 128, 32) {
                if m < 2 || n == 0 {
                    continue;
                }
                let Some(scaled_t) = t.checked_mul(m).filter(|&v| v <= limit) else {
                    continue;
                };
                let Some(prod) = lv.checked_mul(n).filter(|&v| v <= limit) else {
                    continue;
                };
                let d = prod.abs_diff(scaled_t);
                if d > (scaled_t / 64).max(1) && d > 50_000 {
                    continue;
                }
                let c = (if n == 1 {
                    0
                } else {
                    self.est_small_cost(n, f1_map, f1_bloom) + 1
                }) + (if d == 0 {
                    0
                } else {
                    self.est_small_cost(d, f1_map, f1_bloom) + 1
                }) + self.est_small_cost(m, f1_map, f1_bloom)
                    + 1;
                if best.is_none_or(|b| c < b.0) {
                    best = Some((c, ri as u8, m, n, d, prod > scaled_t));
                }
            }
        }
        best
    }

    fn emit_affine_link(
        &mut self,
        t: u64,
        reg: u8,
        m_div: u64,
        n_mul: u64,
        d_off: u64,
        is_sub_d: bool,
        remaining: &[u64],
        protected: usize,
        f1: &[PF1],
        f1_map: &FastU64Map<u32>,
    ) -> Option<()> {
        let lv = self.vals[reg as usize];
        let prod_v = lv.checked_mul(n_mul)?;
        let mut cur_r = if n_mul == 1 {
            reg
        } else {
            let rn = self.emit_small_into(n_mul, PSC1, PSC2, f1, f1_map)?;
            self.emit_inst(Op::Mul, reg, rn, PSC0, prod_v);
            PSC0
        };
        let scaled_v = if d_off == 0 {
            prod_v
        } else {
            let rd = self.emit_small_into(d_off, PSC1, PSC2, f1, f1_map)?;
            let sv = if is_sub_d {
                prod_v.checked_sub(d_off)?
            } else {
                prod_v.checked_add(d_off)?
            };
            let op = if is_sub_d { Op::Sub } else { Op::Add };
            if m_div == 1 {
                let slot = self.pick_pin_slot(remaining, protected);
                self.emit_inst(op, cur_r, rd, slot, sv);
                if (slot as usize) == self.vals.len() {
                    self.vals.push(sv);
                } else {
                    self.vals[slot as usize] = sv;
                }
                self.rebuild_map();
                return Some(());
            } else {
                self.emit_inst(op, cur_r, rd, PSC0, sv);
                cur_r = PSC0;
                sv
            }
        };
        if m_div == 1 {
            // d_off == 0 and n_mul > 1: re-target last instruction or copy via slot?
            // We already emitted into PSC0, so copy/rewrite last instruction destination to pin slot!
            if cur_r == PSC0 {
                let slot = self.pick_pin_slot(remaining, protected);
                if let Some(last) = self.prog.last_mut() {
                    last.3 = slot;
                }
                if (slot as usize) == self.vals.len() {
                    self.vals.push(scaled_v);
                } else {
                    self.vals[slot as usize] = scaled_v;
                }
                self.rebuild_map();
            }
            return Some(());
        }
        let rm = self.emit_small_into(m_div, PSC1, PSC2, f1, f1_map)?;
        let slot = self.pick_pin_slot(remaining, protected);
        self.emit_inst(Op::Div, cur_r, rm, slot, t);
        if (slot as usize) == self.vals.len() {
            self.vals.push(t);
        } else {
            self.vals[slot as usize] = t;
        }
        self.rebuild_map();
        Some(())
    }

    /// Smooth-offset synthesis: if `t +/- d` (|d| <= 64) factors cleanly into small factors
    /// (especially factors already in `self.vals`!), synthesize it greedily using largest
    /// divisors already in `self.vals` and `f1`!
    fn find_best_smooth_plan(
        &self,
        t: u64,
        f1_map: &FastU64Map<u32>,
        f1_bloom: &FastBloom,
    ) -> Option<(usize, u64, i64, Vec<u64>)> {
        // Returns (est_cost, smooth_val, signed_offset d where t = smooth_val + d, factor_steps)
        let mut best: Option<(usize, u64, i64, Vec<u64>)> = None;
        let limit = self.limit;
        for d in -48i64..=48i64 {
            let sv = if d >= 0 {
                if t <= d as u64 {
                    continue;
                }
                t - d as u64
            } else {
                let ad = (-d) as u64;
                if t > limit - ad {
                    continue;
                }
                t + ad
            };
            // First divide out largest bank values dividing sv!
            let mut rem = sv;
            let mut mults = Vec::new();
            let mut cost = if d == 0 {
                0
            } else {
                self.est_small_cost(d.unsigned_abs(), f1_map, f1_bloom) + 1
            };
            // Greedily extract largest live divisors (up to 6 factors)
            loop {
                if self.val_to_reg.contains(rem) {
                    mults.push(rem);
                    rem = 1;
                    break;
                }
                if f1_bloom.might_contain(rem) && f1_map.contains(rem) {
                    mults.push(rem);
                    cost += 1;
                    rem = 1;
                    break;
                }
                let mut best_div = 1u64;
                for &lv in &self.vals {
                    if lv > best_div && lv <= rem && rem.is_multiple_of(lv) {
                        best_div = lv;
                    }
                }
                if best_div > 1 {
                    mults.push(best_div);
                    cost += 1;
                    rem /= best_div;
                } else {
                    break;
                }
            }
            if rem > 1 {
                let (cof, pfacs) = smooth_decompose(rem);
                if cof > 200 {
                    continue;
                }
                // Group small prime factors into chunks <= 200 that are cheap (0 or 1 op!)
                let mut chunks: Vec<u64> = Vec::new();
                if cof > 1 {
                    chunks.push(cof);
                }
                // Pack primes greedily into existing bank/F1 values
                let mut rem_p = pfacs;
                rem_p.sort_unstable_by(|a, b| b.cmp(a));
                while !rem_p.is_empty() {
                    let mut prod = rem_p.remove(0);
                    let mut i = 0;
                    while i < rem_p.len() {
                        let cand = prod * rem_p[i];
                        if cand <= limit
                            && (self.val_to_reg.contains(cand)
                                || (f1_bloom.might_contain(cand) && f1_map.contains(cand)))
                        {
                            prod = cand;
                            rem_p.remove(i);
                        } else {
                            i += 1;
                        }
                    }
                    chunks.push(prod);
                }
                for ch in chunks {
                    cost += self.est_small_cost(ch, f1_map, f1_bloom) + 1;
                    mults.push(ch);
                }
            }
            if mults.len() >= 1 {
                cost = cost.saturating_sub(1); // first factor needs no mul
            }
            if best.is_none_or(|ref b| cost < b.0) {
                best = Some((cost, sv, d, mults));
            }
        }
        best
    }

    fn emit_smooth_plan(
        &mut self,
        t: u64,
        sv: u64,
        d: i64,
        mults: &[u64],
        remaining: &[u64],
        protected: usize,
        f1: &[PF1],
        f1_map: &FastU64Map<u32>,
    ) -> Option<()> {
        if mults.is_empty() {
            return None;
        }
        let mut acc_v = mults[0];
        let mut acc_r = self.emit_small_into(acc_v, PSC0, PSC2, f1, f1_map)?;
        for &m in &mults[1..] {
            let rm = self.emit_small_into(m, PSC1, PSC2, f1, f1_map)?;
            acc_v = acc_v.checked_mul(m)?;
            self.emit_inst(Op::Mul, acc_r, rm, PSC0, acc_v);
            acc_r = PSC0;
        }
        if d == 0 {
            let slot = self.pick_pin_slot(remaining, protected);
            if acc_r == PSC0 {
                if let Some(last) = self.prog.last_mut() {
                    last.3 = slot;
                }
                if (slot as usize) == self.vals.len() {
                    self.vals.push(t);
                } else {
                    self.vals[slot as usize] = t;
                }
                self.rebuild_map();
            }
            return Some(());
        }
        let ad = d.unsigned_abs();
        let rd = self.emit_small_into(ad, PSC1, PSC2, f1, f1_map)?;
        let op = if d > 0 { Op::Add } else { Op::Sub };
        let slot = self.pick_pin_slot(remaining, protected);
        self.emit_inst(op, acc_r, rd, slot, t);
        if (slot as usize) == self.vals.len() {
            self.vals.push(t);
        } else {
            self.vals[slot as usize] = t;
        }
        self.rebuild_map();
        let _ = sv;
        Some(())
    }
}

/// Solve a puzzle using our Pinned-Target + Hidden-Trunk + Affine + Smooth-Offset
/// + Two-Phase Bank-MITM Hybrid solver!
pub fn solve_pinned_dag_hybrid(
    p: &Puzzle,
    helper_budget: usize,
    use_trunks: bool,
    two_phase_threshold: usize, // switch to 45-reg Bank-MITM if min remaining target cost >= this
    seed: u64,
) -> Option<Program> {
    let mut eng = PinnedEngine::new(p, 44);

    // Ensure `1` is present
    if !eng.val_to_reg.contains(1) && eng.vals.len() < 44 {
        let dst = eng.vals.len() as u8;
        eng.emit_inst(Op::Div, 0, 0, dst, 1);
        eng.vals.push(1);
        eng.rebuild_map();
    }

    // Build a tiny useful small-constant helper core (2, 3, 4, 5, 6, 7, 8, 9, 10, ...)
    let desired_helpers: [u64; 12] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 25];
    let mut built_helpers = 0usize;
    for &h in &desired_helpers {
        if built_helpers >= helper_budget || eng.vals.len() >= 18 || h > eng.limit {
            break;
        }
        if eng.val_to_reg.contains(h) {
            continue;
        }
        // Build h in 1 op if possible from current vals
        let mut found = None;
        let n = eng.vals.len();
        'outer: for i in 0..n {
            for j in i..n {
                let (a, b) = (eng.vals[i], eng.vals[j]);
                for (op, ra, rb) in [
                    (Op::Add, i as u8, j as u8),
                    (Op::Mul, i as u8, j as u8),
                    (Op::Sub, j as u8, i as u8),
                    (Op::Sub, i as u8, j as u8),
                    (Op::Div, j as u8, i as u8),
                    (Op::Div, i as u8, j as u8),
                ] {
                    if evaluate(op, eng.vals[ra as usize], eng.vals[rb as usize], eng.limit) == Some(h) {
                        found = Some((op, ra, rb));
                        break 'outer;
                    }
                }
            }
        }
        if let Some((op, ra, rb)) = found {
            let dst = eng.vals.len() as u8;
            eng.emit_inst(op, ra, rb, dst, h);
            eng.vals.push(h);
            eng.rebuild_map();
            built_helpers += 1;
        }
    }
    let protected_prefix = eng.vals.len().min(10);

    let mut remaining: Vec<u64> = p
        .targets
        .iter()
        .copied()
        .filter(|t| !eng.covered.contains(t))
        .collect();

    // Optionally pre-mine hidden trunks
    let mut trunks = if use_trunks && remaining.len() >= 4 {
        mine_hidden_trunks(p)
    } else {
        Vec::new()
    };

    // Main incremental loop: always emit cheapest reachable target (or high-leverage hidden trunk!)
    while !remaining.is_empty() {
        remaining.retain(|t| !eng.covered.contains(t));
        if remaining.is_empty() {
            break;
        }
        trunks.retain(|x| !eng.val_to_reg.contains(*x));

        let (f1, f1_map, f1_bloom) = eng.build_f1();

        // 1. Check 1-op target closure
        let mut hit_1 = None;
        for &t in &remaining {
            if let Some(idx) = f1_map.get(t) {
                hit_1 = Some((t, f1[idx as usize]));
                break;
            }
        }
        if let Some((_, e)) = hit_1 {
            eng.pin_compute(e.op, e.ra, e.rb, &remaining, protected_prefix)?;
            continue;
        }

        // 2. Check 2-op target closure
        let mut hit_2 = None;
        for &t in &remaining {
            if let Some((f1_idx, op2, r2, r2_first)) = eng.find_2op(t, &f1, &f1_map, &f1_bloom) {
                hit_2 = Some((t, f1_idx, op2, r2, r2_first));
                break;
            }
        }
        if let Some((t, f1_idx, op2, r2, r2_first)) = hit_2 {
            let e1 = f1[f1_idx as usize];
            eng.emit_inst(e1.op, e1.ra, e1.rb, PSC0, e1.val);
            let (a2, b2) = if r2 == 255 {
                (PSC0, PSC0)
            } else if r2_first {
                (r2, PSC0)
            } else {
                (PSC0, r2)
            };
            let slot = eng.pick_pin_slot(&remaining, protected_prefix);
            eng.emit_inst(op2, a2, b2, slot, t);
            if (slot as usize) == eng.vals.len() {
                eng.vals.push(t);
            } else {
                eng.vals[slot as usize] = t;
            }
            eng.rebuild_map();
            continue;
        }

        // 3. Check 1-op or 2-op hidden trunk that immediately unlocks >= 2 targets in <= 2 ops!
        let mut trunk_hit = None;
        for &x in &trunks {
            if let Some(idx) = f1_map.get(x) {
                trunk_hit = Some((x, f1[idx as usize]));
                break;
            }
        }
        if let Some((_, e)) = trunk_hit {
            eng.pin_compute(e.op, e.ra, e.rb, &remaining, protected_prefix)?;
            continue;
        }

        // 4. Check 3-op target closure
        let mut hit_3 = None;
        for &t in &remaining {
            if let Some(steps) = eng.find_3op(t, &f1, &f1_map, &f1_bloom) {
                hit_3 = Some((t, steps));
                break;
            }
        }
        if let Some((t, steps)) = hit_3 {
            let slot = eng.pick_pin_slot(&remaining, protected_prefix);
            for (si, &(op, ra, rb, dst, val)) in steps.iter().enumerate() {
                let real_dst = if si + 1 == steps.len() { slot } else { dst };
                eng.emit_inst(op, ra, rb, real_dst, val);
            }
            if (slot as usize) == eng.vals.len() {
                eng.vals.push(t);
            } else {
                eng.vals[slot as usize] = t;
            }
            eng.rebuild_map();
            continue;
        }

        // 5. Evaluate best Affine Link vs best Smooth-Offset Plan across ALL remaining targets!
        let mut best_aff: Option<(usize, u64, u8, u64, u64, u64, bool)> = None;
        let mut best_sm: Option<(usize, u64, u64, i64, Vec<u64>)> = None;

        for &t in &remaining {
            if let Some((c, reg, m, n, d, sub)) = eng.find_best_affine_link(t, &f1_map, &f1_bloom) {
                if best_aff.is_none_or(|b| c < b.0) {
                    best_aff = Some((c, t, reg, m, n, d, sub));
                }
            }
            if let Some((c, sv, d, mults)) = eng.find_best_smooth_plan(t, &f1_map, &f1_bloom) {
                if best_sm.is_none_or(|b| c < b.0) {
                    best_sm = Some((c, t, sv, d, mults));
                }
            }
        }

        let aff_c = best_aff.map_or(usize::MAX, |b| b.0);
        let sm_c = best_sm.as_ref().map_or(usize::MAX, |b| b.0);
        let best_struct_c = aff_c.min(sm_c);

        // Two-Phase Hybrid Switch!
        // If NO remaining target has a cheap structural link (< two_phase_threshold)
        // and we have >= 5 remaining large targets, switch to Phase 2: 45-reg Bank-MITM!
        if best_struct_c >= two_phase_threshold
            && remaining.len() >= 5
            && remaining.iter().copied().max().unwrap_or(0) > (1u64 << 28)
        {
            if let Some(phase2) = finish_with_phase2_bank(p, &eng.prog, &eng.vals, &remaining, seed)
            {
                return Some(phase2);
            }
        }

        if aff_c <= sm_c && aff_c < 14 {
            let (_, t, reg, m, n, d, sub) = best_aff.unwrap();
            eng.emit_affine_link(t, reg, m, n, d, sub, &remaining, protected_prefix, &f1, &f1_map)?;
            continue;
        }
        if sm_c < 14 {
            let (_, t, sv, d, mults) = best_sm.unwrap();
            eng.emit_smooth_plan(t, sv, d, &mults, &remaining, protected_prefix, &f1, &f1_map)?;
            continue;
        }

        // Fallback for a single remaining hard target: build a temporary BankIndex over current `eng.vals`
        // and solve the smallest remaining target cleanly, then pin it!
        let cur_bank = Bank {
            vals: eng.vals.clone(),
            setup: Vec::new(),
            limit: eng.limit,
        };
        let bidx = BankIndex::build(cur_bank, true);
        let f2_divs = bidx.build_f2_scan_divs(&remaining, 40_000);
        // Try first 4 smallest remaining targets, pick cheapest!
        let mut best_plan_t = None;
        for &t in remaining.iter().take(4) {
            if let Some(pl) = bidx.solve_target(t, 14, &f2_divs, 90, true) {
                let c = pl.cost();
                if best_plan_t.as_ref().is_none_or(|&(bc, _, _)| c < bc) {
                    best_plan_t = Some((c, t, pl));
                }
            }
        }
        if let Some((_, t, pl)) = best_plan_t {
            let mut tmp_insts = Vec::new();
            bidx.emit_plan(&pl, &mut tmp_insts);
            if tmp_insts.is_empty() {
                eng.covered.insert(t);
                continue;
            }
            // Pin result of last instruction!
            let slot = eng.pick_pin_slot(&remaining, protected_prefix);
            if let Some(last) = tmp_insts.last_mut() {
                last.3 = slot;
            }
            for inst in tmp_insts {
                eng.prog.push(inst);
            }
            eng.covered.insert(t);
            if (slot as usize) == eng.vals.len() {
                eng.vals.push(t);
            } else {
                eng.vals[slot as usize] = t;
            }
            eng.rebuild_map();
            continue;
        }

        // Ultimate fallback: Phase 2 Bank-MITM for whatever remains
        if let Some(phase2) = finish_with_phase2_bank(p, &eng.prog, &eng.vals, &remaining, seed) {
            return Some(phase2);
        }
        return None;
    }

    if verify(p, &eng.prog, Coverage::InitialAndWrites).is_ok() {
        Some(compact_program(p, &eng.prog))
    } else {
        None
    }
}

/// Phase 2 for `mixed` puzzles: keep a few small constants already in `cur_vals`,
/// overwrite dead Phase-1 DAG registers in place with a full 45-register Bank-MITM bank,
/// and solve all remaining targets!
fn finish_with_phase2_bank(
    p: &Puzzle,
    prefix_prog: &[Inst],
    cur_vals: &[u64],
    remaining: &[u64],
    seed: u64,
) -> Option<Program> {
    let sub_puzzle = Puzzle {
        id: p.id.clone(),
        starting_values: cur_vals.to_vec(),
        targets: remaining.to_vec(),
        value_limit: p.value_limit,
        family: p.family.clone(),
    };
    let max_b = if remaining.len() >= 14 { 44 } else { 36 };
    // Build a fresh Bank starting from the first `keep` small values in cur_vals (overwriting the rest!)
    let mut best_full: Option<Program> = None;

    for (ai, arch) in [BankArchetype::SqrtFactor, BankArchetype::HybridMulti]
        .iter()
        .enumerate()
    {
        // Construct a bank where we overwrite registers >= keep_n in place!
        let mut bank_vals = cur_vals.to_vec();
        // Keep only the first <= 12 smallest registers untouched; overwrite slots >= keep_n!
        let keep_n = bank_vals.len().min(10);
        // Build desired bank from the kept registers
        let mini_p = Puzzle {
            id: p.id.clone(),
            starting_values: bank_vals[..keep_n].to_vec(),
            targets: remaining.to_vec(),
            value_limit: p.value_limit,
            family: p.family.clone(),
        };
        let b = construct_bank(&mini_p, *arch, max_b.min(MAX_BANK), seed ^ (ai as u64 + 77));
        // Note: construct_bank emits setup writing to r[keep_n..b.vals.len()]!
        // Because prefix_prog already initialized r[0..cur_vals.len()], r[0..keep_n] hold exact mini_p.starting_values!
        // So appending b.setup directly overwrites r[keep_n..b.vals.len()] legally!
        if let Some(sub_prog) = solve_with_bank(&mini_p, b, 90_000, 120, false, true, seed ^ (ai as u64 + 99)) {
            let mut full = prefix_prog.to_vec();
            full.extend(sub_prog);
            if full.len() <= MAX_OPS && verify(p, &full, Coverage::InitialAndWrites).is_ok() {
                let comp = compact_program(p, &full);
                if best_full.as_ref().is_none_or(|bf| comp.len() < bf.len()) {
                    best_full = Some(comp);
                }
            }
        }
        let _ = (&sub_puzzle, &mut bank_vals);
    }
    best_full
}
