//! Generation-4 Grandmaster Engine (Island A + Theorem Lab B Unified):
//! 1. Cost-Aware Belady + 7-Order Min-Pressure Scheduler (`belady_schedule_v4`)
//! 2. Exact Deterministic Miller-Rabin + Brent Pollard-Rho 64-bit Factorizer
//! 3. Theorem 1A+1B+1C Canonical Bilinear Basis + General ACD Hidden Hubs
//!    + Register-Aware 2-Stage Mixed-Radix Perturbation (`solve_bilinear_thm1`, `solve_acd_hubs`)
//! 4. Theorem 4 Free-Bank Recycling (`solve_mixed_thm4`)
//!    + Theorem 2 Full-44-Register Living-Pool Backward Beam + Factorization-First Shift Search
//! 5. Global `D_rem` Cone-MITM (Cost 1..8 + Factorization-First Shift) + Reverse-Dominator
//!    Internal Cone Sweep + 2-Target Shared-Cone Destroy/Repair + Adaptive Hill-or-Jump LNS

use crate::bank_v2::{Bank, BankIndex, MAX_BANK};
use crate::dag::{Dag, Expr, FastBloom, FastDiv, FastU64Map, compact_program, mix64};
use crate::engine::solve_tiny_exact;
use referee::{Coverage, Inst, MAX_OPS, Op, Program, Puzzle, REGISTERS, evaluate, verify};
use std::collections::{HashMap, HashSet, VecDeque};
use std::time::Instant;

// ============================================================================
// 0. NUMBER THEORY PRIMITIVES: GCD, MILLER-RABIN, POLLARD-RHO, BITSET512
// ============================================================================

#[inline]
fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[inline]
fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[inline]
fn lcm_u128(a: u128, b: u128) -> u128 {
    if a == 0 || b == 0 {
        return 0;
    }
    (a / gcd_u128(a, b)).saturating_mul(b)
}

#[inline]
fn mul_mod(a: u64, b: u64, m: u64) -> u64 {
    ((a as u128 * b as u128) % m as u128) as u64
}

#[inline]
fn pow_mod(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut res = 1u64;
    base %= m;
    while exp > 0 {
        if exp & 1 != 0 {
            res = mul_mod(res, base, m);
        }
        base = mul_mod(base, base, m);
        exp >>= 1;
    }
    res
}

/// Deterministic Miller-Rabin primality test exact for ALL u64!
fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    const SMALL: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for &p in &SMALL {
        if n == p {
            return true;
        }
        if n.is_multiple_of(p) {
            return false;
        }
    }
    if n < 37 * 37 {
        return true;
    }
    let mut d = n - 1;
    let mut s = 0u32;
    while d & 1 == 0 {
        d >>= 1;
        s += 1;
    }
    const BASES: [u64; 7] = [2, 325, 9375, 28178, 450775, 9780504, 1795265022];
    'witness: for &a_raw in &BASES {
        let a = a_raw % n;
        if a == 0 {
            continue;
        }
        let mut x = pow_mod(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        for _ in 1..s {
            x = mul_mod(x, x, n);
            if x == n - 1 {
                continue 'witness;
            }
        }
        return false;
    }
    true
}

/// Fast Brent Pollard-Rho with iteration budget (guarantees microsecond worst-case!).
fn pollard_rho_bounded(n: u64, max_steps: usize) -> Option<u64> {
    if n.is_multiple_of(2) {
        return Some(2);
    }
    if is_prime_u64(n) {
        return None;
    }
    for c in [1u64, 3, 7, 11] {
        let mut y = 2u64 % n;
        let mut r = 1usize;
        let mut q = 1u64;
        let mut g = 1u64;
        let mut ys = y;
        let mut x = y;
        let mut steps = 0usize;
        const M: usize = 32;
        while g == 1 && steps < max_steps {
            x = y;
            for _ in 0..r {
                y = (mul_mod(y, y, n) + c) % n;
            }
            let mut k = 0usize;
            while k < r && g == 1 && steps < max_steps {
                ys = y;
                let lim = M.min(r - k);
                for _ in 0..lim {
                    y = (mul_mod(y, y, n) + c) % n;
                    let diff = x.abs_diff(y);
                    q = mul_mod(q, diff, n);
                }
                g = gcd_u64(q, n);
                k += lim;
                steps += lim;
            }
            r <<= 1;
        }
        if g == n {
            g = 1;
            while g == 1 {
                ys = (mul_mod(ys, ys, n) + c) % n;
                g = gcd_u64(x.abs_diff(ys), n);
            }
        }
        if g > 1 && g < n {
            return Some(g);
        }
    }
    None
}

const TRIAL_PRIMES: [u64; 54] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
    101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193,
    197, 199, 211, 223, 227, 229, 233, 239, 241, 251,
];

/// Fast partial-or-full factorization: trial divides <= 251 + bounded Pollard-Rho!
fn factor_fast(mut n: u64, rho_steps: usize) -> Vec<u64> {
    let mut out = Vec::with_capacity(12);
    if n <= 1 {
        return out;
    }
    for &p in &TRIAL_PRIMES {
        if p * p > n {
            break;
        }
        while n.is_multiple_of(p) {
            out.push(p);
            n /= p;
        }
    }
    if n <= 1 {
        return out;
    }
    let mut stack = vec![n];
    while let Some(x) = stack.pop() {
        if x <= 1 {
            continue;
        }
        if x < 257 * 257 || is_prime_u64(x) {
            out.push(x);
            continue;
        }
        if let Some(d) = pollard_rho_bounded(x, rho_steps) {
            stack.push(d);
            stack.push(x / d);
        } else {
            out.push(x);
        }
    }
    out.sort_unstable();
    out
}

/// Full exact factorization for medium integers (e.g. multipliers q <= 5e7).
fn factor_exact(n: u64) -> Vec<u64> {
    factor_fast(n, 2000)
}

/// Enumerate up to `cap` distinct divisors of `n` from its factor list.
fn divisors_from_factors(facs: &[u64], cap: usize) -> Vec<u64> {
    let mut divs = vec![1u64];
    let mut i = 0;
    while i < facs.len() {
        let p = facs[i];
        let mut e = 1usize;
        while i + e < facs.len() && facs[i + e] == p {
            e += 1;
        }
        let cur_len = divs.len();
        let mut pk = 1u64;
        for _ in 0..e {
            pk = pk.saturating_mul(p);
            for j in 0..cur_len {
                if divs.len() >= cap {
                    break;
                }
                if let Some(v) = divs[j].checked_mul(pk) {
                    divs.push(v);
                }
            }
        }
        i += e;
    }
    divs
}

#[derive(Clone, Copy)]
struct BitSet512([u64; 8]);

impl BitSet512 {
    #[inline(always)]
    fn empty() -> Self {
        Self([0u64; 8])
    }
    #[inline(always)]
    fn set(&mut self, idx: usize) {
        if idx < 512 {
            self.0[idx >> 6] |= 1u64 << (idx & 63);
        }
    }
    #[inline(always)]
    fn has(&self, idx: usize) -> bool {
        idx < 512 && ((self.0[idx >> 6] >> (idx & 63)) & 1) != 0
    }
    #[inline(always)]
    fn count(&self) -> usize {
        self.0.iter().map(|w| w.count_ones() as usize).sum()
    }
}

// ============================================================================
// 1. COST-AWARE BELADY + 7-ORDER MIN-PRESSURE SCHEDULER
// ============================================================================

pub fn belady_schedule_v4(p: &Puzzle, raw_exprs: &[(u64, Expr)], max_len: usize) -> Option<Program> {
    let mut dag = Dag::new(p);
    for &(_, e) in raw_exprs {
        dag.push(e);
    }
    if let Some(prog) = dag.schedule() {
        if prog.len() <= max_len && verify(p, &prog, Coverage::InitialAndWrites).is_ok() {
            return Some(prog);
        }
    }

    let mut def_map: HashMap<u64, Expr> = HashMap::with_capacity(raw_exprs.len() * 2);
    let mut order_vals: Vec<u64> = Vec::with_capacity(raw_exprs.len());
    let start_set: HashSet<u64> = p.starting_values.iter().copied().collect();
    for &(v, e) in raw_exprs {
        if !start_set.contains(&v) && !def_map.contains_key(&v) {
            def_map.insert(v, e);
            order_vals.push(v);
        }
    }

    let mut candidate_orders: Vec<Vec<u64>> = Vec::with_capacity(3);
    for mode in [0u8, 1u8, 2u8] {
        if let Some(ord) = dag.min_pressure_order_mode(mode) {
            let vals_ord: Vec<u64> = ord
                .into_iter()
                .map(|idx| dag.node_val(idx))
                .filter(|v| !start_set.contains(v))
                .collect();
            if vals_ord.len() <= max_len {
                candidate_orders.push(vals_ord);
            }
        }
    }
    if candidate_orders.is_empty() {
        let mut needed: HashSet<u64> = HashSet::new();
        let mut stk: Vec<u64> = p.targets.clone();
        while let Some(v) = stk.pop() {
            if !needed.insert(v) {
                continue;
            }
            if let Some(&Expr(_, a, b)) = def_map.get(&v) {
                stk.push(a);
                stk.push(b);
            }
        }
        let live_order: Vec<u64> = order_vals
            .into_iter()
            .filter(|v| needed.contains(v))
            .collect();
        if live_order.len() <= max_len {
            candidate_orders.push(live_order);
        }
    }

    let mut best_prog: Option<Program> = None;
    let mut best_cap = max_len;
    for live_order in candidate_orders {
        if live_order.len() > best_cap {
            continue;
        }
        if let Some(prog) = run_cost_aware_belady(p, &live_order, &def_map, &start_set, best_cap) {
            if prog.len() <= best_cap && verify(p, &prog, Coverage::InitialAndWrites).is_ok() {
                best_cap = prog.len().saturating_sub(1);
                best_prog = Some(prog);
            }
        }
    }
    best_prog
}

fn run_cost_aware_belady(
    p: &Puzzle,
    live_order: &[u64],
    def_map: &HashMap<u64, Expr>,
    start_set: &HashSet<u64>,
    max_len: usize,
) -> Option<Program> {
    let mut use_positions: HashMap<u64, Vec<usize>> = HashMap::with_capacity(live_order.len() * 2);
    for (step, &v) in live_order.iter().enumerate() {
        if let Some(&Expr(_, a, b)) = def_map.get(&v) {
            use_positions.entry(a).or_default().push(step);
            if b != a {
                use_positions.entry(b).or_default().push(step);
            }
        }
    }

    let next_use_after = |val: u64, cur_step: usize| -> usize {
        match use_positions.get(&val) {
            None => usize::MAX,
            Some(list) => {
                let idx = list.partition_point(|&pos| pos <= cur_step);
                if idx < list.len() {
                    list[idx]
                } else {
                    usize::MAX
                }
            }
        }
    };

    let remat_cost = |val: u64, val_reg: &HashMap<u64, u8>| -> u64 {
        if start_set.contains(&val) {
            return 10_000;
        }
        let Some(&Expr(_, a, b)) = def_map.get(&val) else {
            return 10_000;
        };
        let a_in = val_reg.contains_key(&a);
        let b_in = val_reg.contains_key(&b);
        if a_in && b_in {
            return 1;
        }
        let sub_c = |x: u64| -> u64 {
            if val_reg.contains_key(&x) {
                0
            } else if let Some(&Expr(_, xa, xb)) = def_map.get(&x) {
                if val_reg.contains_key(&xa) && val_reg.contains_key(&xb) {
                    1
                } else {
                    3
                }
            } else {
                100
            }
        };
        1 + sub_c(a) + if b == a { 0 } else { sub_c(b) }
    };

    let pick_evict = |reg_val: &[u64; REGISTERS],
                      val_reg: &HashMap<u64, u8>,
                      cur_step: usize,
                      avoid1: u8,
                      avoid2: u8,
                      avoid3: u8|
     -> Option<u8> {
        for r in 0..REGISTERS {
            let ru = r as u8;
            if reg_val[r] == 0 && ru != avoid1 && ru != avoid2 && ru != avoid3 {
                return Some(ru);
            }
        }
        let mut best_r: Option<u8> = None;
        let mut best_score = 0u64;
        for r in 0..REGISTERS {
            let ru = r as u8;
            if ru == avoid1 || ru == avoid2 || ru == avoid3 {
                continue;
            }
            let rv = reg_val[r];
            let nu = next_use_after(rv, cur_step);
            if nu == usize::MAX {
                return Some(ru);
            }
            if start_set.contains(&rv) {
                continue;
            }
            let rc = remat_cost(rv, val_reg);
            if rc >= 100 {
                continue;
            }
            let dist = (nu - cur_step) as u64;
            let sc = (dist * 1024) / (rc * rc).max(1) + 1;
            if sc > best_score {
                best_score = sc;
                best_r = Some(ru);
            }
        }
        best_r
    };

    let mut reg_val = [0u64; REGISTERS];
    let mut val_reg: HashMap<u64, u8> = HashMap::with_capacity(64);
    for (i, &sv) in p.starting_values.iter().enumerate() {
        reg_val[i] = sv;
        val_reg.entry(sv).or_insert(i as u8);
    }

    let mut prog: Vec<Inst> = Vec::with_capacity(live_order.len() + 8);
    let mut covered: HashSet<u64> = p.starting_values.iter().copied().collect();

    fn ensure_resident<F>(
        val: u64,
        cur_step: usize,
        avoid_reg: u8,
        reg_val: &mut [u64; REGISTERS],
        val_reg: &mut HashMap<u64, u8>,
        def_map: &HashMap<u64, Expr>,
        pick_evict: &F,
        prog: &mut Vec<Inst>,
        covered: &mut HashSet<u64>,
        limit: u64,
        max_len: usize,
        depth: usize,
    ) -> Option<u8>
    where
        F: Fn(&[u64; REGISTERS], &HashMap<u64, u8>, usize, u8, u8, u8) -> Option<u8>,
    {
        if let Some(&r) = val_reg.get(&val) {
            if reg_val[r as usize] == val {
                return Some(r);
            }
        }
        if depth > 6 || prog.len() >= max_len {
            return None;
        }
        let &Expr(op, a, b) = def_map.get(&val)?;
        let ra = ensure_resident(
            a,
            cur_step,
            avoid_reg,
            reg_val,
            val_reg,
            def_map,
            pick_evict,
            prog,
            covered,
            limit,
            max_len,
            depth + 1,
        )?;
        let rb = ensure_resident(
            b,
            cur_step,
            ra,
            reg_val,
            val_reg,
            def_map,
            pick_evict,
            prog,
            covered,
            limit,
            max_len,
            depth + 1,
        )?;
        if evaluate(op, reg_val[ra as usize], reg_val[rb as usize], limit)? != val {
            return None;
        }
        let dst = pick_evict(reg_val, val_reg, cur_step, ra, rb, avoid_reg)?;
        let old = reg_val[dst as usize];
        if old != 0 && val_reg.get(&old) == Some(&dst) {
            val_reg.remove(&old);
        }
        reg_val[dst as usize] = val;
        val_reg.insert(val, dst);
        prog.push(Inst(op, ra, rb, dst));
        covered.insert(val);
        Some(dst)
    }

    for (step, &v) in live_order.iter().enumerate() {
        if val_reg.contains_key(&v) && covered.contains(&v) {
            continue;
        }
        if prog.len() >= max_len {
            return None;
        }
        let &Expr(op, a, b) = def_map.get(&v)?;
        let ra = ensure_resident(
            a,
            step,
            u8::MAX,
            &mut reg_val,
            &mut val_reg,
            def_map,
            &pick_evict,
            &mut prog,
            &mut covered,
            p.value_limit,
            max_len,
            0,
        )?;
        let rb = ensure_resident(
            b,
            step,
            ra,
            &mut reg_val,
            &mut val_reg,
            def_map,
            &pick_evict,
            &mut prog,
            &mut covered,
            p.value_limit,
            max_len,
            0,
        )?;
        if evaluate(op, reg_val[ra as usize], reg_val[rb as usize], p.value_limit)? != v {
            return None;
        }
        let dst = if next_use_after(reg_val[ra as usize], step) == usize::MAX {
            ra
        } else if next_use_after(reg_val[rb as usize], step) == usize::MAX {
            rb
        } else {
            pick_evict(&reg_val, &val_reg, step, ra, rb, u8::MAX)?
        };
        let old = reg_val[dst as usize];
        if old != 0 && val_reg.get(&old) == Some(&dst) {
            val_reg.remove(&old);
        }
        reg_val[dst as usize] = v;
        val_reg.insert(v, dst);
        prog.push(Inst(op, ra, rb, dst));
        covered.insert(v);
        if prog.len() > max_len {
            return None;
        }
    }
    Some(prog)
}

// ============================================================================
// 2. THEOREM 1A + 1B + 1C CANONICAL BILINEAR BASIS & GENERAL ACD HUB RECOVERY
// ============================================================================

#[derive(Clone, Debug)]
struct HubCluster {
    h: u64,
    scales: Vec<(usize, u64)>, // (target_idx, integer_scale)
}

/// Stage 1 CF Hub Clustering (Theorem 1A): finds hidden hubs H_c across BOTH
/// bilinear `shared` puzzles AND non-bilinear `multiplicative` puzzles!
fn discover_cf_hubs(targets: &[u64]) -> Vec<HubCluster> {
    let n = targets.len();
    let mut adj: Vec<Vec<(usize, u64, u64, f64)>> = vec![Vec::new(); n];
    for i in 0..n {
        let ti = targets[i];
        if ti < 500 {
            continue;
        }
        for j in (i + 1)..n {
            let tj = targets[j];
            let (mut x, mut y) = (tj, ti);
            let (mut p0, mut q0, mut p1, mut q1) = (0u128, 1u128, 1u128, 0u128);
            let mut best: Option<(f64, u64, u64)> = None;
            while y != 0 {
                let a_cf = (x / y) as u128;
                let rem = x % y;
                x = y;
                y = rem;
                let p2 = a_cf * p1 + p0;
                let q2 = a_cf * q1 + q0;
                if q2 > 300 {
                    break;
                }
                if p2 > 0 && q2 > 0 {
                    let lhs = q2 * (tj as u128);
                    let rhs = p2 * (ti as u128);
                    let err = lhs.abs_diff(rhs);
                    let pv = (err as f64 / ti as f64) * (q2 as f64);
                    if pv < 5e-4 {
                        let h_est =
                            (((ti as f64 / q2 as f64) + (tj as f64 / p2 as f64)) * 0.5).round()
                                as u64;
                        if h_est > 50 {
                            let e1 = (ti as u128).abs_diff(q2 * h_est as u128) as f64;
                            let e2 = (tj as u128).abs_diff(p2 * h_est as u128) as f64;
                            let tol = 50_000.0f64.max(h_est as f64 * 5e-4);
                            if e1.max(e2) < tol && best.is_none_or(|b| pv < b.0) {
                                best = Some((pv, q2 as u64, p2 as u64));
                            }
                        }
                    }
                }
                p0 = p1;
                q0 = q1;
                p1 = p2;
                q1 = q2;
            }
            if let Some((pv, q2, p2)) = best {
                adj[i].push((j, q2, p2, pv));
                adj[j].push((i, p2, q2, pv));
            }
        }
    }

    let mut vis = vec![false; n];
    let mut hubs = Vec::new();
    for i in 0..n {
        if vis[i] {
            continue;
        }
        let mut comp: Vec<(usize, u128, u128)> = vec![(i, 1, 1)];
        let mut q = VecDeque::new();
        q.push_back((i, 1u128, 1u128));
        vis[i] = true;
        while let Some((u, nu, du)) = q.pop_front() {
            let mut nbrs = adj[u].clone();
            nbrs.sort_by(|a, b| a.3.total_cmp(&b.3));
            for (v, qu, pv_m, _) in nbrs {
                if !vis[v] {
                    let nn = nu.saturating_mul(pv_m as u128);
                    let dd = du.saturating_mul(qu as u128);
                    if nn == 0 || dd == 0 || nn > 10u128.pow(24) || dd > 10u128.pow(24) {
                        continue;
                    }
                    let g = gcd_u128(nn, dd);
                    let (rn, rd) = (nn / g, dd / g);
                    vis[v] = true;
                    comp.push((v, rn, rd));
                    q.push_back((v, rn, rd));
                }
            }
        }
        let mut lcm = 1u128;
        let mut ok = true;
        for &(_, _, d) in &comp {
            lcm = lcm_u128(lcm, d);
            if lcm == 0 || lcm > 10u128.pow(18) {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let mut raw_scales: Vec<(usize, u128)> = comp
            .iter()
            .map(|&(idx, num, den)| (idx, (lcm / den).saturating_mul(num)))
            .collect();
        let mut g = 0u128;
        for &(_, s) in &raw_scales {
            g = gcd_u128(g, s);
        }
        if g == 0 {
            continue;
        }
        let scales: Vec<(usize, u64)> = raw_scales
            .drain(..)
            .filter_map(|(idx, s)| {
                let sv = s / g;
                (sv >= 1 && sv <= u64::MAX as u128).then_some((idx, sv as u64))
            })
            .collect();
        if scales.is_empty() {
            continue;
        }
        let mut ests: Vec<f64> = scales
            .iter()
            .map(|&(idx, s)| targets[idx] as f64 / s as f64)
            .collect();
        ests.sort_by(|a, b| a.total_cmp(b));
        let med = ests[ests.len() / 2];
        let mut best_idx = scales[0].0;
        let mut best_sc = scales[0].1;
        let mut found_good = false;
        for &(idx, s) in &scales {
            let err = (targets[idx] as f64 - s as f64 * med).abs();
            let tol = 50_000.0f64.max(s as f64 * 500.0);
            if err < tol && (!found_good || s > best_sc) {
                found_good = true;
                best_idx = idx;
                best_sc = s;
            }
        }
        if !found_good {
            for &(idx, s) in &scales {
                if s > best_sc {
                    best_idx = idx;
                    best_sc = s;
                }
            }
        }
        let h = ((targets[best_idx] as u128 + best_sc as u128 / 2) / best_sc as u128) as u64;
        if h >= 50 {
            hubs.push(HubCluster { h, scales });
        }
    }
    hubs
}

#[inline]
fn match_bilinear_target(t: u64, prod: u64) -> Option<(u64, i64)> {
    if prod < 10_000 || (prod as u128) > (t as u128) * 2 {
        return None;
    }
    let q = ((t as u128 + prod as u128 / 2) / prod as u128) as u64;
    if q < 1 || q > 50_000_000 {
        return None;
    }
    let qp = (q as u128) * (prod as u128);
    let r_i128 = (t as i128) - (qp as i128);
    let ar = r_i128.unsigned_abs();
    if ar > i64::MAX as u128 {
        return None;
    }
    if (ar as f64) / (prod as f64) < 5e-5
        && (ar as f64) / (t as f64) < 5e-5
        && (ar <= 50_000 || (q >= 2 && ar <= 3000u128 * q as u128))
    {
        Some((q, r_i128 as i64))
    } else {
        None
    }
}

/// Full Theorem 1A + 1B Canonical Bilinear Basis Recovery!
/// Returns `(U_basis, assignments: target_idx -> (a, b, q, r))`.
fn recover_bilinear_canonical(
    targets: &[u64],
    hubs: &[HubCluster],
) -> (Vec<u64>, Vec<(usize, usize, usize, u64, i64)>) {
    let mut h_pool: Vec<u64> = Vec::new();
    for hc in hubs {
        if hc.scales.len() >= 2 && hc.h >= 10_000 {
            h_pool.push(hc.h);
        }
    }
    for &t in targets.iter().filter(|&&t| t >= 10_000).take(22) {
        h_pool.push(t);
    }
    h_pool.sort_unstable();
    h_pool.dedup();
    if h_pool.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let mut seed_votes: HashMap<u64, u32> = HashMap::new();
    // 1. Near-squares k*u^2
    for &h in &h_pool {
        for &k in &[1u64, 2, 3, 4, 6] {
            let hk = h / k;
            if hk < 10_000 {
                continue;
            }
            let u = hk.isqrt();
            for uu in [u, u + 1] {
                if uu >= 100 {
                    let err = (h as u128).abs_diff((k as u128) * (uu as u128) * (uu as u128));
                    let tol1 = 5000u128.min((uu / 5) as u128);
                    let tol2 = 1000u128.min((uu / 10) as u128);
                    if err <= tol1 && (k == 1 || err <= tol2) {
                        *seed_votes.entry(uu).or_default() += if k == 1 { 10 } else { 2 };
                    }
                }
            }
        }
    }

    // 2. Pairwise GCD & CF convergents
    for i in 0..h_pool.len() {
        let hi = h_pool[i];
        for j in (i + 1)..h_pool.len() {
            let hj = h_pool[j];
            let g = gcd_u64(hi, hj);
            if (100..=100_000_000).contains(&g) {
                let u1 = hi / g;
                let u2 = hj / g;
                if (100..=100_000_000).contains(&u1) && (100..=100_000_000).contains(&u2) {
                    *seed_votes.entry(g).or_default() += 6;
                    *seed_votes.entry(u1).or_default() += 4;
                    *seed_votes.entry(u2).or_default() += 4;
                }
            }
            if (hj as u128) <= (hi as u128) * 400 {
                let (mut x, mut y) = (hj, hi);
                let (mut p0, mut q0, mut p1, mut q1) = (0u128, 1u128, 1u128, 0u128);
                while y != 0 {
                    let a_cf = (x / y) as u128;
                    let rem = x % y;
                    x = y;
                    y = rem;
                    let p2 = a_cf * p1 + p0;
                    let q2 = a_cf * q1 + q0;
                    if q2 > 5_000_000 {
                        break;
                    }
                    if (100..=5_000_000).contains(&q2) && (100..=5_000_000).contains(&p2) {
                        let uc = (((hi as f64 / q2 as f64) + (hj as f64 / p2 as f64)) * 0.5).round()
                            as u64;
                        if uc >= 100 {
                            let ri = (hi as u128).abs_diff(q2 * uc as u128);
                            let rj = (hj as u128).abs_diff(p2 * uc as u128);
                            if ri <= 100 && rj <= 100 && (ri + rj) < (uc / 50) as u128 {
                                *seed_votes.entry(uc).or_default() += 5;
                                *seed_votes.entry(q2 as u64).or_default() += 3;
                                *seed_votes.entry(p2 as u64).or_default() += 3;
                            }
                        }
                    }
                    p0 = p1;
                    q0 = q1;
                    p1 = p2;
                    q1 = q2;
                }
            }
        }
    }

    // 3. Stage 3 Zero-Square Triangle Formula: U_0 = isqrt(H_a * H_b / H_c)
    let h_tr = &h_pool[..h_pool.len().min(14)];
    for a in 0..h_tr.len() {
        for b in (a + 1)..h_tr.len() {
            let num = (h_tr[a] as u128) * (h_tr[b] as u128);
            for c in 0..h_tr.len() {
                if c == a || c == b {
                    continue;
                }
                let den = h_tr[c] as u128;
                if num < den * 10_000 {
                    continue;
                }
                let qv = num / den;
                if qv > 10u128.pow(16) {
                    continue;
                }
                let u = (qv as u64).isqrt();
                if u < 200 {
                    continue;
                }
                for uu in [u, u + 1] {
                    let va = ((h_tr[a] as u128 + uu as u128 / 2) / uu as u128) as u64;
                    let vb = ((h_tr[b] as u128 + uu as u128 / 2) / uu as u128) as u64;
                    if va >= 100 && vb >= 100 {
                        let e1 = (h_tr[a] as u128).abs_diff(uu as u128 * va as u128);
                        let e2 = (h_tr[b] as u128).abs_diff(uu as u128 * vb as u128);
                        let e3 = (h_tr[c] as u128).abs_diff(va as u128 * vb as u128);
                        if e1 <= 3000u128.min((uu / 10) as u128).min((va / 10) as u128)
                            && e2 <= 3000u128.min((uu / 10) as u128).min((vb / 10) as u128)
                            && e3 <= 3000u128.min((va / 10) as u128).min((vb / 10) as u128)
                        {
                            *seed_votes.entry(uu).or_default() += 8;
                            *seed_votes.entry(va).or_default() += 8;
                            *seed_votes.entry(vb).or_default() += 8;
                        }
                    }
                }
            }
        }
    }
    if seed_votes.is_empty() {
        return (Vec::new(), Vec::new());
    }

    let mut ranked_seeds: Vec<(u32, u64)> = seed_votes.into_iter().map(|(u, w)| (w, u)).collect();
    ranked_seeds.sort_unstable_by(|a, b| b.cmp(a));
    let mut cands: HashSet<u64> = ranked_seeds.into_iter().take(45).map(|(_, u)| u).collect();

    // 2-round cascading quotient closure
    for _ in 0..2 {
        let cur: Vec<u64> = cands.iter().copied().take(32).collect();
        let mut add = Vec::new();
        for u in cur {
            for &h in &h_pool {
                for &k in &[1u64, 2, 3, 4] {
                    let ku = (k as u128) * (u as u128);
                    let v = ((h as u128 + ku / 2) / ku) as u64;
                    if (100..=100_000_000).contains(&v) {
                        let err = (h as u128).abs_diff(ku * v as u128);
                        let tol = 5000u128.min((u / 10) as u128).min((v / 10) as u128);
                        if err <= tol {
                            add.push(v);
                        }
                    }
                }
            }
        }
        cands.extend(add);
    }

    let mut cands_list: Vec<u64> = cands.into_iter().collect();
    cands_list.sort_unstable();

    // Greedy basis selection (up to 6 basis elements)
    let mut chosen: Vec<u64> = Vec::new();
    let mut covered_idx: HashSet<usize> = HashSet::new();
    for _ in 0..6 {
        let mut best_u: Option<u64> = None;
        let mut best_new_cnt = 0usize;
        let mut best_new_idxs: Vec<usize> = Vec::new();
        for &u in &cands_list {
            if chosen.contains(&u) {
                continue;
            }
            let mut prods: Vec<u64> = Vec::with_capacity(chosen.len() + 1);
            if let Some(p0) = u.checked_mul(u) {
                prods.push(p0);
            }
            for &c in &chosen {
                if let Some(pc) = u.checked_mul(c) {
                    prods.push(pc);
                }
            }
            let mut new_idxs = Vec::new();
            for (ti, &t) in targets.iter().enumerate() {
                if covered_idx.contains(&ti) {
                    continue;
                }
                if prods.iter().any(|&pr| match_bilinear_target(t, pr).is_some()) {
                    new_idxs.push(ti);
                }
            }
            if new_idxs.len() > best_new_cnt {
                best_new_cnt = new_idxs.len();
                best_u = Some(u);
                best_new_idxs = new_idxs;
            }
        }
        if let Some(u) = best_u {
            chosen.push(u);
            covered_idx.extend(best_new_idxs);
        } else {
            break;
        }
    }

    let assign_all = |u_list: &[u64]| -> Vec<(usize, usize, usize, u64, i64)> {
        let mut out = Vec::new();
        for (ti, &t) in targets.iter().enumerate() {
            let mut best_m: Option<((u32, u128), usize, usize, u64, i64)> = None;
            for a in 0..u_list.len() {
                for b in a..u_list.len() {
                    let Some(pr) = u_list[a].checked_mul(u_list[b]) else {
                        continue;
                    };
                    if let Some((q, r)) = match_bilinear_target(t, pr) {
                        let r_pre = ((r as f64) / (q as f64)).round() as i128;
                        let r_post = (r as i128) - (q as i128) * r_pre;
                        let sc = (
                            64 - q.leading_zeros(),
                            r_pre.unsigned_abs() + r_post.unsigned_abs(),
                        );
                        if best_m.is_none_or(|bm| sc < bm.0) {
                            best_m = Some((sc, a, b, q, r));
                        }
                    }
                }
            }
            if let Some((_, a, b, q, r)) = best_m {
                out.push((ti, a, b, q, r));
            }
        }
        out
    };

    // Theorem 1B: Canonical GCD Scale Normalization + Deduplication + Redundancy Pruning!
    for _ in 0..3 {
        let cov = assign_all(&chosen);
        let mut changed = false;
        for ui in 0..chosen.len() {
            let mut g = 0u64;
            for &(_, a, b, q, _) in &cov {
                if a == ui && b == ui {
                    let facs = factor_exact(q);
                    let mut s = 1u64;
                    let mut fi = 0;
                    while fi < facs.len() {
                        let pr = facs[fi];
                        let mut e = 1;
                        while fi + e < facs.len() && facs[fi + e] == pr {
                            e += 1;
                        }
                        for _ in 0..(e / 2) {
                            s = s.saturating_mul(pr);
                        }
                        fi += e;
                    }
                    g = gcd_u64(g, s);
                } else if a == ui || b == ui {
                    g = gcd_u64(g, q);
                }
            }
            if g > 1 {
                if let Some(nu) = chosen[ui].checked_mul(g) {
                    if nu <= 100_000_000 {
                        chosen[ui] = nu;
                        changed = true;
                    }
                }
            }
        }
        let mut dedup = Vec::new();
        for u in chosen {
            if !dedup.contains(&u) {
                dedup.push(u);
            }
        }
        chosen = dedup;
        let cov_len = assign_all(&chosen).len();
        let mut keep = Vec::new();
        for ui in 0..chosen.len() {
            if chosen.len() <= 1 {
                keep.push(chosen[ui]);
                continue;
            }
            let mut test_u = Vec::with_capacity(chosen.len() - 1);
            for (j, &val) in chosen.iter().enumerate() {
                if j != ui {
                    test_u.push(val);
                }
            }
            if assign_all(&test_u).len() < cov_len {
                keep.push(chosen[ui]);
            } else {
                changed = true;
            }
        }
        chosen = keep;
        if !changed {
            break;
        }
    }

    // Exact +-5 polish!
    for _ in 0..2 {
        for ui in 0..chosen.len() {
            let cur = chosen[ui];
            let mut best_val = cur;
            let mut best_key: Option<(isize, f64)> = None;
            for d in -5i64..=5i64 {
                let cu = cur as i64 + d;
                if cu < 100 {
                    continue;
                }
                let mut tu = chosen.clone();
                tu[ui] = cu as u64;
                let cmap = assign_all(&tu);
                let tot_sc: f64 = cmap
                    .iter()
                    .map(|&(_, _, _, q, r)| {
                        let rp = ((r as f64) / (q as f64)).round();
                        let rpost = (r as f64) - (q as f64) * rp;
                        (1.0 + rp.abs()).ln() + (1.0 + rpost.abs()).ln()
                    })
                    .sum();
                let key = (-(cmap.len() as isize), tot_sc);
                if best_key.is_none_or(|bk| key.0 < bk.0 || (key.0 == bk.0 && key.1 < bk.1)) {
                    best_key = Some(key);
                    best_val = cu as u64;
                }
            }
            chosen[ui] = best_val;
        }
    }

    let final_cov = assign_all(&chosen);
    (chosen, final_cov)
}

// ============================================================================
// 3. SMART DAG + REGISTER-AWARE 2-STAGE MIXED-RADIX BUILDER (THEOREM 1C + 4)
// ============================================================================

struct SmartDag {
    limit: u64,
    exprs: Vec<(u64, Expr)>,
    vals: Vec<u64>,
    val_set: HashSet<u64>,
}

impl SmartDag {
    fn new(p: &Puzzle) -> Self {
        let mut vals = Vec::with_capacity(256);
        let mut val_set = HashSet::with_capacity(512);
        for &sv in &p.starting_values {
            if val_set.insert(sv) {
                vals.push(sv);
            }
        }
        Self {
            limit: p.value_limit,
            exprs: Vec::with_capacity(256),
            vals,
            val_set,
        }
    }

    fn add_op(&mut self, op: Op, a: u64, b: u64) -> Option<u64> {
        let v = evaluate(op, a, b, self.limit)?;
        if !self.val_set.contains(&a) || !self.val_set.contains(&b) {
            return None;
        }
        if self.val_set.insert(v) {
            self.vals.push(v);
            self.exprs.push((v, Expr(op, a, b)));
        }
        Some(v)
    }

    /// Build any small/medium value using 1-op, 2-op, 3-op MITM, 4-op, then recursive factor/div!
    fn build_value(&mut self, target: u64) -> Option<u64> {
        self.build_value_rec(target, 0)
    }

    fn build_value_rec(&mut self, target: u64, depth: usize) -> Option<u64> {
        if target == 0 || target > self.limit {
            return None;
        }
        if self.val_set.contains(&target) {
            return Some(target);
        }
        if depth > 14 {
            return None;
        }

        let cap = (target.saturating_mul(2)).max(2_000_000);
        let mut sp: Vec<u64> = self.vals.iter().copied().filter(|&v| v <= cap).collect();
        sp.sort_unstable();

        // 1-op direct check
        for &a in &sp {
            if target > a && self.val_set.contains(&(target - a)) {
                return self.add_op(Op::Add, a, target - a);
            }
            if target <= self.limit - a && self.val_set.contains(&(target + a)) {
                return self.add_op(Op::Sub, target + a, a);
            }
            if a > target && self.val_set.contains(&(a - target)) {
                return self.add_op(Op::Sub, a, a - target);
            }
            if a > 0 && target.is_multiple_of(a) && self.val_set.contains(&(target / a)) {
                return self.add_op(Op::Mul, a, target / a);
            }
            if a.is_multiple_of(target) && self.val_set.contains(&(a / target)) {
                return self.add_op(Op::Div, a, a / target);
            }
        }

        // Select up to 52 best pool values for P1
        let sub_sp: Vec<u64> = if sp.len() <= 52 {
            sp.clone()
        } else {
            let sq = target.isqrt();
            let mut s: HashSet<u64> = sp.iter().copied().take(36).collect();
            let mut by_sq = sp.clone();
            by_sq.sort_unstable_by_key(|&x| x.abs_diff(sq));
            s.extend(by_sq.into_iter().take(10));
            let mut by_t = sp.clone();
            by_t.sort_unstable_by_key(|&x| x.abs_diff(target));
            s.extend(by_t.into_iter().take(6));
            let mut v: Vec<u64> = s.into_iter().collect();
            v.sort_unstable();
            v
        };

        let mut p1_list: Vec<(u64, Op, u64, u64)> = Vec::with_capacity(sub_sp.len() * sub_sp.len() * 2);
        let mut p1_map: FastU64Map<u32> = FastU64Map::with_capacity(sub_sp.len() * sub_sp.len() * 2);
        for i in 0..sub_sp.len() {
            let a = sub_sp[i];
            for j in i..sub_sp.len() {
                let b = sub_sp[j];
                let mut add_p1 = |op: Op, x: u64, y: u64| {
                    if let Some(v) = evaluate(op, x, y, self.limit) {
                        if !self.val_set.contains(&v)
                            && p1_map.insert_if_absent(v, p1_list.len() as u32)
                        {
                            p1_list.push((v, op, x, y));
                        }
                    }
                };
                add_p1(Op::Add, a, b);
                add_p1(Op::Mul, a, b);
                if b > a {
                    add_p1(Op::Sub, b, a);
                    if b.is_multiple_of(a) {
                        add_p1(Op::Div, b, a);
                    }
                }
            }
        }

        // 2-op: P1 op sub_sp (plus double/square)
        if target % 2 == 0 {
            if let Some(i) = p1_map.get(target / 2) {
                let (v1, op1, x1, y1) = p1_list[i as usize];
                self.add_op(op1, x1, y1)?;
                return self.add_op(Op::Add, v1, v1);
            }
        }
        let sq = target.isqrt();
        if sq * sq == target {
            if let Some(i) = p1_map.get(sq) {
                let (v1, op1, x1, y1) = p1_list[i as usize];
                self.add_op(op1, x1, y1)?;
                return self.add_op(Op::Mul, v1, v1);
            }
        }
        for &a in &sub_sp {
            if target > a {
                if let Some(i) = p1_map.get(target - a) {
                    let (v1, op1, x1, y1) = p1_list[i as usize];
                    self.add_op(op1, x1, y1)?;
                    return self.add_op(Op::Add, v1, a);
                }
            }
            if target <= self.limit - a {
                if let Some(i) = p1_map.get(target + a) {
                    let (v1, op1, x1, y1) = p1_list[i as usize];
                    self.add_op(op1, x1, y1)?;
                    return self.add_op(Op::Sub, v1, a);
                }
            }
            if a > target {
                if let Some(i) = p1_map.get(a - target) {
                    let (v1, op1, x1, y1) = p1_list[i as usize];
                    self.add_op(op1, x1, y1)?;
                    return self.add_op(Op::Sub, a, v1);
                }
            }
            if a > 1 && target.is_multiple_of(a) {
                if let Some(i) = p1_map.get(target / a) {
                    let (v1, op1, x1, y1) = p1_list[i as usize];
                    self.add_op(op1, x1, y1)?;
                    return self.add_op(Op::Mul, v1, a);
                }
            }
            if a > 1 && a <= self.limit / target {
                if let Some(i) = p1_map.get(target * a) {
                    let (v1, op1, x1, y1) = p1_list[i as usize];
                    self.add_op(op1, x1, y1)?;
                    return self.add_op(Op::Div, v1, a);
                }
            }
        }

        // 3-op: P1 op P1
        for &(v1, op1, x1, y1) in &p1_list {
            if target > v1 {
                if let Some(j) = p1_map.get(target - v1) {
                    let (v2, op2, x2, y2) = p1_list[j as usize];
                    self.add_op(op1, x1, y1)?;
                    self.add_op(op2, x2, y2)?;
                    return self.add_op(Op::Add, v1, v2);
                }
            }
            if target <= self.limit - v1 {
                if let Some(j) = p1_map.get(target + v1) {
                    let (v2, op2, x2, y2) = p1_list[j as usize];
                    self.add_op(op1, x1, y1)?;
                    self.add_op(op2, x2, y2)?;
                    return self.add_op(Op::Sub, v2, v1);
                }
            }
            if v1 > 1 && target.is_multiple_of(v1) {
                if let Some(j) = p1_map.get(target / v1) {
                    let (v2, op2, x2, y2) = p1_list[j as usize];
                    self.add_op(op1, x1, y1)?;
                    self.add_op(op2, x2, y2)?;
                    return self.add_op(Op::Mul, v1, v2);
                }
            }
        }

        // 4-op: (P1 * P1) +/- P0 or (P1 * P0) +/- P1
        if target >= 50 {
            for &(d, opd, xd, yd) in &p1_list {
                if d < 10 || d >= target {
                    continue;
                }
                let q = (target + d / 2) / d;
                if q < 2 {
                    continue;
                }
                let prod = (q as u128) * (d as u128);
                if prod > self.limit as u128 {
                    continue;
                }
                let r = prod.abs_diff(target as u128) as u64;
                let sub = prod > target as u128;
                if r == 0 {
                    if let Some(jq) = p1_map.get(q) {
                        let (_, oq, xq, yq) = p1_list[jq as usize];
                        self.add_op(opd, xd, yd)?;
                        self.add_op(oq, xq, yq)?;
                        return self.add_op(Op::Mul, d, q);
                    }
                } else if self.val_set.contains(&r) {
                    if self.val_set.contains(&q) {
                        self.add_op(opd, xd, yd)?;
                        let pr = self.add_op(Op::Mul, d, q)?;
                        return self.add_op(if sub { Op::Sub } else { Op::Add }, pr, r);
                    }
                    if let Some(jq) = p1_map.get(q) {
                        let (_, oq, xq, yq) = p1_list[jq as usize];
                        self.add_op(opd, xd, yd)?;
                        self.add_op(oq, xq, yq)?;
                        let pr = self.add_op(Op::Mul, d, q)?;
                        return self.add_op(if sub { Op::Sub } else { Op::Add }, pr, r);
                    }
                } else if self.val_set.contains(&q) {
                    if let Some(jr) = p1_map.get(r) {
                        let (_, orp, xr, yr) = p1_list[jr as usize];
                        self.add_op(opd, xd, yd)?;
                        self.add_op(orp, xr, yr)?;
                        let pr = self.add_op(Op::Mul, d, q)?;
                        return self.add_op(if sub { Op::Sub } else { Op::Add }, pr, r);
                    }
                }
            }
        }

        // Check smooth-offset decomposition: target = prod(smooth_factors) +/- d (huge win for U_0..U_3!)
        if target >= 500 && depth <= 2 {
            let mut best_sm: Option<(usize, u64, i64, Vec<u64>)> = None;
            let mut offsets: Vec<i64> = (-48i64..=48i64).collect();
            for &sv in sub_sp.iter().take(16) {
                if sv > 48 && sv < target / 4 && sv <= 2000 {
                    offsets.push(sv as i64);
                    offsets.push(-(sv as i64));
                }
            }
            for d in offsets {
                let sv_i = target as i128 - d as i128;
                if sv_i < 64 || sv_i > self.limit as i128 {
                    continue;
                }
                let mut rem = sv_i as u64;
                let mut chunks: Vec<u64> = Vec::new();
                // Pull largest existing pool divisors first!
                for &pv in sub_sp.iter().rev() {
                    if pv >= 4 && pv <= rem && rem.is_multiple_of(pv) {
                        chunks.push(pv);
                        rem /= pv;
                    }
                }
                if rem > 1 {
                    let mut pfacs = Vec::new();
                    for &pr in &TRIAL_PRIMES[..15] {
                        while rem.is_multiple_of(pr) {
                            pfacs.push(pr);
                            rem /= pr;
                        }
                        if rem == 1 {
                            break;
                        }
                    }
                    if rem > 1 && !self.val_set.contains(&rem) && !p1_map.contains(rem) {
                        continue;
                    }
                    if rem > 1 {
                        chunks.push(rem);
                    }
                    // Greedily merge prime factors into existing pool or P1 chunks!
                    pfacs.sort_unstable_by(|a, b| b.cmp(a));
                    while !pfacs.is_empty() {
                        let mut pr = pfacs.remove(0);
                        let mut k = 0;
                        while k < pfacs.len() {
                            if let Some(cand) = pr.checked_mul(pfacs[k]) {
                                if cand <= self.limit
                                    && (self.val_set.contains(&cand) || p1_map.contains(cand))
                                {
                                    pr = cand;
                                    pfacs.remove(k);
                                    continue;
                                }
                            }
                            k += 1;
                        }
                        chunks.push(pr);
                    }
                }
                let mut est = chunks.len().saturating_sub(1);
                for &ch in &chunks {
                    if self.val_set.contains(&ch) {
                        est += 0;
                    } else if p1_map.contains(ch) {
                        est += 1;
                    } else {
                        est += 2;
                    }
                }
                if d != 0 {
                    let ad = d.unsigned_abs();
                    est += 1 + if self.val_set.contains(&ad) {
                        0
                    } else if p1_map.contains(ad) {
                        1
                    } else {
                        2
                    };
                }
                if est <= 7 && best_sm.as_ref().is_none_or(|b| est < b.0) {
                    best_sm = Some((est, sv_i as u64, d, chunks));
                }
            }
            if let Some((_, _, d, chunks)) = best_sm {
                if !chunks.is_empty() {
                    let mut acc = self.build_value_rec(chunks[0], depth + 1)?;
                    for &ch in &chunks[1..] {
                        let cv = self.build_value_rec(ch, depth + 1)?;
                        acc = self.add_op(Op::Mul, acc, cv)?;
                    }
                    if d == 0 {
                        return Some(acc);
                    }
                    let ad = d.unsigned_abs();
                    let dv = self.build_value_rec(ad, depth + 1)?;
                    return self.add_op(if d > 0 { Op::Add } else { Op::Sub }, acc, dv);
                }
            }
        }

        // Recursive best-divisor reduction (live pool, P1, or exact factor split!)
        enum DivSrc {
            Pool,
            P1(Op, u64, u64),
            Build,
        }
        let mut best: Option<(f64, u64, DivSrc, u64, i64)> = None;
        for &d in &sub_sp {
            if d < 2 || d >= target {
                continue;
            }
            let q = (target + d / 2) / d;
            if q < 1 || q >= target {
                continue;
            }
            let prod = (q as u128) * (d as u128);
            if prod > self.limit as u128 {
                continue;
            }
            let r = (target as i128 - prod as i128) as i64;
            let ar = r.unsigned_abs();
            let r_cost = if ar == 0 {
                0.0
            } else if self.val_set.contains(&ar) {
                1.0
            } else if p1_map.contains(ar) {
                2.0
            } else {
                3.0 + (64 - ar.leading_zeros()) as f64 * 0.22
            };
            let sc = r_cost + (64 - q.leading_zeros()) as f64 * 0.22;
            if best.as_ref().is_none_or(|b| sc < b.0) {
                best = Some((sc, d, DivSrc::Pool, q, r));
            }
        }
        if target > 500 {
            for &(d, opd, xd, yd) in &p1_list {
                if d < 20 || d >= target {
                    continue;
                }
                let q = (target + d / 2) / d;
                if q < 2 || q >= target {
                    continue;
                }
                let prod = (q as u128) * (d as u128);
                if prod > self.limit as u128 {
                    continue;
                }
                let r = (target as i128 - prod as i128) as i64;
                let ar = r.unsigned_abs();
                let r_cost = if ar == 0 {
                    1.0
                } else if self.val_set.contains(&ar) {
                    2.0
                } else if p1_map.contains(ar) {
                    3.0
                } else {
                    continue;
                };
                let sc = r_cost + (64 - q.leading_zeros()) as f64 * 0.22;
                if best.as_ref().is_none_or(|b| sc < b.0) {
                    best = Some((sc, d, DivSrc::P1(opd, xd, yd), q, r));
                }
            }
        }
        // Balanced exact factor split if composite!
        if target >= 64 {
            let facs = factor_fast(target, 400);
            if facs.len() >= 2 {
                let lim_d = target.isqrt().saturating_mul(2);
                let mut d = 1u64;
                for &f in &facs {
                    if d.saturating_mul(f) <= lim_d {
                        d *= f;
                    }
                }
                if d > 1 && d < target {
                    let q = target / d;
                    let sc = 0.5
                        + (64 - d.leading_zeros()) as f64 * 0.22
                        + (64 - q.leading_zeros()) as f64 * 0.22;
                    if best.as_ref().is_none_or(|b| sc < b.0) {
                        best = Some((sc, d, DivSrc::Build, q, 0));
                    }
                }
            }
        }

        let (_, d, src, q, r) = best?;
        match src {
            DivSrc::Pool => {}
            DivSrc::P1(op, x, y) => {
                self.add_op(op, x, y)?;
            }
            DivSrc::Build => {
                self.build_value_rec(d, depth + 1)?;
            }
        }
        self.build_value_rec(q, depth + 1)?;
        let pr = self.add_op(Op::Mul, q, d)?;
        if r == 0 {
            return Some(pr);
        }
        let ar = r.unsigned_abs();
        self.build_value_rec(ar, depth + 1)?;
        self.add_op(if r > 0 { Op::Add } else { Op::Sub }, pr, ar)
    }

    /// Theorem 1C: Register-Aware 2-Stage Mixed-Radix Decomposer!
    /// Finds the cheapest `(mult, add)` step list transforming `base_v -> base_v * step_q + rem`,
    /// searching BOTH standard rounding AND register-aware rounding (`d_i in ±live_pool`)!
    fn best_2stage_reg_aware(
        &self,
        base_v: u64,
        step_q: u64,
        rem: i128,
        small_pool: &[u64],
        p1_small: &FastU64Map<u8>,
    ) -> Option<(f64, Vec<(u64, i64)>)> {
        let val_est = |x: i128| -> f64 {
            let ax = x.unsigned_abs();
            if ax == 0 {
                return 0.0;
            }
            if ax <= u64::MAX as u128 {
                let a64 = ax as u64;
                if self.val_set.contains(&a64) {
                    return 0.95; // 1 op (just the add/sub, constant is FREE!)
                }
                if p1_small.contains(a64) {
                    return 1.95; // 2 ops
                }
                return 2.6 + (64 - a64.leading_zeros()) as f64 * 0.22;
            }
            100.0
        };

        let lim = self.limit as i128;
        let mut best: Option<(f64, Vec<(u64, i64)>)> = None;

        // Option 1a: direct base_v * step_q + rem
        let prod1 = (base_v as i128).saturating_mul(step_q as i128);
        if prod1 > 0 && prod1 <= lim && rem.unsigned_abs() <= i64::MAX as u128 {
            let c = (if step_q == 1 {
                0.0
            } else {
                val_est(step_q as i128) + 0.5
            }) + val_est(rem);
            best = Some((c, vec![(step_q, rem as i64)]));
        }

        // Option 1b: Register-Aware 1-stage `(base_v + d0) * step_q + d1`
        if step_q > 1 {
            let sq_i = step_q as i128;
            let d0_center = if rem >= 0 {
                (rem + sq_i / 2) / sq_i
            } else {
                -(((-rem) + sq_i / 2) / sq_i)
            };
            let mut d0_cands: Vec<i128> = Vec::with_capacity(48);
            for dd in -2i128..=2i128 {
                d0_cands.push(d0_center + dd);
            }
            // Register-aware d0 in ±small_pool near d0_center or exact d1 in ±small_pool!
            for &sv in small_pool.iter().take(36) {
                let svi = sv as i128;
                if (svi - d0_center).abs() <= 4096 {
                    d0_cands.push(svi);
                }
                if (-svi - d0_center).abs() <= 4096 {
                    d0_cands.push(-svi);
                }
                // Check exact d1 = +sv or -sv!
                if (rem - svi) % sq_i == 0 {
                    d0_cands.push((rem - svi) / sq_i);
                }
                if (rem + svi) % sq_i == 0 {
                    d0_cands.push((rem + svi) / sq_i);
                }
            }
            for d0 in d0_cands {
                let d1 = rem - sq_i * d0;
                if d0.unsigned_abs() > i64::MAX as u128 || d1.unsigned_abs() > i64::MAX as u128 {
                    continue;
                }
                let v0 = base_v as i128 + d0;
                if v0 <= 0 || v0 > lim {
                    continue;
                }
                let v1 = v0.saturating_mul(sq_i);
                if v1 <= 0 || v1 > lim || v1 + d1 <= 0 || v1 + d1 > lim {
                    continue;
                }
                let c = val_est(d0) + val_est(sq_i) + 0.5 + val_est(d1);
                if best.as_ref().is_none_or(|b| c < b.0) {
                    best = Some((c, vec![(1, d0 as i64), (step_q, d1 as i64)]));
                }
            }
        }

        // Option 2: Register-Aware 2-Stage Mixed-Radix `((base_v + d0) * f1 + d1) * f2 + d2`!
        if step_q > 3 {
            let facs = factor_exact(step_q);
            if facs.len() >= 2 {
                let divs = divisors_from_factors(&facs, 64);
                for &f2 in &divs {
                    if f2 <= 1 || f2 >= step_q {
                        continue;
                    }
                    let f1 = step_q / f2;
                    let f1i = f1 as i128;
                    let f2i = f2 as i128;

                    let qm_std = if rem >= 0 {
                        (rem + f2i / 2) / f2i
                    } else {
                        -(((-rem) + f2i / 2) / f2i)
                    };
                    let mut qm_cands: Vec<(i128, i128)> = vec![(qm_std, rem - f2i * qm_std)];
                    // Register-aware d2 in ±small_pool (makes d2 FREE = 0 ops to materialize!)
                    for &sv in small_pool.iter().take(28) {
                        let svi = sv as i128;
                        if (rem - svi) % f2i == 0 {
                            qm_cands.push(((rem - svi) / f2i, svi));
                        }
                        if (rem + svi) % f2i == 0 {
                            qm_cands.push(((rem + svi) / f2i, -svi));
                        }
                    }

                    let try_stage2 =
                        |best: &mut Option<(f64, Vec<(u64, i64)>)>, d0: i128, d1: i128, d2: i128| {
                            if d0.unsigned_abs() > i64::MAX as u128
                                || d1.unsigned_abs() > i64::MAX as u128
                                || d2.unsigned_abs() > i64::MAX as u128
                            {
                                return;
                            }
                            let v0 = base_v as i128 + d0;
                            if v0 <= 0 || v0 > lim {
                                return;
                            }
                            let v1p = v0.saturating_mul(f1i);
                            if v1p <= 0 || v1p > lim {
                                return;
                            }
                            let v1 = v1p + d1;
                            if v1 <= 0 || v1 > lim {
                                return;
                            }
                            let v2p = v1.saturating_mul(f2i);
                            if v2p <= 0 || v2p > lim || v2p + d2 <= 0 || v2p + d2 > lim {
                                return;
                            }
                            let c = val_est(d0)
                                + val_est(f1i)
                                + 0.5
                                + val_est(d1)
                                + val_est(f2i)
                                + 0.5
                                + val_est(d2);
                            if best.as_ref().is_none_or(|b| c < b.0) {
                                *best = Some((
                                    c,
                                    vec![(1, d0 as i64), (f1, d1 as i64), (f2, d2 as i64)],
                                ));
                            }
                        };

                    for (q_mid, d2) in qm_cands {
                        try_stage2(&mut best, 0, q_mid, d2);
                        let d0_r = if q_mid >= 0 {
                            (q_mid + f1i / 2) / f1i
                        } else {
                            -(((-q_mid) + f1i / 2) / f1i)
                        };
                        try_stage2(&mut best, d0_r, q_mid - f1i * d0_r, d2);
                        // Register-aware d1 in ±small_pool when f1 >= 2
                        for &sv in small_pool.iter().take(20) {
                            let svi = sv as i128;
                            if (q_mid - svi) % f1i == 0 {
                                try_stage2(&mut best, (q_mid - svi) / f1i, svi, d2);
                            }
                            if (q_mid + svi) % f1i == 0 {
                                try_stage2(&mut best, (q_mid + svi) / f1i, -svi, d2);
                            }
                        }
                        // Option 3: 3-Stage Mixed-Radix `(((base + d0)*fa + da)*fb + d1)*f2 + d2`!
                        if f1 > 3 && q_mid.unsigned_abs() > 200 {
                            let f1_facs = factor_exact(f1);
                            if f1_facs.len() >= 2 {
                                let d1s = divisors_from_factors(&f1_facs, 20);
                                for &fb in &d1s {
                                    if fb <= 1 || fb >= f1 {
                                        continue;
                                    }
                                    let fa = f1 / fb;
                                    let fai = fa as i128;
                                    let fbi = fb as i128;
                                    let q_a = if q_mid >= 0 {
                                        (q_mid + fbi / 2) / fbi
                                    } else {
                                        -(((-q_mid) + fbi / 2) / fbi)
                                    };
                                    let db = q_mid - fbi * q_a;
                                    let d0_a = if q_a >= 0 {
                                        (q_a + fai / 2) / fai
                                    } else {
                                        -(((-q_a) + fai / 2) / fai)
                                    };
                                    let da = q_a - fai * d0_a;
                                    for (dd0, dda) in [(0i128, q_a), (d0_a, da)] {
                                        if dd0.unsigned_abs() > i64::MAX as u128
                                            || dda.unsigned_abs() > i64::MAX as u128
                                            || db.unsigned_abs() > i64::MAX as u128
                                            || d2.unsigned_abs() > i64::MAX as u128
                                        {
                                            continue;
                                        }
                                        let v0 = base_v as i128 + dd0;
                                        if v0 <= 0 || v0 > lim {
                                            continue;
                                        }
                                        let va = v0.saturating_mul(fai) + dda;
                                        if va <= 0 || v0.saturating_mul(fai) > lim || va > lim {
                                            continue;
                                        }
                                        let vb = va.saturating_mul(fbi) + db;
                                        if vb <= 0 || va.saturating_mul(fbi) > lim || vb > lim {
                                            continue;
                                        }
                                        let vc = vb.saturating_mul(f2i) + d2;
                                        if vc <= 0 || vb.saturating_mul(f2i) > lim || vc > lim {
                                            continue;
                                        }
                                        let c = val_est(dd0)
                                            + val_est(fai)
                                            + 0.5
                                            + val_est(dda)
                                            + val_est(fbi)
                                            + 0.5
                                            + val_est(db)
                                            + val_est(f2i)
                                            + 0.5
                                            + val_est(d2);
                                        if best.as_ref().is_none_or(|b| c < b.0) {
                                            best = Some((
                                                c,
                                                vec![
                                                    (1, dd0 as i64),
                                                    (fa, dda as i64),
                                                    (fb, db as i64),
                                                    (f2, d2 as i64),
                                                ],
                                            ));
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        best
    }

    fn build_small_p1_lookup(&self) -> (Vec<u64>, FastU64Map<u8>) {
        let mut sp: Vec<u64> = self
            .vals
            .iter()
            .copied()
            .filter(|&v| v <= 200_000)
            .collect();
        sp.sort_unstable();
        sp.truncate(44);
        let mut p1 = FastU64Map::with_capacity(sp.len() * sp.len() * 2 + 16);
        for i in 0..sp.len() {
            let a = sp[i];
            for j in i..sp.len() {
                let b = sp[j];
                if let Some(v) = evaluate(Op::Add, a, b, self.limit) {
                    p1.insert_if_absent(v, 1);
                }
                if let Some(v) = evaluate(Op::Mul, a, b, self.limit) {
                    p1.insert_if_absent(v, 1);
                }
                if b > a {
                    p1.insert_if_absent(b - a, 1);
                    if b.is_multiple_of(a) {
                        p1.insert_if_absent(b / a, 1);
                    }
                }
            }
        }
        (sp, p1)
    }
}

/// Emit the Bilinear half (or full puzzle!) into `SmartDag`, returning `(dag, u_basis, covered_set)`.
fn build_bilinear_dag_core(
    p: &Puzzle,
    min_cov_frac: f64,
) -> Option<(SmartDag, Vec<u64>, HashSet<usize>)> {
    let hubs = discover_cf_hubs(&p.targets);
    let (u_basis, cov_vec) = recover_bilinear_canonical(&p.targets, &hubs);
    let min_cov = ((p.targets.len() as f64) * min_cov_frac).ceil() as usize;
    if u_basis.is_empty() || cov_vec.len() < min_cov.max(5) {
        return None;
    }

    let mut dag = SmartDag::new(p);
    if !dag.val_set.contains(&1) {
        dag.add_op(Op::Div, p.starting_values[0], p.starting_values[0])?;
    }
    if !dag.val_set.contains(&2) && p.value_limit >= 2 {
        dag.add_op(Op::Add, 1, 1);
    }

    // 1. Pre-mine shared prime/composite multipliers appearing >= 2 times across all q's!
    let mut fac_freq: HashMap<u64, usize> = HashMap::new();
    for &(_, _, _, q, _) in &cov_vec {
        if q > 1 {
            let mut fs = factor_exact(q);
            fs.sort_unstable();
            fs.dedup();
            for f in fs {
                if f > 2 {
                    *fac_freq.entry(f).or_default() += 1;
                }
            }
            *fac_freq.entry(q).or_default() += 1;
        }
    }
    let mut shared_mults: Vec<u64> = fac_freq
        .into_iter()
        .filter_map(|(f, c)| (c >= 2 && f <= 50_000).then_some(f))
        .collect();
    shared_mults.sort_unstable();
    for m in shared_mults.into_iter().take(18) {
        dag.build_value(m);
    }

    // 2. Build canonical U_0..U_{r-1} (only used ones, smallest first!)
    let mut used_u: Vec<usize> = Vec::new();
    for &(_, a, b, _, _) in &cov_vec {
        if !used_u.contains(&a) {
            used_u.push(a);
        }
        if !used_u.contains(&b) {
            used_u.push(b);
        }
    }
    used_u.sort_unstable_by_key(|&ui| u_basis[ui]);
    for ui in used_u {
        dag.build_value(u_basis[ui])?;
    }

    // 3. Group covered targets by hub (a, b) and emit with Register-Aware 2-Stage Mixed-Radix!
    let mut by_hub: HashMap<(usize, usize), Vec<(u64, i64, u64, usize)>> = HashMap::new();
    let mut covered_set: HashSet<usize> = HashSet::new();
    for &(ti, a, b, q, r) in &cov_vec {
        by_hub
            .entry((a, b))
            .or_default()
            .push((q, r, p.targets[ti], ti));
        covered_set.insert(ti);
    }
    let mut hub_keys: Vec<(usize, usize)> = by_hub.keys().copied().collect();
    hub_keys.sort_unstable();

    for (a, b) in hub_keys {
        let h_val = dag.add_op(Op::Mul, u_basis[a], u_basis[b])?;
        let mut items = by_hub.remove(&(a, b)).unwrap();
        items.sort_unstable_by_key(|x| (x.0, x.1.unsigned_abs()));
        let mut hub_exact: Vec<(u64, u64)> = vec![(1, h_val)];

        for i in 0..items.len() {
            let (q, r, t_val, _) = items[i];
            if dag.val_set.contains(&t_val) {
                continue;
            }
            let (small_pool, p1_small) = dag.build_small_p1_lookup();
            let mut best_plan: Option<(f64, u64, u64, bool, Vec<(u64, i64)>)> = None;

            // A. From any exact hub multiple q0 | q
            for &(q0, h0) in &hub_exact {
                if !q.is_multiple_of(q0) {
                    continue;
                }
                let step_q = q / q0;
                if let Some((c, steps)) =
                    dag.best_2stage_reg_aware(h0, step_q, r as i128, &small_pool, &p1_small)
                {
                    if best_plan.as_ref().is_none_or(|bp| c < bp.0) {
                        best_plan = Some((c, h0, q0, true, steps));
                    }
                }
            }
            // B. From any already-built target in this hub via direct diff or exact multiple!
            for &(qp, _, tp, _) in &items {
                if !dag.val_set.contains(&tp) {
                    continue;
                }
                if q == qp {
                    let diff = (t_val as i128) - (tp as i128);
                    if diff.unsigned_abs() <= i64::MAX as u128 {
                        let ad = diff.unsigned_abs() as u64;
                        let c = if dag.val_set.contains(&ad) {
                            0.95
                        } else if p1_small.contains(ad) {
                            1.95
                        } else {
                            2.6 + (64 - ad.leading_zeros()) as f64 * 0.22
                        };
                        if best_plan.as_ref().is_none_or(|bp| c < bp.0) {
                            best_plan = Some((c, tp, q, false, vec![(1, diff as i64)]));
                        }
                    }
                } else if q.is_multiple_of(qp) {
                    let step_q = q / qp;
                    let rem_from_tp = (t_val as i128) - (step_q as i128) * (tp as i128);
                    if let Some((c, steps)) =
                        dag.best_2stage_reg_aware(tp, step_q, rem_from_tp, &small_pool, &p1_small)
                    {
                        if best_plan.as_ref().is_none_or(|bp| c < bp.0) {
                            best_plan = Some((c, tp, q, false, steps));
                        }
                    }
                }
            }

            let (_, mut cur_v, mut acc_q, mut is_exact, steps) = best_plan?;
            for (mult, add) in steps {
                if mult > 1 {
                    dag.build_value(mult)?;
                    cur_v = dag.add_op(Op::Mul, cur_v, mult)?;
                    acc_q = acc_q.saturating_mul(mult);
                    if is_exact && !hub_exact.iter().any(|&(qq, _)| qq == acc_q) {
                        hub_exact.push((acc_q, cur_v));
                    }
                }
                if add != 0 {
                    let aa = add.unsigned_abs();
                    dag.build_value(aa)?;
                    cur_v = dag.add_op(if add > 0 { Op::Add } else { Op::Sub }, cur_v, aa)?;
                    is_exact = false;
                }
            }
            if cur_v != t_val {
                return None;
            }
        }
    }

    Some((dag, u_basis, covered_set))
}

/// Complete Theorem 1A+1B+1C Bilinear Solver for `PlantedDag` (and `Mixed` via Thm 4 recycling!).
pub fn solve_bilinear_thm1(p: &Puzzle, max_len: usize, seed: u64) -> Option<Program> {
    let (mut dag, u_basis, _cov_set) = build_bilinear_dag_core(p, 0.30)?;
    let rem_targets: Vec<u64> = p
        .targets
        .iter()
        .copied()
        .filter(|t| !dag.val_set.contains(t))
        .collect();

    if rem_targets.is_empty() {
        return belady_schedule_v4(p, &dag.exprs, max_len);
    }

    // Try fast affine link from any existing big node for small remaining tails!
    let mut still_rem = Vec::new();
    for &t_val in &rem_targets {
        if dag.val_set.contains(&t_val) {
            continue;
        }
        let mut best_u: Option<(u32, u64, u64, i64)> = None;
        for &b in &dag.vals {
            if b < 1_000_000 || (b as u128) > (t_val as u128) * 2 {
                continue;
            }
            let q = ((t_val as u128 + b as u128 / 2) / b as u128) as u64;
            if (1..=200_000).contains(&q) {
                let r = (t_val as i128) - (q as i128) * (b as i128);
                if r.unsigned_abs() < 100_000 {
                    let sc = (64 - q.leading_zeros()) + (64 - r.unsigned_abs().leading_zeros());
                    if best_u.is_none_or(|bu| sc < bu.0) {
                        best_u = Some((sc, b, q, r as i64));
                    }
                }
            }
        }
        if let Some((_, b, q, r)) = best_u {
            let mut cur = b;
            if q > 1 {
                if dag.build_value(q).is_none() {
                    still_rem.push(t_val);
                    continue;
                }
                if let Some(nv) = dag.add_op(Op::Mul, cur, q) {
                    cur = nv;
                } else {
                    still_rem.push(t_val);
                    continue;
                }
            }
            if r != 0 {
                let ar = r.unsigned_abs();
                if dag.build_value(ar).is_none() {
                    still_rem.push(t_val);
                    continue;
                }
                if dag
                    .add_op(if r > 0 { Op::Add } else { Op::Sub }, cur, ar)
                    .is_none()
                {
                    still_rem.push(t_val);
                    continue;
                }
            }
        } else {
            still_rem.push(t_val);
        }
    }

    if !still_rem.is_empty() {
        // THEOREM 4 FREE-BANK RECYCLING:
        // Hand all already-materialized small/mid/U_i registers to Living-Pool Indep Solver at 0 setup cost!
        finish_dag_with_living_pool(p, &mut dag, &u_basis, &still_rem, max_len, seed)?;
    }

    belady_schedule_v4(p, &dag.exprs, max_len)
}

/// General Stage-1 ACD Hidden-Hub Solver for non-bilinear `multiplicative` DAGs!
pub fn solve_acd_hubs(p: &Puzzle, max_len: usize, seed: u64) -> Option<Program> {
    let hubs = discover_cf_hubs(&p.targets);
    let multi_hubs: Vec<&HubCluster> = hubs.iter().filter(|h| h.scales.len() >= 2).collect();
    let tot_cov: usize = multi_hubs.iter().map(|h| h.scales.len()).sum();
    if tot_cov < 5 {
        return None;
    }

    let mut dag = SmartDag::new(p);
    if !dag.val_set.contains(&1) {
        dag.add_op(Op::Div, p.starting_values[0], p.starting_values[0])?;
    }
    if !dag.val_set.contains(&2) && p.value_limit >= 2 {
        dag.add_op(Op::Add, 1, 1);
    }

    // Pre-build shared multipliers across all hub scales
    let mut fac_freq: HashMap<u64, usize> = HashMap::new();
    for hc in &multi_hubs {
        for &(_, sc) in &hc.scales {
            if sc > 1 {
                let mut fs = factor_exact(sc);
                fs.sort_unstable();
                fs.dedup();
                for f in fs {
                    if f > 2 {
                        *fac_freq.entry(f).or_default() += 1;
                    }
                }
                *fac_freq.entry(sc).or_default() += 1;
            }
        }
    }
    let mut shared: Vec<u64> = fac_freq
        .into_iter()
        .filter_map(|(f, c)| (c >= 2 && f <= 50_000).then_some(f))
        .collect();
    shared.sort_unstable();
    for m in shared.into_iter().take(16) {
        dag.build_value(m);
    }

    for hc in &multi_hubs {
        if dag.exprs.len() >= max_len {
            return None;
        }
        // Build hub H_c (either direct via build_value or smooth-offset)
        let h_val = if hc.h <= 10_000_000 {
            dag.build_value(hc.h)?
        } else {
            // Large hidden hub: synthesize with current living pool!
            if !dag.val_set.contains(&hc.h) {
                if !synthesize_single_into_dag(&mut dag, hc.h, 12) {
                    continue;
                }
            }
            hc.h
        };
        let mut items = hc.scales.clone();
        items.sort_unstable_by_key(|x| x.1);
        let mut hub_exact = vec![(1u64, h_val)];
        for (ti, q) in items {
            let t_val = p.targets[ti];
            if dag.val_set.contains(&t_val) {
                continue;
            }
            let r = (t_val as i128) - (q as i128) * (h_val as i128);
            let (small_pool, p1_small) = dag.build_small_p1_lookup();
            let mut best_plan: Option<(f64, u64, u64, Vec<(u64, i64)>)> = None;
            for &(q0, h0) in &hub_exact {
                if !q.is_multiple_of(q0) {
                    continue;
                }
                if let Some((c, steps)) =
                    dag.best_2stage_reg_aware(h0, q / q0, r, &small_pool, &p1_small)
                {
                    if best_plan.as_ref().is_none_or(|bp| c < bp.0) {
                        best_plan = Some((c, h0, q0, steps));
                    }
                }
            }
            let Some((_, mut cur_v, mut acc_q, steps)) = best_plan else {
                continue;
            };
            let mut ok = true;
            let mut is_ex = true;
            for (mult, add) in steps {
                if mult > 1 {
                    if dag.build_value(mult).is_none() {
                        ok = false;
                        break;
                    }
                    if let Some(nv) = dag.add_op(Op::Mul, cur_v, mult) {
                        cur_v = nv;
                        acc_q = acc_q.saturating_mul(mult);
                        if is_ex {
                            hub_exact.push((acc_q, cur_v));
                        }
                    } else {
                        ok = false;
                        break;
                    }
                }
                if add != 0 {
                    let aa = add.unsigned_abs();
                    if dag.build_value(aa).is_none() {
                        ok = false;
                        break;
                    }
                    if let Some(nv) =
                        dag.add_op(if add > 0 { Op::Add } else { Op::Sub }, cur_v, aa)
                    {
                        cur_v = nv;
                        is_ex = false;
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
            if !ok || cur_v != t_val {
                continue;
            }
        }
    }

    let rem: Vec<u64> = p
        .targets
        .iter()
        .copied()
        .filter(|t| !dag.val_set.contains(t))
        .collect();
    if !rem.is_empty() {
        finish_dag_with_living_pool(p, &mut dag, &[], &rem, max_len, seed)?;
    }
    belady_schedule_v4(p, &dag.exprs, max_len)
}

/// Helper: synthesize a single value into `SmartDag` using BankIndex over best 42 current pool values.
fn synthesize_single_into_dag(dag: &mut SmartDag, target: u64, cap: usize) -> bool {
    if dag.val_set.contains(&target) {
        return true;
    }
    let pool = select_living_pool(&dag.vals, &[], target, 42);
    let b = Bank {
        vals: pool.clone(),
        setup: Vec::new(),
        limit: dag.limit,
    };
    let bidx = BankIndex::build(b, true);
    let f2_divs = bidx.build_f2_scan_divs(&[target], 4_000);
    let Some(plan) = bidx.solve_target(target, cap, &f2_divs, 70, true) else {
        return false;
    };
    let mut insts = Vec::new();
    bidx.emit_plan(&plan, &mut insts);
    replay_insts_into_dag(dag, &pool, &insts)
}

fn replay_insts_into_dag(dag: &mut SmartDag, bank_vals: &[u64], insts: &[Inst]) -> bool {
    let mut vregs = [0u64; REGISTERS];
    for (i, &bv) in bank_vals.iter().enumerate() {
        vregs[i] = bv;
    }
    for &Inst(op, ra, rb, rd) in insts {
        let av = vregs[ra as usize];
        let bv = vregs[rb as usize];
        let Some(v) = dag.add_op(op, av, bv) else {
            return false;
        };
        vregs[rd as usize] = v;
    }
    true
}

/// Select up to `cap` best diverse values from `all_vals` for a 44-register Living Pool:
/// keeps starts, priority basis elements, log-spaced small/mid/large values (no duplicates).
fn select_living_pool(all_vals: &[u64], priority: &[u64], ref_t: u64, cap: usize) -> Vec<u64> {
    let mut pool = Vec::with_capacity(cap);
    let mut seen = HashSet::with_capacity(cap * 2);
    for &v in priority {
        if pool.len() < cap && v > 0 && seen.insert(v) {
            pool.push(v);
        }
    }
    let mut sorted = all_vals.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    for &v in sorted.iter().take(12) {
        if pool.len() < cap && v > 0 && seen.insert(v) {
            pool.push(v);
        }
    }
    let max_b = (ref_t.max(1024).ilog2() * 2 / 3).max(16);
    for bit in 4..=max_b {
        let lo = 1u64 << bit;
        let hi = lo.saturating_mul(2);
        let mut added = 0;
        for &v in &sorted {
            if v >= lo && v < hi && pool.len() < cap && seen.insert(v) {
                pool.push(v);
                added += 1;
                if added >= 2 || pool.len() >= cap {
                    break;
                }
            }
        }
    }
    let sq = ref_t.isqrt();
    sorted.sort_unstable_by_key(|&v| v.abs_diff(sq));
    for v in sorted {
        if pool.len() >= cap {
            break;
        }
        if v > 0 && seen.insert(v) {
            pool.push(v);
        }
    }
    pool
}

// ============================================================================
// 4. THEOREM 2 + THEOREM 4: FULL-44-REG LIVING POOL + FACTORIZATION-FIRST SHIFT
// ============================================================================

/// Theorem 2 Mechanism B + Mechanism A + Theorem 4 Recycling:
/// Finishes all remaining independent targets in `dag` using:
/// - Full 44-reg Living Pool (recycled from DAG half or dynamically grown from 0 upfront ops!)
/// - Differential Chaining from closest already-built target `T_prev`
/// - Factorization-First Shift Search: trial-div + Pollard-Rho on all `~88` shifts `N ± b_k`
///   extracting 13..24-bit divisors `d in P_1 ∪ P_2`!
fn finish_dag_with_living_pool(
    _p: &Puzzle,
    dag: &mut SmartDag,
    priority_vals: &[u64],
    rem_targets: &[u64],
    max_len: usize,
    _seed: u64,
) -> Option<()> {
    let mut remaining: Vec<u64> = rem_targets
        .iter()
        .copied()
        .filter(|t| !dag.val_set.contains(t))
        .collect();
    remaining.sort_unstable();

    let mut cached_idx: Option<(Vec<u64>, BankIndex, Vec<(FastDiv, u32)>)> = None;
    let mut since_rebuild = 99usize;

    while !remaining.is_empty() {
        if dag.exprs.len() + remaining.len() >= max_len {
            return None;
        }
        // Rebuild BankIndex every 3 targets (3x faster while still growing the living pool!)
        if cached_idx.is_none() || since_rebuild >= 3 {
            let ref_t = remaining[remaining.len() / 2];
            let pool = select_living_pool(&dag.vals, priority_vals, ref_t, MAX_BANK.min(42));
            let b = Bank {
                vals: pool.clone(),
                setup: Vec::new(),
                limit: dag.limit,
            };
            let bidx = BankIndex::build(b, true);
            let f2_divs = bidx.build_f2_scan_divs(&remaining, 4_000);
            cached_idx = Some((pool, bidx, f2_divs));
            since_rebuild = 0;
        }
        let (pool, bidx, f2_divs) = cached_idx.as_ref().unwrap();

        // Pick at most 2 candidate targets: remaining[0] AND the target with smallest gap to any existing big value!
        let mut cand_indices = vec![0usize];
        let mut best_gap_ti: Option<(u64, usize)> = None;
        for (ti, &t) in remaining.iter().enumerate().skip(1) {
            for &av in &dag.vals {
                if av >= t / 4 && av != t {
                    let g = t.abs_diff(av);
                    if g < t / 4 && best_gap_ti.is_none_or(|bg| g < bg.0) {
                        best_gap_ti = Some((g, ti));
                    }
                }
            }
        }
        if let Some((_, ti)) = best_gap_ti {
            cand_indices.push(ti);
        }

        let mut best_choice: Option<(usize, usize, Option<(u64, bool)>, Vec<Inst>)> = None;
        for ti in cand_indices {
            let t = remaining[ti];
            let mut best_for_t: Option<(usize, Option<(u64, bool)>, Vec<Inst>)> = None;
            if let Some((c, insts)) = solve_val_living_pool(bidx, t, 12, f2_divs) {
                best_for_t = Some((c, None, insts));
            }
            // Closest differential anchor in dag.vals
            let mut best_anc: Option<(u64, u64, bool)> = None;
            for &av in &dag.vals {
                if av >= t / 8 && av != t {
                    let diff = t.abs_diff(av);
                    if diff < t / 2 && best_anc.is_none_or(|ba| diff < ba.0) {
                        best_anc = Some((diff, av, t < av));
                    }
                }
            }
            if let Some((diff, av, is_sub)) = best_anc {
                let cap_d = best_for_t.as_ref().map_or(11, |x| x.0.saturating_sub(1));
                if cap_d > 1 {
                    if let Some((cd, insts_d)) = solve_val_living_pool(bidx, diff, cap_d, f2_divs) {
                        if cd + 1 < best_for_t.as_ref().map_or(usize::MAX, |x| x.0) {
                            best_for_t = Some((cd + 1, Some((av, is_sub)), insts_d));
                        }
                    }
                }
            }
            if let Some((c, anc, insts)) = best_for_t {
                if best_choice.as_ref().is_none_or(|bc| c < bc.0) {
                    best_choice = Some((c, ti, anc, insts));
                }
            }
        }

        let Some((_, ti, anc_opt, insts)) = best_choice else {
            let t = remaining[0];
            let (_, insts) = solve_val_living_pool(bidx, t, 18, f2_divs)?;
            if !replay_insts_into_dag(dag, pool, &insts) {
                return None;
            }
            remaining.remove(0);
            since_rebuild += 1;
            continue;
        };

        let t = remaining.remove(ti);
        if !replay_insts_into_dag(dag, pool, &insts) {
            return None;
        }
        if let Some((av, is_sub)) = anc_opt {
            let diff = t.abs_diff(av);
            dag.add_op(if is_sub { Op::Sub } else { Op::Add }, av, diff)?;
        }
        if !dag.val_set.contains(&t) {
            return None;
        }
        since_rebuild += 1;
    }
    Some(())
}

/// Fast Living-Pool + Factorization-First Shift solver (50x faster than v4.0!)
fn solve_val_living_pool(
    bidx: &BankIndex,
    val: u64,
    cap: usize,
    f2_divs: &[(FastDiv, u32)],
) -> Option<(usize, Vec<Inst>)> {
    let mut best_cost = cap;
    let mut best_insts: Option<Vec<Inst>> = None;

    if let Some(plan) = bidx.solve_target(val, best_cost, f2_divs, 48, true) {
        let c = plan.cost();
        if c < best_cost {
            let mut tmp = Vec::with_capacity(c);
            bidx.emit_plan(&plan, &mut tmp);
            best_cost = c;
            best_insts = Some(tmp);
        }
    }

    // Fast Factorization-First Shift Search: top 16 shifts, rho_steps=45, top 4 shrunken quotients!
    if val >= (1u64 << 30) && best_cost > 5 {
        let limit = bidx.bank.limit;
        let mut shifts: Vec<(u64, Option<(u8, bool)>)> = Vec::with_capacity(34);
        shifts.push((val, None));
        for (ri, &bv) in bidx.bank.vals.iter().enumerate().take(16) {
            if val > bv {
                shifts.push((val - bv, Some((ri as u8, false))));
            }
            if val <= limit - bv {
                shifts.push((val + bv, Some((ri as u8, true))));
            }
        }

        let mut hit_quots: Vec<(usize, u64, crate::bank_v2::FwdExpr, Option<(u8, bool)>)> = Vec::new();
        for &(sv, sh_opt) in &shifts {
            let sh_c = usize::from(sh_opt.is_some());
            if sh_c + 3 >= best_cost {
                continue;
            }
            let facs = factor_fast(sv, 45);
            if facs.len() < 2 {
                continue;
            }
            let divs = divisors_from_factors(&facs, 64);
            for d in divs {
                if d < 2048 || d >= sv {
                    continue;
                }
                if let Some(d_expr) = bidx.lookup_le2(d) {
                    let base = d_expr.cost() + 1 + sh_c;
                    if base + 1 < best_cost {
                        hit_quots.push((base, sv / d, d_expr, sh_opt));
                    }
                }
            }
        }
        hit_quots.sort_unstable_by_key(|x| (x.1, x.0));
        hit_quots.dedup_by_key(|x| (x.1, x.0));
        for (base, q, d_expr, sh_opt) in hit_quots.into_iter().take(4) {
            if base >= best_cost {
                continue;
            }
            let rem_cap = best_cost - base;
            if let Some(q_plan) = bidx.solve_target(q, rem_cap, &[], if rem_cap >= 5 { 24 } else { 0 }, rem_cap >= 4) {
                let tot = base + q_plan.cost();
                if tot < best_cost {
                    let mut tmp = Vec::with_capacity(tot);
                    bidx.emit_plan(&q_plan, &mut tmp);
                    let rq = match q_plan {
                        crate::bank_v2::TargetPlan::Fwd(crate::bank_v2::FwdExpr::F0(r)) => r,
                        _ => 44,
                    };
                    let rd = bidx.emit_fwd(d_expr, 45, 46, &mut tmp);
                    tmp.push(Inst(Op::Mul, rq, rd, 44));
                    if let Some((rb, is_sub)) = sh_opt {
                        tmp.push(Inst(if is_sub { Op::Sub } else { Op::Add }, 44, rb, 44));
                    }
                    if tmp.len() < best_cost {
                        best_cost = tmp.len();
                        best_insts = Some(tmp);
                    }
                }
            }
        }
    }

    best_insts.map(|insts| (best_cost, insts))
}

// ============================================================================
// 5. NUCLEAR GLOBAL `D_rem` CONE-MITM + REV-DOM + 2-TARGET CONE + FACTOR LNS
// ============================================================================

#[derive(Clone, Copy)]
struct DF1 {
    val: u64,
    op: Op,
    a: u16,
    b: u16,
}

struct DagMitmIndex {
    limit: u64,
    n_starts: usize,
    vals: Vec<u64>,
    defs: Vec<Option<(Op, u16, u16)>>,
    val_to_id: FastU64Map<u16>,
    live_lo: Vec<usize>,
    live_hi: Vec<usize>,
    f0_sorted: Vec<(u64, u16)>,
    f0_divs: Vec<(FastDiv, u16)>,
    mod_f0: Vec<Vec<(u64, u16)>>,
    f1: Vec<DF1>,
    f1_map: FastU64Map<u32>,
    f1_bloom: FastBloom,
    f1_sorted: Vec<(u64, u32)>,
    f1_divs_top: Vec<(FastDiv, u32)>,
    max_f0: u64,
    max_f1: u64,
}

impl DagMitmIndex {
    fn build(p: &Puzzle, prog: &[Inst]) -> Option<Self> {
        let mut vals: Vec<u64> = Vec::with_capacity(prog.len() + p.starting_values.len());
        let mut defs: Vec<Option<(Op, u16, u16)>> = Vec::with_capacity(prog.len() + p.starting_values.len());
        let mut val_to_id: FastU64Map<u16> = FastU64Map::with_capacity((prog.len() + 16) * 2);
        let mut live_lo: Vec<usize> = Vec::new();
        let mut live_hi: Vec<usize> = Vec::new();

        let mut regs = [0u16; REGISTERS];
        for (i, &sv) in p.starting_values.iter().enumerate() {
            let id = if let Some(ex) = val_to_id.get(sv) {
                ex
            } else {
                let nid = vals.len() as u16;
                vals.push(sv);
                defs.push(None);
                live_lo.push(0);
                live_hi.push(0);
                val_to_id.insert(sv, nid);
                nid
            };
            regs[i] = id;
        }
        let n_starts = vals.len();

        for (pc, &Inst(op, ra, rb, rd)) in prog.iter().enumerate() {
            let ia = regs[ra as usize];
            let ib = regs[rb as usize];
            let v = evaluate(op, vals[ia as usize], vals[ib as usize], p.value_limit)?;
            live_hi[ia as usize] = pc + 1;
            live_hi[ib as usize] = pc + 1;
            let id = if let Some(ex) = val_to_id.get(v) {
                ex
            } else {
                let nid = vals.len() as u16;
                if nid >= 510 {
                    return None;
                }
                vals.push(v);
                defs.push(Some((op, ia, ib)));
                live_lo.push(pc + 1);
                live_hi.push(pc + 1);
                val_to_id.insert(v, nid);
                nid
            };
            regs[rd as usize] = id;
        }

        let n = vals.len();
        let mut f0_sorted: Vec<(u64, u16)> = vals
            .iter()
            .enumerate()
            .map(|(i, &v)| (v, i as u16))
            .collect();
        f0_sorted.sort_unstable_by_key(|&(v, _)| v);
        let max_f0 = f0_sorted.last().map_or(0, |x| x.0);

        let mut f0_divs: Vec<(FastDiv, u16)> = vals
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| (v >= 2).then(|| (FastDiv::new(v), i as u16)))
            .collect();
        f0_divs.sort_unstable_by(|a, b| b.0.d.cmp(&a.0.d));

        // Precompute mod_f0 for O(log N) exact multi-step backward divisibility beam over ALL ~250 nodes!
        let mut mod_f0: Vec<Vec<(u64, u16)>> = Vec::with_capacity(f0_divs.len());
        for &(fd, _) in &f0_divs {
            if fd.d <= 10_000_000_000 {
                let mut m0: Vec<(u64, u16)> = vals
                    .iter()
                    .enumerate()
                    .map(|(j, &vj)| (fd.rem(vj), j as u16))
                    .collect();
                m0.sort_unstable();
                mod_f0.push(m0);
            } else {
                mod_f0.push(Vec::new());
            }
        }

        let limit = p.value_limit;
        let est = (n * n * 2).min(180_000);
        let mut f1: Vec<DF1> = Vec::with_capacity(est);
        let mut f1_map: FastU64Map<u32> = FastU64Map::with_capacity(est);
        let mut max_f1 = 0u64;

        // Iterate in topological order so earliest-defined (a, b) win collisions!
        for i in 0..n {
            let va = vals[i];
            for j in i..n {
                let vb = vals[j];
                let mut push_f1 = |op: Op, a: u16, b: u16, x: u64, y: u64| {
                    if let Some(v) = evaluate(op, x, y, limit) {
                        if !val_to_id.contains(v) && f1_map.insert_if_absent(v, f1.len() as u32) {
                            f1.push(DF1 { val: v, op, a, b });
                            if v > max_f1 {
                                max_f1 = v;
                            }
                        }
                    }
                };
                push_f1(Op::Add, i as u16, j as u16, va, vb);
                push_f1(Op::Mul, i as u16, j as u16, va, vb);
                if va > vb {
                    push_f1(Op::Sub, i as u16, j as u16, va, vb);
                    if va.is_multiple_of(vb) {
                        push_f1(Op::Div, i as u16, j as u16, va, vb);
                    }
                } else if vb > va {
                    push_f1(Op::Sub, j as u16, i as u16, vb, va);
                    if vb.is_multiple_of(va) {
                        push_f1(Op::Div, j as u16, i as u16, vb, va);
                    }
                }
            }
        }

        let mut f1_bloom = FastBloom::new(f1.len().max(64));
        let mut f1_sorted = Vec::with_capacity(f1.len());
        let mut div_cands: Vec<(u64, u32)> = Vec::new();
        for (idx, e) in f1.iter().enumerate() {
            f1_bloom.insert(e.val);
            f1_sorted.push((e.val, idx as u32));
            if e.val >= 256 && e.val <= 100_000_000 {
                div_cands.push((e.val, idx as u32));
            }
        }
        f1_sorted.sort_unstable_by_key(|&(v, _)| v);

        // Select up to 15,000 well-spaced medium F1 divisors (preferring 10^4..10^7 for max bit chop!)
        if div_cands.len() > 15_000 {
            div_cands.select_nth_unstable_by_key(15_000, |&(v, _)| {
                let b = 64 - v.leading_zeros();
                let dist = b.abs_diff(19);
                (dist, if v % 2 == 0 { 1 } else { 0 })
            });
            div_cands.truncate(15_000);
        }
        let f1_divs_top: Vec<(FastDiv, u32)> = div_cands
            .into_iter()
            .map(|(v, idx)| (FastDiv::new(v), idx))
            .collect();

        Some(Self {
            limit,
            n_starts,
            vals,
            defs,
            val_to_id,
            live_lo,
            live_hi,
            f0_sorted,
            f0_divs,
            mod_f0,
            f1,
            f1_map,
            f1_bloom,
            f1_sorted,
            f1_divs_top,
            max_f0,
            max_f1,
        })
    }

    #[inline(always)]
    fn lookup_f0(&self, v: u64, forb: &BitSet512) -> Option<u16> {
        if v <= self.max_f0 {
            if let Some(id) = self.val_to_id.get(v) {
                if !forb.has(id as usize) {
                    return Some(id);
                }
            }
        }
        None
    }

    #[inline(always)]
    fn lookup_f1(&self, v: u64, forb: &BitSet512) -> Option<u32> {
        if v <= self.max_f1 && self.f1_bloom.might_contain(v) {
            if let Some(idx) = self.f1_map.get(v) {
                let e = self.f1[idx as usize];
                if !forb.has(e.a as usize) && !forb.has(e.b as usize) {
                    return Some(idx);
                }
            }
        }
        None
    }

    /// Compute exclusive cone of a set of target nodes `drop_ids`:
    /// returns `(cone_bitset, cone_size)`.
    fn exclusive_cone(&self, targets: &[u64], drop_ids: &BitSet512) -> (BitSet512, usize) {
        let mut keep = BitSet512::empty();
        let mut stk: Vec<u16> = Vec::with_capacity(64);
        for &t in targets {
            if let Some(id) = self.val_to_id.get(t) {
                if !drop_ids.has(id as usize) && !keep.has(id as usize) {
                    keep.set(id as usize);
                    stk.push(id);
                }
            }
        }
        while let Some(u) = stk.pop() {
            if let Some((_, a, b)) = self.defs[u as usize] {
                if !keep.has(a as usize) {
                    keep.set(a as usize);
                    stk.push(a);
                }
                if !keep.has(b as usize) {
                    keep.set(b as usize);
                    stk.push(b);
                }
            }
        }
        let mut cone = BitSet512::empty();
        let mut cnt = 0usize;
        for id in self.n_starts..self.vals.len() {
            if !keep.has(id) {
                cone.set(id);
                cnt += 1;
            }
        }
        (cone, cnt)
    }

    /// Compute Reverse-Dominator Cone of an internal node `u_id`:
    /// Returns `(cone_to_remove, forbidden_to_use, cone_size)` where:
    /// - `cone_to_remove`: `u_id` + all ancestors ONLY needed to compute `u_id`
    /// - `forbidden_to_use`: `cone_to_remove` UNION all descendants of `u_id` (prevents cycles!).
    fn rev_dom_cone(&self, targets: &[u64], u_id: u16) -> (BitSet512, BitSet512, usize) {
        let n = self.vals.len();
        // 1. Mark all descendants of u_id (including u_id) via forward adjacency
        let mut desc = BitSet512::empty();
        desc.set(u_id as usize);
        for id in (u_id as usize + 1)..n {
            if let Some((_, a, b)) = self.defs[id] {
                if desc.has(a as usize) || desc.has(b as usize) {
                    desc.set(id);
                }
            }
        }
        // 2. Mark nodes reachable from targets WITHOUT traversing through u_id's inputs!
        let mut keep = BitSet512::empty();
        let mut stk: Vec<u16> = Vec::with_capacity(64);
        for &t in targets {
            if let Some(id) = self.val_to_id.get(t) {
                if !keep.has(id as usize) {
                    keep.set(id as usize);
                    stk.push(id);
                }
            }
        }
        while let Some(v) = stk.pop() {
            if v == u_id {
                continue; // Stop at u_id! Its inputs are NOT kept unless reached by another path!
            }
            if let Some((_, a, b)) = self.defs[v as usize] {
                if !keep.has(a as usize) {
                    keep.set(a as usize);
                    stk.push(a);
                }
                if !keep.has(b as usize) {
                    keep.set(b as usize);
                    stk.push(b);
                }
            }
        }
        let mut cone = BitSet512::empty();
        let mut forb = desc;
        let mut cnt = 0usize;
        for id in self.n_starts..n {
            if id == u_id as usize || !keep.has(id) {
                cone.set(id);
                forb.set(id);
                cnt += 1;
            }
        }
        (cone, forb, cnt)
    }
}

#[derive(Clone)]
struct MitmCand {
    cost: usize,
    span_pen: u64,
    exprs: Vec<(u64, Expr)>,
}

struct CandBuf {
    cands: Vec<MitmCand>,
    cap: usize, // strictly < cap wanted (or <= cap on jump)
    max_keep: usize,
    seen_hashes: HashSet<u64>,
}

impl CandBuf {
    fn new(cap: usize, max_keep: usize) -> Self {
        Self {
            cands: Vec::with_capacity(max_keep + 2),
            cap,
            max_keep,
            seen_hashes: HashSet::with_capacity(64),
        }
    }

    fn push(&mut self, idx: &DagMitmIndex, forb: &BitSet512, target_v: u64, raw: &[(u64, Expr)]) {
        if raw.is_empty() || raw.last().unwrap().0 != target_v {
            return;
        }
        // Compute exact number of new unique ops not already in legal F0, plus lifetime span penalty!
        let mut exprs: Vec<(u64, Expr)> = Vec::with_capacity(raw.len());
        let mut local_seen: Vec<u64> = Vec::with_capacity(raw.len());
        let mut min_hi = usize::MAX;
        let mut max_lo = 0usize;
        let mut h = 0u64;

        for &(v, e) in raw {
            if idx.lookup_f0(v, forb).is_some() || local_seen.contains(&v) {
                continue;
            }
            if evaluate(e.0, e.1, e.2, idx.limit) != Some(v) {
                return;
            }
            // Check operand lifetimes for F0 operands
            for opv in [e.1, e.2] {
                if let Some(id) = idx.lookup_f0(opv, forb) {
                    if (id as usize) >= idx.n_starts {
                        min_hi = min_hi.min(idx.live_hi[id as usize]);
                        max_lo = max_lo.max(idx.live_lo[id as usize]);
                    }
                } else if !local_seen.contains(&opv) {
                    return;
                }
            }
            h ^= mix64(v ^ ((e.1).wrapping_mul(31)));
            local_seen.push(v);
            exprs.push((v, e));
        }

        let cost = exprs.len();
        if cost == 0 || cost >= self.cap {
            return;
        }
        if !self.seen_hashes.insert(h) {
            return;
        }
        // Span penalty = how much operand live intervals fail to overlap (0 = all simultaneously live!)
        let span_pen = max_lo.saturating_sub(min_hi) as u64;
        self.cands.push(MitmCand {
            cost,
            span_pen,
            exprs,
        });
        if self.cands.len() > self.max_keep * 2 {
            self.cands
                .sort_unstable_by_key(|c| (c.cost, c.span_pen));
            self.cands.truncate(self.max_keep);
            // Only tighten cap once we have >= 8 diverse candidates at strictly lower cost!
            if self.cands.len() >= 8 {
                let eighth = self.cands[7].cost;
                if eighth + 1 < self.cap {
                    self.cap = eighth + 1;
                }
            }
        }
    }

    fn finish(mut self) -> Vec<MitmCand> {
        self.cands.sort_unstable_by_key(|c| (c.cost, c.span_pen));
        self.cands.truncate(self.max_keep);
        self.cands
    }
}

#[inline]
fn f1_expr(idx: &DagMitmIndex, i: u32) -> (u64, Expr) {
    let e = idx.f1[i as usize];
    (e.val, Expr(e.op, idx.vals[e.a as usize], idx.vals[e.b as usize]))
}

/// Core Multi-Template `D_rem` MITM Solver for ANY target/node value `target_v`!
/// Checks Cost 1..8 templates + Factorization-First Shift Search!
fn find_mitm_candidates(
    idx: &DagMitmIndex,
    target_v: u64,
    forb: &BitSet512,
    cost_cap: usize, // strictly < cost_cap!
    allow_deep: bool,
) -> Vec<MitmCand> {
    let mut buf = CandBuf::new(cost_cap, 16);
    if cost_cap <= 1 {
        return Vec::new();
    }
    let limit = idx.limit;

    // 1. Cost 1: F1
    if let Some(i1) = idx.lookup_f1(target_v, forb) {
        buf.push(idx, forb, target_v, &[f1_expr(idx, i1)]);
        if buf.cands.len() >= 1 {
            return buf.finish();
        }
    }
    if buf.cap <= 2 {
        return buf.finish();
    }

    // Helper: emit `v = F1` (1 op) or `v = F1 op F0` (2 ops) appended onto `prefix`
    let try_le2_prefix =
        |v: u64,
         max_c: usize,
         suffix: &[(u64, Expr)],
         buf: &mut CandBuf| {
            if max_c == 0 {
                return;
            }
            if let Some(i1) = idx.lookup_f1(v, forb) {
                let mut seq = Vec::with_capacity(1 + suffix.len());
                seq.push(f1_expr(idx, i1));
                seq.extend_from_slice(suffix);
                buf.push(idx, forb, target_v, &seq);
            }
            if max_c < 2 {
                return;
            }
            if v % 2 == 0 {
                if let Some(i1) = idx.lookup_f1(v / 2, forb) {
                    let e1 = f1_expr(idx, i1);
                    let mut seq = Vec::with_capacity(2 + suffix.len());
                    seq.push(e1);
                    seq.push((v, Expr(Op::Add, e1.0, e1.0)));
                    seq.extend_from_slice(suffix);
                    buf.push(idx, forb, target_v, &seq);
                }
            }
            let sq = v.isqrt();
            if sq * sq == v {
                if let Some(i1) = idx.lookup_f1(sq, forb) {
                    let e1 = f1_expr(idx, i1);
                    let mut seq = Vec::with_capacity(2 + suffix.len());
                    seq.push(e1);
                    seq.push((v, Expr(Op::Mul, e1.0, e1.0)));
                    seq.extend_from_slice(suffix);
                    buf.push(idx, forb, target_v, &seq);
                }
            }
            for &(bv, bid) in &idx.f0_sorted {
                if forb.has(bid as usize) {
                    continue;
                }
                if v > bv {
                    if let Some(i1) = idx.lookup_f1(v - bv, forb) {
                        let e1 = f1_expr(idx, i1);
                        let mut seq = Vec::with_capacity(2 + suffix.len());
                        seq.push(e1);
                        seq.push((v, Expr(Op::Add, e1.0, bv)));
                        seq.extend_from_slice(suffix);
                        buf.push(idx, forb, target_v, &seq);
                    }
                }
                if v <= limit - bv {
                    if let Some(i1) = idx.lookup_f1(v + bv, forb) {
                        let e1 = f1_expr(idx, i1);
                        let mut seq = Vec::with_capacity(2 + suffix.len());
                        seq.push(e1);
                        seq.push((v, Expr(Op::Sub, e1.0, bv)));
                        seq.extend_from_slice(suffix);
                        buf.push(idx, forb, target_v, &seq);
                    }
                }
                if bv > v {
                    if let Some(i1) = idx.lookup_f1(bv - v, forb) {
                        let e1 = f1_expr(idx, i1);
                        let mut seq = Vec::with_capacity(2 + suffix.len());
                        seq.push(e1);
                        seq.push((v, Expr(Op::Sub, bv, e1.0)));
                        seq.extend_from_slice(suffix);
                        buf.push(idx, forb, target_v, &seq);
                    }
                }
                if bv > 1 && v.is_multiple_of(bv) {
                    if let Some(i1) = idx.lookup_f1(v / bv, forb) {
                        let e1 = f1_expr(idx, i1);
                        let mut seq = Vec::with_capacity(2 + suffix.len());
                        seq.push(e1);
                        seq.push((v, Expr(Op::Mul, e1.0, bv)));
                        seq.extend_from_slice(suffix);
                        buf.push(idx, forb, target_v, &seq);
                    }
                }
            }
        };

    // Helper: check `v = F1 ± F1` (3 ops) via fast scan over f1_sorted (capped at 4 hits)!
    let try_f1_add_sub_f1 =
        |v: u64, suffix: &[(u64, Expr)], buf: &mut CandBuf| {
            let mut hits = 0usize;
            let f1s = &idx.f1_sorted;
            if v <= idx.max_f1.saturating_mul(2) {
                let half = v / 2;
                let hi_pos = f1s.partition_point(|&(x, _)| x <= half);
                for &(x, ix) in &f1s[..hi_pos] {
                    let y = v - x;
                    if let Some(iy) = idx.lookup_f1(y, forb) {
                        let ex = idx.f1[ix as usize];
                        if !forb.has(ex.a as usize) && !forb.has(ex.b as usize) {
                            let mut seq = Vec::with_capacity(3 + suffix.len());
                            seq.push(f1_expr(idx, ix));
                            seq.push(f1_expr(idx, iy));
                            seq.push((v, Expr(Op::Add, x, y)));
                            seq.extend_from_slice(suffix);
                            buf.push(idx, forb, target_v, &seq);
                            hits += 1;
                            if hits >= 4 {
                                return;
                            }
                        }
                    }
                }
            }
            if v < idx.max_f1 {
                let lo_pos = f1s.partition_point(|&(x, _)| x <= v);
                for &(x, ix) in &f1s[lo_pos..] {
                    let y = x - v;
                    if let Some(iy) = idx.lookup_f1(y, forb) {
                        let ex = idx.f1[ix as usize];
                        if !forb.has(ex.a as usize) && !forb.has(ex.b as usize) {
                            let mut seq = Vec::with_capacity(3 + suffix.len());
                            seq.push(f1_expr(idx, ix));
                            seq.push(f1_expr(idx, iy));
                            seq.push((v, Expr(Op::Sub, x, y)));
                            seq.extend_from_slice(suffix);
                            buf.push(idx, forb, target_v, &seq);
                            hits += 1;
                            if hits >= 4 {
                                return;
                            }
                        }
                    }
                }
            }
        };

    // Helper: Two-Pointer `v = F1 * F1` (3 ops), `F1 * F1 ± F0` (4 ops), `F1 * F1 ± F1` (5 ops)!
    let try_f1_mul_f1 =
        |v: u64,
         allow_r0: bool,
         allow_r1: bool,
         suffix: &[(u64, Expr)],
         buf: &mut CandBuf| {
            let f1s = &idx.f1_sorted;
            let m = f1s.len();
            if m < 2 || v < 4 {
                return;
            }
            let max_f = f1s[m - 1].0 as u128;
            let v128 = v as u128;
            let lim128 = limit as u128;
            let min_x = (v128 / max_f.max(1)).max(2) as u64;
            let sq = v.isqrt();
            let start_i = f1s.partition_point(|&(x, _)| x < min_x);
            let mut j = m - 1;
            let mut hits = 0usize;

            for i in start_i..m {
                let (x, ix) = f1s[i];
                if x > sq {
                    break;
                }
                let x128 = x as u128;
                while j > i && (f1s[j].0 as u128) * x128 > v128 {
                    j -= 1;
                }
                for k in [j, j + 1] {
                    if k < i || k >= m {
                        continue;
                    }
                    let (y, iy) = f1s[k];
                    let prod = x128 * (y as u128);
                    if prod > lim128 {
                        continue;
                    }
                    let r = prod.abs_diff(v128) as u64;
                    if r == 0 {
                        let ex = idx.f1[ix as usize];
                        let ey = idx.f1[iy as usize];
                        if !forb.has(ex.a as usize)
                            && !forb.has(ex.b as usize)
                            && !forb.has(ey.a as usize)
                            && !forb.has(ey.b as usize)
                        {
                            let mut seq = Vec::with_capacity(3 + suffix.len());
                            seq.push(f1_expr(idx, ix));
                            seq.push(f1_expr(idx, iy));
                            seq.push((v, Expr(Op::Mul, x, y)));
                            seq.extend_from_slice(suffix);
                            buf.push(idx, forb, target_v, &seq);
                            hits += 1;
                            if hits >= 6 {
                                return;
                            }
                        }
                    } else if allow_r0 && idx.lookup_f0(r, forb).is_some() {
                        let ex = idx.f1[ix as usize];
                        let ey = idx.f1[iy as usize];
                        if !forb.has(ex.a as usize)
                            && !forb.has(ex.b as usize)
                            && !forb.has(ey.a as usize)
                            && !forb.has(ey.b as usize)
                        {
                            let p64 = prod as u64;
                            let op = if prod < v128 { Op::Add } else { Op::Sub };
                            let mut seq = Vec::with_capacity(4 + suffix.len());
                            seq.push(f1_expr(idx, ix));
                            seq.push(f1_expr(idx, iy));
                            seq.push((p64, Expr(Op::Mul, x, y)));
                            seq.push((v, Expr(op, p64, r)));
                            seq.extend_from_slice(suffix);
                            buf.push(idx, forb, target_v, &seq);
                            hits += 1;
                            if hits >= 8 {
                                return;
                            }
                        }
                    } else if allow_r1 {
                        if let Some(ir) = idx.lookup_f1(r, forb) {
                            let ex = idx.f1[ix as usize];
                            let ey = idx.f1[iy as usize];
                            if !forb.has(ex.a as usize)
                                && !forb.has(ex.b as usize)
                                && !forb.has(ey.a as usize)
                                && !forb.has(ey.b as usize)
                            {
                                let p64 = prod as u64;
                                let op = if prod < v128 { Op::Add } else { Op::Sub };
                                let mut seq = Vec::with_capacity(5 + suffix.len());
                                seq.push(f1_expr(idx, ix));
                                seq.push(f1_expr(idx, iy));
                                seq.push((p64, Expr(Op::Mul, x, y)));
                                seq.push(f1_expr(idx, ir));
                                seq.push((v, Expr(op, p64, r)));
                                seq.extend_from_slice(suffix);
                                buf.push(idx, forb, target_v, &seq);
                                hits += 1;
                                if hits >= 8 {
                                    return;
                                }
                            }
                        }
                    }
                }
            }
        };

    // 2. Direct Cost 2, 3, 4, 5
    try_le2_prefix(target_v, 2, &[], &mut buf);
    if buf.cap > 3 {
        try_f1_add_sub_f1(target_v, &[], &mut buf);
        try_f1_mul_f1(target_v, buf.cap > 4, buf.cap > 5, &[], &mut buf);
    }

    // 3. Differential Anchor: `target_v = anc ± delta` (top 12 closest legal F0 anchors!)
    if buf.cap > 2 {
        let pos = idx.f0_sorted.partition_point(|&(x, _)| x < target_v);
        let lo = pos.saturating_sub(7);
        let hi = (pos + 7).min(idx.f0_sorted.len());
        let mut anchors: Vec<(u64, u64, bool)> = Vec::with_capacity(14);
        for &(av, aid) in &idx.f0_sorted[lo..hi] {
            if !forb.has(aid as usize) && av != target_v {
                anchors.push((target_v.abs_diff(av), av, target_v < av));
            }
        }
        anchors.sort_unstable_by_key(|x| x.0);

        for (ai, &(delta, av, is_sub)) in anchors.iter().enumerate() {
            if buf.cap <= 2 {
                break;
            }
            let step_anc = if is_sub {
                (target_v, Expr(Op::Sub, av, delta))
            } else {
                (target_v, Expr(Op::Add, av, delta))
            };
            try_le2_prefix(delta, (buf.cap - 2).min(2), &[step_anc], &mut buf);
            if buf.cap > 4 && ai < 6 {
                try_f1_add_sub_f1(delta, &[step_anc], &mut buf);
            }
            if buf.cap > 4 && ai < 10 {
                try_f1_mul_f1(
                    delta,
                    buf.cap > 5,
                    buf.cap > 6 && ai < 6,
                    &[step_anc],
                    &mut buf,
                );
            }
        }
    }

    // 4. Exact F0 Quotient: `target_v = m * q ± r` with `m, r in F0` (Cost 3..7!)
    if buf.cap > 3 {
        let mut quots: Vec<(u64, usize, u64, u64, bool)> = Vec::new(); // (q, bc, m, r, is_sub)
        for &(fd, mid) in &idx.f0_divs {
            if forb.has(mid as usize) || fd.d >= target_v {
                continue;
            }
            let m = fd.d;
            let (q0, rem) = fd.div_rem(target_v);
            if rem == 0 {
                quots.push((q0, 1, m, 0, false));
            } else {
                if idx.lookup_f0(rem, forb).is_some() {
                    quots.push((q0, 2, m, rem, false));
                }
                let r2 = m - rem;
                if target_v <= limit - r2 && idx.lookup_f0(r2, forb).is_some() {
                    quots.push((q0 + 1, 2, m, r2, true));
                }
            }
        }
        quots.sort_unstable_by_key(|x| (x.1, x.0));
        for &(q, bc, m, r, is_sub) in quots.iter().take(28) {
            if bc + 1 >= buf.cap {
                continue;
            }
            let suffix: Vec<(u64, Expr)> = if r == 0 {
                vec![(target_v, Expr(Op::Mul, q, m))]
            } else {
                let prod = q * m;
                vec![
                    (prod, Expr(Op::Mul, q, m)),
                    (
                        target_v,
                        Expr(if is_sub { Op::Sub } else { Op::Add }, prod, r),
                    ),
                ]
            };
            try_le2_prefix(q, (buf.cap - bc - 1).min(2), &suffix, &mut buf);
            if bc + 3 < buf.cap {
                try_f1_add_sub_f1(q, &suffix, &mut buf);
                try_f1_mul_f1(
                    q,
                    bc + 4 < buf.cap,
                    allow_deep && bc + 5 < buf.cap,
                    &suffix,
                    &mut buf,
                );
            }
        }
    }

    // Helper (GEN-5 WEAPON #2): Ultra-fast exact `q = m2 * q2 ± r2` via `idx.mod_f0` meeting F0 / F1 / F1 op F0!
    // Unlocks 6-op & 7-op 60-bit solutions `m_f1 * (m2 * F1 ± r2) ± r0` and `anc ± (m_f1 * (m2 * F1 ± r2) ± r0)` in ~8us!
    let try_mod_f0_to_f1 = |q: u64, max_q_c: usize, suffix: &[(u64, Expr)], buf: &mut CandBuf| {
        if max_q_c < 3 || q < 4 {
            return;
        }
        let mut hits = 0usize;
        for (di, &(fd, mid)) in idx.f0_divs.iter().enumerate() {
            if forb.has(mid as usize) || fd.d >= q {
                continue;
            }
            let m0 = &idx.mod_f0[di];
            if m0.is_empty() {
                continue;
            }
            let d = fd.d;
            let r = fd.rem(q);
            // Case 1: q - rv divisible by d (q = q2*d + rv) AND rv - q divisible by d (q = rv - q2*d)!
            let p1 = m0.partition_point(|&(mr, _)| mr < r);
            let mut k = p1;
            let mut checked = 0;
            while k < m0.len() && m0[k].0 == r && checked < 3 {
                let rid = m0[k].1;
                if !forb.has(rid as usize) {
                    let rv = idx.vals[rid as usize];
                    if q > rv {
                        let prod = q - rv;
                        let q2 = prod / d;
                        if q2 > 0 && q2 < q {
                            if let Some(i1) = idx.lookup_f1(q2, forb) {
                                let mut seq = Vec::with_capacity(3 + suffix.len());
                                seq.push(f1_expr(idx, i1));
                                seq.push((prod, Expr(Op::Mul, q2, d)));
                                seq.push((q, Expr(Op::Add, prod, rv)));
                                seq.extend_from_slice(suffix);
                                buf.push(idx, forb, target_v, &seq);
                                hits += 1;
                                if hits >= 6 {
                                    return;
                                }
                            } else if max_q_c >= 4 && q2 <= 100_000_000 && checked == 0 {
                                let mut suf2 = Vec::with_capacity(2 + suffix.len());
                                suf2.push((prod, Expr(Op::Mul, q2, d)));
                                suf2.push((q, Expr(Op::Add, prod, rv)));
                                suf2.extend_from_slice(suffix);
                                try_le2_prefix(q2, 2, &suf2, buf);
                            }
                            checked += 1;
                        }
                    } else if rv > q {
                        let prod = rv - q;
                        let q2 = prod / d;
                        if q2 > 0 && q2 < q {
                            if let Some(i1) = idx.lookup_f1(q2, forb) {
                                let mut seq = Vec::with_capacity(3 + suffix.len());
                                seq.push(f1_expr(idx, i1));
                                seq.push((prod, Expr(Op::Mul, q2, d)));
                                seq.push((q, Expr(Op::Sub, rv, prod)));
                                seq.extend_from_slice(suffix);
                                buf.push(idx, forb, target_v, &seq);
                                hits += 1;
                                if hits >= 6 {
                                    return;
                                }
                            } else if max_q_c >= 4 && q2 <= 100_000_000 && checked == 0 {
                                let mut suf2 = Vec::with_capacity(2 + suffix.len());
                                suf2.push((prod, Expr(Op::Mul, q2, d)));
                                suf2.push((q, Expr(Op::Sub, rv, prod)));
                                suf2.extend_from_slice(suffix);
                                try_le2_prefix(q2, 2, &suf2, buf);
                            }
                            checked += 1;
                        }
                    }
                }
                k += 1;
            }
            // Case 2: q + rv divisible by d => prod = q + rv, q = prod - rv
            let tr = if r == 0 { 0 } else { d - r };
            let p2 = m0.partition_point(|&(mr, _)| mr < tr);
            let mut k2 = p2;
            let mut checked2 = 0;
            while k2 < m0.len() && m0[k2].0 == tr && checked2 < 2 {
                let rid = m0[k2].1;
                if !forb.has(rid as usize) {
                    let rv = idx.vals[rid as usize];
                    if q <= limit - rv {
                        let prod = q + rv;
                        let q2 = prod / d;
                        if q2 > 0 && q2 < q {
                            if let Some(i1) = idx.lookup_f1(q2, forb) {
                                let mut seq = Vec::with_capacity(3 + suffix.len());
                                seq.push(f1_expr(idx, i1));
                                seq.push((prod, Expr(Op::Mul, q2, d)));
                                seq.push((q, Expr(Op::Sub, prod, rv)));
                                seq.extend_from_slice(suffix);
                                buf.push(idx, forb, target_v, &seq);
                                hits += 1;
                                if hits >= 6 {
                                    return;
                                }
                            } else if max_q_c >= 4 && q2 <= 100_000_000 && checked2 == 0 {
                                let mut suf2 = Vec::with_capacity(2 + suffix.len());
                                suf2.push((prod, Expr(Op::Mul, q2, d)));
                                suf2.push((q, Expr(Op::Sub, prod, rv)));
                                suf2.extend_from_slice(suffix);
                                try_le2_prefix(q2, 2, &suf2, buf);
                            }
                            checked2 += 1;
                        }
                    }
                }
                k2 += 1;
            }
        }
    };

    // 5. Exact F1 Quotient: `target_v = m_f1 * q ± r` with `m_f1 in f1_divs_top`, `r in F0/F1` (Cost 4..7!)
    // Also save top F1 quotients to seed directly into `drem_backward_div_beam`!
    let mut f1_beam_seeds: Vec<(u64, usize, u32, Option<(u64, Option<u32>, bool)>)> = Vec::new();
    if allow_deep && buf.cap > 4 {
        let mut f1_quots: Vec<(u64, usize, u32, Option<(u64, Option<u32>, bool)>)> = Vec::new();
        for &(fd, m_idx) in &idx.f1_divs_top {
            if fd.d >= target_v {
                continue;
            }
            let em = idx.f1[m_idx as usize];
            if forb.has(em.a as usize) || forb.has(em.b as usize) {
                continue;
            }
            let (q0, rem) = fd.div_rem(target_v);
            if rem == 0 {
                f1_quots.push((q0, 2, m_idx, None));
            } else {
                if idx.lookup_f0(rem, forb).is_some() {
                    f1_quots.push((q0, 3, m_idx, Some((rem, None, false))));
                } else if buf.cap > 6 {
                    if let Some(ir) = idx.lookup_f1(rem, forb) {
                        f1_quots.push((q0, 4, m_idx, Some((rem, Some(ir), false))));
                    }
                }
                let r2 = fd.d - rem;
                if target_v <= limit - r2 {
                    if idx.lookup_f0(r2, forb).is_some() {
                        f1_quots.push((q0 + 1, 3, m_idx, Some((r2, None, true))));
                    } else if buf.cap > 6 {
                        if let Some(ir) = idx.lookup_f1(r2, forb) {
                            f1_quots.push((q0 + 1, 4, m_idx, Some((r2, Some(ir), true))));
                        }
                    }
                }
            }
        }
        f1_quots.sort_unstable_by_key(|x| (x.1, x.0));
        for &item in f1_quots.iter().take(28) {
            if f1_beam_seeds.len() < 16 && item.1 <= 3 {
                f1_beam_seeds.push(item);
            }
            let (q, bc, m_idx, r_opt) = item;
            if bc + 1 >= buf.cap {
                continue;
            }
            let em = f1_expr(idx, m_idx);
            let mut suffix: Vec<(u64, Expr)> = Vec::with_capacity(4);
            suffix.push(em);
            if let Some((rv, ir_opt, is_sub)) = r_opt {
                let prod = q * em.0;
                suffix.push((prod, Expr(Op::Mul, q, em.0)));
                if let Some(ir) = ir_opt {
                    suffix.push(f1_expr(idx, ir));
                }
                suffix.push((
                    target_v,
                    Expr(if is_sub { Op::Sub } else { Op::Add }, prod, rv),
                ));
            } else {
                suffix.push((target_v, Expr(Op::Mul, q, em.0)));
            }
            let rem_c = buf.cap.saturating_sub(bc + 1);
            try_le2_prefix(q, rem_c.min(2), &suffix, &mut buf);
            if bc + 3 < buf.cap {
                try_mod_f0_to_f1(q, buf.cap - bc - 1, &suffix, &mut buf);
                try_f1_add_sub_f1(q, &suffix, &mut buf);
                try_f1_mul_f1(q, bc + 4 < buf.cap, false, &suffix, &mut buf);
            }
        }
    }

    // 6. Theorem 2 Mechanism B inside Cone Repair: Factorization-First Shift Search!
    // Factor `target_v ± b_k` for top 28 legal F0 values to find hidden `d in F1(D_rem)` divisors!
    if allow_deep && buf.cap > 5 && target_v >= (1u64 << 32) {
        let mut f_hits: Vec<(u64, usize, u32, Option<(u64, bool)>)> = Vec::new();
        let mut shift_list: Vec<(u64, Option<(u64, bool)>)> = vec![(target_v, None)];
        for &(bv, bid) in idx.f0_sorted.iter().take(28) {
            if forb.has(bid as usize) {
                continue;
            }
            if target_v > bv {
                shift_list.push((target_v - bv, Some((bv, false))));
            }
            if target_v <= limit - bv {
                shift_list.push((target_v + bv, Some((bv, true))));
            }
        }
        for &(sv, sh_opt) in &shift_list {
            let bc = 2 + usize::from(sh_opt.is_some());
            if bc + 2 >= buf.cap {
                continue;
            }
            let facs = factor_fast(sv, 80);
            if facs.len() < 2 {
                continue;
            }
            for d in divisors_from_factors(&facs, 64) {
                if d < 1024 || d >= sv {
                    continue;
                }
                if let Some(id1) = idx.lookup_f1(d, forb) {
                    f_hits.push((sv / d, bc, id1, sh_opt));
                }
            }
        }
        f_hits.sort_unstable_by_key(|x| (x.0, x.1));
        f_hits.dedup_by_key(|x| (x.0, x.1));
        for (q, bc, id1, sh_opt) in f_hits.into_iter().take(12) {
            if bc + 1 >= buf.cap {
                continue;
            }
            let ed = f1_expr(idx, id1);
            let mut suffix = vec![ed];
            if let Some((bv, is_sub)) = sh_opt {
                let prod = q * ed.0;
                suffix.push((prod, Expr(Op::Mul, q, ed.0)));
                suffix.push((
                    target_v,
                    Expr(if is_sub { Op::Sub } else { Op::Add }, prod, bv),
                ));
            } else {
                suffix.push((target_v, Expr(Op::Mul, q, ed.0)));
            }
            try_le2_prefix(q, (buf.cap - bc - 1).min(2), &suffix, &mut buf);
            if bc + 3 < buf.cap {
                try_mod_f0_to_f1(q, buf.cap - bc - 1, &suffix, &mut buf);
                try_f1_add_sub_f1(q, &suffix, &mut buf);
                try_f1_mul_f1(q, bc + 4 < buf.cap, false, &suffix, &mut buf);
            }
        }
    }

    // 6b. GEN-6 WEAPON #1: 2D GAUSS-LATTICE EXACT `/` REDUCTION (`v = (q * M ± r) / d`)!
    // Uses continued-fraction / 2D Lagrange-Gauss convergents of `v / M` to find simultaneous small `(d, r)`!
    let try_gauss_div_lattice = |v: u64, max_c: usize, suffix: &[(u64, Expr)], buf: &mut CandBuf| {
        if max_c < 3 || v < 8 {
            return;
        }
        let max_d = (limit / v).min(150_000);
        if max_d < 2 {
            return;
        }
        let mut hits = 0usize;
        let v128 = v as u128;
        let lim128 = limit as u128;

        for &(m_val, m_id) in &idx.f0_sorted {
            if forb.has(m_id as usize) || m_val < 16 {
                continue;
            }
            let m128 = m_val as u128;
            // Continued fraction convergents of v / m_val: |d * v - q * M| minimal!
            let (mut x, mut y) = (v, m_val);
            let (mut q0, mut d0) = (0u128, 1u128);
            let (mut q1, mut d1) = (1u128, 0u128);

            while y != 0 {
                let a = (x / y) as u128;
                let rem = x % y;
                x = y;
                y = rem;
                let q2 = a.saturating_mul(q1).saturating_add(q0);
                let d2 = a.saturating_mul(d1).saturating_add(d0);
                if d2 > max_d as u128 {
                    break;
                }
                if d2 >= 2 && q2 >= 1 && q2 <= limit as u128 {
                    let d64 = d2 as u64;
                    let q64 = q2 as u64;
                    let d_opt: Option<(usize, Option<u32>)> = if idx.lookup_f0(d64, forb).is_some() {
                        Some((0, None))
                    } else if max_c >= 4 {
                        idx.lookup_f1(d64, forb).map(|i| (1, Some(i)))
                    } else {
                        None
                    };
                    if let Some((dc, d_f1)) = d_opt {
                        let dv = d2 * v128;
                        let qm = q2 * m128;
                        if dv <= lim128 && qm <= lim128 {
                            let r128 = dv.abs_diff(qm);
                            if r128 <= lim128 {
                                let r64 = r128 as u64;
                                let r_opt: Option<(usize, Option<u32>)> = if r64 == 0 {
                                    Some((0, None))
                                } else if idx.lookup_f0(r64, forb).is_some() {
                                    Some((1, None))
                                } else if max_c >= 4 + dc {
                                    idx.lookup_f1(r64, forb).map(|i| (2, Some(i)))
                                } else {
                                    None
                                };
                                if let Some((rc, r_f1)) = r_opt {
                                    let base_c = 2 + dc + rc; // mul(q,M) + optional ±r + div(dv,d)
                                    if base_c < max_c {
                                        let mut suf = Vec::with_capacity(5 + suffix.len());
                                        let qm64 = qm as u64;
                                        let dv64 = dv as u64;
                                        suf.push((qm64, Expr(Op::Mul, q64, m_val)));
                                        if r64 != 0 {
                                            if let Some(ir) = r_f1 {
                                                suf.push(f1_expr(idx, ir));
                                            }
                                            let op_r = if dv > qm { Op::Add } else { Op::Sub };
                                            suf.push((dv64, Expr(op_r, qm64, r64)));
                                        }
                                        if let Some(id_f1) = d_f1 {
                                            suf.push(f1_expr(idx, id_f1));
                                        }
                                        suf.push((v, Expr(Op::Div, dv64, d64)));
                                        suf.extend_from_slice(suffix);

                                        if idx.lookup_f0(q64, forb).is_some() {
                                            buf.push(idx, forb, target_v, &suf);
                                            hits += 1;
                                        } else {
                                            let q_rem = (max_c - base_c).min(2);
                                            try_le2_prefix(q64, q_rem, &suf, buf);
                                            hits += 1;
                                        }
                                        if hits >= 10 {
                                            return;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                q0 = q1;
                d0 = d1;
                q1 = q2;
                d1 = d2;
            }
        }
    };

    if buf.cap > 3 {
        // Direct Gauss-Lattice exact `/` on target_v
        try_gauss_div_lattice(target_v, buf.cap - 1, &[], &mut buf);
        // Gauss-Lattice exact `/` on top 5 closest differential anchors (huge d_max even on 60-bit targets!)
        if allow_deep && buf.cap > 4 {
            let pos = idx.f0_sorted.partition_point(|&(x, _)| x < target_v);
            let lo = pos.saturating_sub(4);
            let hi = (pos + 4).min(idx.f0_sorted.len());
            let mut ancs: Vec<(u64, u64, bool)> = Vec::with_capacity(8);
            for &(av, aid) in &idx.f0_sorted[lo..hi] {
                if !forb.has(aid as usize) && av != target_v {
                    ancs.push((target_v.abs_diff(av), av, target_v < av));
                }
            }
            ancs.sort_unstable_by_key(|x| x.0);
            for (delta, av, is_sub) in ancs.into_iter().take(4) {
                if buf.cap <= 4 {
                    break;
                }
                let step_anc = if is_sub {
                    (target_v, Expr(Op::Sub, av, delta))
                } else {
                    (target_v, Expr(Op::Add, av, delta))
                };
                try_gauss_div_lattice(delta, buf.cap - 2, &[step_anc], &mut buf);
            }
        }
    }

    // 7. NUCLEAR MULTI-STAGE BACKWARD DIVISIBILITY BEAM OVER ALL `D_rem` MEETING `120K F1(D_rem)`!
    // Now includes BOTH `(rv - u)/d` (`u = rv - q*d`) AND F1-divisor seeds `m_f1 * (...) ± r0`!
    if allow_deep && buf.cap > 4 {
        drem_backward_div_beam(idx, target_v, forb, &f1_beam_seeds, &mut buf);
    }

    buf.finish()
}

#[derive(Clone, Copy)]
enum DStep {
    MulF0 { m_id: u16, out: u64 },
    Double { out: u64 },
    Square { out: u64 },
    AddF0 { b_id: u16, out: u64 },
    SubFromF0 { b_id: u16, out: u64 }, // b - x = out
    MulAddF0 { m_id: u16, r_id: u16, sub: bool, prod: u64, out: u64 },
    SubMulFromF0 { m_id: u16, r_id: u16, prod: u64, out: u64 }, // r - (x * m) = out!
    MulF1AddOpt { f1_idx: u32, r_val: u64, sub: bool, prod: u64, out: u64 }, // r_val == 0 => exact mul
}

fn emit_dsteps(idx: &DagMitmIndex, start_v: u64, steps: &[DStep], out_seq: &mut Vec<(u64, Expr)>) {
    let mut cur = start_v;
    for &st in steps {
        match st {
            DStep::MulF0 { m_id, out } => {
                out_seq.push((out, Expr(Op::Mul, cur, idx.vals[m_id as usize])));
                cur = out;
            }
            DStep::Double { out } => {
                out_seq.push((out, Expr(Op::Add, cur, cur)));
                cur = out;
            }
            DStep::Square { out } => {
                out_seq.push((out, Expr(Op::Mul, cur, cur)));
                cur = out;
            }
            DStep::AddF0 { b_id, out } => {
                out_seq.push((out, Expr(Op::Add, cur, idx.vals[b_id as usize])));
                cur = out;
            }
            DStep::SubFromF0 { b_id, out } => {
                out_seq.push((out, Expr(Op::Sub, idx.vals[b_id as usize], cur)));
                cur = out;
            }
            DStep::MulAddF0 { m_id, r_id, sub, prod, out } => {
                out_seq.push((prod, Expr(Op::Mul, cur, idx.vals[m_id as usize])));
                out_seq.push((
                    out,
                    Expr(if sub { Op::Sub } else { Op::Add }, prod, idx.vals[r_id as usize]),
                ));
                cur = out;
            }
            DStep::SubMulFromF0 { m_id, r_id, prod, out } => {
                out_seq.push((prod, Expr(Op::Mul, cur, idx.vals[m_id as usize])));
                out_seq.push((out, Expr(Op::Sub, idx.vals[r_id as usize], prod)));
                cur = out;
            }
            DStep::MulF1AddOpt { f1_idx, r_val, sub, prod, out } => {
                let ef = f1_expr(idx, f1_idx);
                out_seq.push(ef);
                if r_val == 0 {
                    out_seq.push((out, Expr(Op::Mul, cur, ef.0)));
                } else {
                    out_seq.push((prod, Expr(Op::Mul, cur, ef.0)));
                    out_seq.push((
                        out,
                        Expr(if sub { Op::Sub } else { Op::Add }, prod, r_val),
                    ));
                }
                cur = out;
            }
        }
    }
}

/// Multi-Stage Backward Divisibility Beam over ALL legal nodes of `D_rem` meeting `F1(D_rem)`!
fn drem_backward_div_beam(
    idx: &DagMitmIndex,
    target_v: u64,
    forb: &BitSet512,
    f1_seeds: &[(u64, usize, u32, Option<(u64, Option<u32>, bool)>)],
    buf: &mut CandBuf,
) {
    #[derive(Clone, Copy)]
    struct State {
        val: u64,
        rev: [DStep; 8],
        len: u8,
    }

    let max_depth = buf.cap.saturating_sub(1).min(7);
    if max_depth < 2 {
        return;
    }
    let beam_w = if buf.cap >= 7 { 140usize } else { 90usize };
    let mut layers: Vec<Vec<State>> = (0..=max_depth)
        .map(|_| Vec::with_capacity(beam_w * 3))
        .collect();
    layers[0].push(State {
        val: target_v,
        rev: [DStep::Double { out: 0 }; 8],
        len: 0,
    });
    let mut seen: FastU64Map<u8> = FastU64Map::with_capacity(beam_w * 12);
    seen.insert(target_v, 1);

    // GEN-5.5: Seed top F1-divisor quotients directly into layers[2]/layers[3]!
    for &(q, bc, m_idx, r_opt) in f1_seeds {
        if bc <= max_depth && bc < buf.cap && q > 0 && q < target_v {
            let mv = idx.f1[m_idx as usize].val;
            let (r_val, sub, prod) = match r_opt {
                None => (0, false, target_v),
                Some((rv, None, is_sub)) => (rv, is_sub, q * mv),
                Some((_, Some(_), _)) => continue,
            };
            let nc1 = (bc + 1) as u8;
            if seen.get(q).is_none_or(|old| old > nc1) {
                seen.insert(q, nc1);
                let mut rev = [DStep::Double { out: 0 }; 8];
                rev[0] = DStep::MulF1AddOpt {
                    f1_idx: m_idx,
                    r_val,
                    sub,
                    prod,
                    out: target_v,
                };
                layers[bc].push(State { val: q, rev, len: 1 });
            }
        }
    }
    let limit = idx.limit;

    for c in 0..=max_depth {
        if c >= buf.cap {
            break;
        }
        if layers[c].is_empty() {
            continue;
        }
        if layers[c].len() > beam_w {
            layers[c].sort_unstable_by_key(|s| s.val);
            layers[c].dedup_by_key(|s| s.val);
            if layers[c].len() > beam_w {
                layers[c].truncate(beam_w);
            }
        }

        let states = std::mem::take(&mut layers[c]);

        // Meet-in-the-Middle checks against F0 (0 ops), F1 (1 op), F1 op F0 (2 ops)!
        for (si, st) in states.iter().enumerate() {
            let u = st.val;
            let rem_budget = buf.cap.saturating_sub(c);
            if rem_budget == 0 {
                continue;
            }
            if c > 0 && idx.lookup_f0(u, forb).is_some() {
                let mut steps: Vec<DStep> = st.rev[..st.len as usize].to_vec();
                steps.reverse();
                let mut seq = Vec::with_capacity(c + 1);
                emit_dsteps(idx, u, &steps, &mut seq);
                buf.push(idx, forb, target_v, &seq);
                continue;
            }
            if rem_budget >= 2 {
                if let Some(i1) = idx.lookup_f1(u, forb) {
                    let mut steps: Vec<DStep> = st.rev[..st.len as usize].to_vec();
                    steps.reverse();
                    let mut seq = Vec::with_capacity(c + 2);
                    seq.push(f1_expr(idx, i1));
                    emit_dsteps(idx, u, &steps, &mut seq);
                    buf.push(idx, forb, target_v, &seq);
                    continue;
                }
            }
            // Check u = F1 op F0 (+2 ops) for top 32 smallest states per layer!
            if rem_budget >= 3 && si < 32 && c >= 2 {
                let mut found2: Option<Vec<(u64, Expr)>> = None;
                if u % 2 == 0 {
                    if let Some(i1) = idx.lookup_f1(u / 2, forb) {
                        let e1 = f1_expr(idx, i1);
                        found2 = Some(vec![e1, (u, Expr(Op::Add, e1.0, e1.0))]);
                    }
                }
                if found2.is_none() {
                    let sq = u.isqrt();
                    if sq * sq == u {
                        if let Some(i1) = idx.lookup_f1(sq, forb) {
                            let e1 = f1_expr(idx, i1);
                            found2 = Some(vec![e1, (u, Expr(Op::Mul, e1.0, e1.0))]);
                        }
                    }
                }
                if found2.is_none() {
                    for &(bv, bid) in &idx.f0_sorted {
                        if forb.has(bid as usize) {
                            continue;
                        }
                        if u > bv {
                            if let Some(i1) = idx.lookup_f1(u - bv, forb) {
                                let e1 = f1_expr(idx, i1);
                                found2 = Some(vec![e1, (u, Expr(Op::Add, e1.0, bv))]);
                                break;
                            }
                        }
                        if u <= limit - bv {
                            if let Some(i1) = idx.lookup_f1(u + bv, forb) {
                                let e1 = f1_expr(idx, i1);
                                found2 = Some(vec![e1, (u, Expr(Op::Sub, e1.0, bv))]);
                                break;
                            }
                        }
                        if bv > u {
                            if let Some(i1) = idx.lookup_f1(bv - u, forb) {
                                let e1 = f1_expr(idx, i1);
                                found2 = Some(vec![e1, (u, Expr(Op::Sub, bv, e1.0))]);
                                break;
                            }
                        }
                        if bv > 1 && u.is_multiple_of(bv) {
                            if let Some(i1) = idx.lookup_f1(u / bv, forb) {
                                let e1 = f1_expr(idx, i1);
                                found2 = Some(vec![e1, (u, Expr(Op::Mul, e1.0, bv))]);
                                break;
                            }
                        }
                    }
                }
                if let Some(mut seq) = found2 {
                    let mut steps: Vec<DStep> = st.rev[..st.len as usize].to_vec();
                    steps.reverse();
                    emit_dsteps(idx, u, &steps, &mut seq);
                    buf.push(idx, forb, target_v, &seq);
                }
            }
            // Check u = F1 ± F1 or F1 * F1 (+3 ops) for top 5 smallest states at depth c >= 2!
            if rem_budget >= 4 && si < 5 && c >= 2 && u >= 4 {
                let mut steps: Vec<DStep> = st.rev[..st.len as usize].to_vec();
                steps.reverse();
                let mut suf = Vec::with_capacity(c + 1);
                emit_dsteps(idx, u, &steps, &mut suf);
                let f1s = &idx.f1_sorted;
                // Quick F1 + F1 / F1 - F1 check (first 2 hits)
                let mut hits = 0usize;
                if u <= idx.max_f1.saturating_mul(2) {
                    let hi_pos = f1s.partition_point(|&(x, _)| x <= u / 2);
                    for &(x, ix) in &f1s[..hi_pos] {
                        if let Some(iy) = idx.lookup_f1(u - x, forb) {
                            let ex = idx.f1[ix as usize];
                            if !forb.has(ex.a as usize) && !forb.has(ex.b as usize) {
                                let mut seq = Vec::with_capacity(3 + suf.len());
                                seq.push(f1_expr(idx, ix));
                                seq.push(f1_expr(idx, iy));
                                seq.push((u, Expr(Op::Add, x, u - x)));
                                seq.extend_from_slice(&suf);
                                buf.push(idx, forb, target_v, &seq);
                                hits += 1;
                                if hits >= 2 {
                                    break;
                                }
                            }
                        }
                    }
                }
                if hits < 2 && u < idx.max_f1 {
                    let lo_pos = f1s.partition_point(|&(x, _)| x <= u);
                    for &(x, ix) in &f1s[lo_pos..] {
                        if let Some(iy) = idx.lookup_f1(x - u, forb) {
                            let ex = idx.f1[ix as usize];
                            if !forb.has(ex.a as usize) && !forb.has(ex.b as usize) {
                                let mut seq = Vec::with_capacity(3 + suf.len());
                                seq.push(f1_expr(idx, ix));
                                seq.push(f1_expr(idx, iy));
                                seq.push((u, Expr(Op::Sub, x, x - u)));
                                seq.extend_from_slice(&suf);
                                buf.push(idx, forb, target_v, &seq);
                                hits += 1;
                                if hits >= 2 {
                                    break;
                                }
                            }
                        }
                    }
                }
                // Quick F1 * F1 exact product check (two-pointer!)
                let m = f1s.len();
                if m >= 2 && u <= (idx.max_f1 as u128).saturating_mul(idx.max_f1 as u128).min(u64::MAX as u128) as u64 {
                    let u128v = u as u128;
                    let max_f = f1s[m - 1].0 as u128;
                    let min_x = (u128v / max_f.max(1)).max(2) as u64;
                    let sq = u.isqrt();
                    let si0 = f1s.partition_point(|&(x, _)| x < min_x);
                    let mut j = m - 1;
                    for i in si0..m {
                        let (x, ix) = f1s[i];
                        if x > sq {
                            break;
                        }
                        let x128 = x as u128;
                        while j > i && (f1s[j].0 as u128) * x128 > u128v {
                            j -= 1;
                        }
                        if j >= i && (f1s[j].0 as u128) * x128 == u128v {
                            let (y, iy) = f1s[j];
                            let ex = idx.f1[ix as usize];
                            let ey = idx.f1[iy as usize];
                            if !forb.has(ex.a as usize)
                                && !forb.has(ex.b as usize)
                                && !forb.has(ey.a as usize)
                                && !forb.has(ey.b as usize)
                            {
                                let mut seq = Vec::with_capacity(3 + suf.len());
                                seq.push(f1_expr(idx, ix));
                                seq.push(f1_expr(idx, iy));
                                seq.push((u, Expr(Op::Mul, x, y)));
                                seq.extend_from_slice(&suf);
                                buf.push(idx, forb, target_v, &seq);
                                break;
                            }
                        }
                    }
                }
            }
        }

        if c + 1 >= buf.cap {
            break;
        }

        // Expand states backward!
        for st in &states {
            if st.len >= 8 {
                continue;
            }
            let u = st.val;
            let mut push_ch = |nc: usize, nv: u64, step: DStep| {
                if nc > max_depth || nc >= buf.cap || nv == 0 || nv > limit {
                    return;
                }
                let nc1 = (nc + 1) as u8;
                if let Some(old) = seen.get(nv) {
                    if old <= nc1 {
                        return;
                    }
                }
                seen.insert(nv, nc1);
                let mut rev = st.rev;
                rev[st.len as usize] = step;
                layers[nc].push(State {
                    val: nv,
                    rev,
                    len: st.len + 1,
                });
            };

            // +1 op: exact div by F0, /2, isqrt, and close differential anchors (u - b, b - u shrinking by >= 2x!)
            if u % 2 == 0 {
                push_ch(c + 1, u / 2, DStep::Double { out: u });
            }
            let sq = u.isqrt();
            if sq * sq == u && sq > 1 {
                push_ch(c + 1, sq, DStep::Square { out: u });
            }
            let pos_u = idx.f0_sorted.partition_point(|&(x, _)| x < u);
            let lo = pos_u.saturating_sub(4);
            let hi = (pos_u + 4).min(idx.f0_sorted.len());
            for &(bv, bid) in &idx.f0_sorted[lo..hi] {
                if forb.has(bid as usize) || bv == u {
                    continue;
                }
                if u > bv && (u - bv) * 2 < u {
                    push_ch(c + 1, u - bv, DStep::AddF0 { b_id: bid, out: u });
                } else if bv > u && (bv - u) * 2 < u {
                    push_ch(c + 1, bv - u, DStep::SubFromF0 { b_id: bid, out: u });
                }
            }
            for &(fd, mid) in &idx.f0_divs {
                if forb.has(mid as usize) || fd.d > u {
                    continue;
                }
                let (q, rem) = fd.div_rem(u);
                if rem == 0 && q > 0 && q < u {
                    push_ch(c + 1, q, DStep::MulF0 { m_id: mid, out: u });
                }
            }

            // +2 ops: exact `(u ± r) / m` via precomputed `mod_f0`!
            if c + 2 <= max_depth && c + 2 < buf.cap {
                for (di, &(fd, mid)) in idx.f0_divs.iter().enumerate() {
                    if forb.has(mid as usize) || fd.d >= u {
                        continue;
                    }
                    let m0 = &idx.mod_f0[di];
                    if m0.is_empty() {
                        continue;
                    }
                    let d = fd.d;
                    let r = fd.rem(u);
                    // u - r_val divisible by d (u = q*d + r_val) AND r_val - u divisible by d (u = r_val - q*d)!
                    let p1 = m0.partition_point(|&(mr, _)| mr < r);
                    let mut k = p1;
                    let mut added = 0;
                    while k < m0.len() && m0[k].0 == r && added < 3 {
                        let rid = m0[k].1;
                        if !forb.has(rid as usize) {
                            let rv = idx.vals[rid as usize];
                            if u > rv {
                                let prod = u - rv;
                                let q = prod / d;
                                if q > 0 && q < u {
                                    push_ch(
                                        c + 2,
                                        q,
                                        DStep::MulAddF0 {
                                            m_id: mid,
                                            r_id: rid,
                                            sub: false,
                                            prod,
                                            out: u,
                                        },
                                    );
                                    added += 1;
                                }
                            } else if rv > u {
                                let prod = rv - u;
                                let q = prod / d;
                                if q > 0 && q < u {
                                    push_ch(
                                        c + 2,
                                        q,
                                        DStep::SubMulFromF0 {
                                            m_id: mid,
                                            r_id: rid,
                                            prod,
                                            out: u,
                                        },
                                    );
                                    added += 1;
                                }
                            }
                        }
                        k += 1;
                    }
                    // u + r_val divisible by d => prod = u + r_val, u = prod - r_val
                    let tr = if r == 0 { 0 } else { d - r };
                    let p2 = m0.partition_point(|&(mr, _)| mr < tr);
                    let mut k2 = p2;
                    let mut added2 = 0;
                    while k2 < m0.len() && m0[k2].0 == tr && added2 < 2 {
                        let rid = m0[k2].1;
                        if !forb.has(rid as usize) {
                            let rv = idx.vals[rid as usize];
                            if u <= limit - rv {
                                let prod = u + rv;
                                let q = prod / d;
                                if q > 0 && q < u {
                                    push_ch(
                                        c + 2,
                                        q,
                                        DStep::MulAddF0 {
                                            m_id: mid,
                                            r_id: rid,
                                            sub: true,
                                            prod,
                                            out: u,
                                        },
                                    );
                                    added2 += 1;
                                }
                            }
                        }
                        k2 += 1;
                    }
                }
            }
        }
    }
}

/// Splice replacement `exprs` in place of `cone` inside `idx`, inserting at earliest legal position,
/// and schedule via `belady_schedule_v4`!
fn try_splice_and_schedule(
    p: &Puzzle,
    idx: &DagMitmIndex,
    cone: &BitSet512,
    new_exprs: &[(u64, Expr)],
    max_len: usize,
) -> Option<Program> {
    // Find earliest topological position in `idx` where ALL F0 operands of `new_exprs` are defined!
    let mut insert_after = idx.n_starts;
    let new_vals: HashSet<u64> = new_exprs.iter().map(|&(v, _)| v).collect();
    for &(_, Expr(_, a, b)) in new_exprs {
        for opv in [a, b] {
            if !new_vals.contains(&opv) {
                if let Some(id) = idx.val_to_id.get(opv) {
                    insert_after = insert_after.max(id as usize + 1);
                }
            }
        }
    }

    let mut combined: Vec<(u64, Expr)> = Vec::with_capacity(idx.vals.len() + new_exprs.len());
    let mut inserted = false;
    for id in idx.n_starts..idx.vals.len() {
        if !inserted && id >= insert_after {
            combined.extend_from_slice(new_exprs);
            inserted = true;
        }
        if !cone.has(id) {
            if let Some((op, ia, ib)) = idx.defs[id] {
                combined.push((idx.vals[id], Expr(op, idx.vals[ia as usize], idx.vals[ib as usize])));
            }
        }
    }
    if !inserted {
        combined.extend_from_slice(new_exprs);
    }
    belady_schedule_v4(p, &combined, max_len)
}

/// NUCLEAR CONE-MITM + REV-DOM + 2-TARGET CONE + ADAPTIVE HILL-OR-JUMP LNS!
pub fn cone_mitm_lns_v4(
    p: &Puzzle,
    incumbent: &[Inst],
    max_passes: usize,
    budget_ms: u128,
    seed: u64,
) -> Program {
    let mut best = compact_program(p, incumbent);
    if verify(p, &best, Coverage::InitialAndWrites).is_err() {
        return incumbent.to_vec();
    }
    let floor = p.lower_bound(Coverage::InitialAndWrites);
    if best.len() <= floor || max_passes == 0 {
        return best;
    }

    let t0 = Instant::now();
    let mut current = best.clone();
    let target_set: HashSet<u64> = p.targets.iter().copied().collect();
    let mut rng = mix64(seed ^ 0x517cc1b727220a95);
    let mut jumps_used = 0usize;
    let max_jumps = (max_passes / 4).clamp(1, 4);

    for pass in 0..max_passes.max(36) {
        if best.len() <= floor {
            break;
        }
        // Soft budget: allow hill-climbing up to 2x budget while actively improving!
        if t0.elapsed().as_millis() > budget_ms * 2 {
            break;
        }
        let Some(idx) = DagMitmIndex::build(p, &current) else {
            break;
        };
        let mut improved_this_pass = false;

        // ------------------------------------------------------------------
        // PHASE A: Single-Target Exclusive Cone Sweep (largest cones first!)
        // ------------------------------------------------------------------
        let mut t_cones: Vec<(usize, u64, u16, BitSet512)> = Vec::with_capacity(p.targets.len());
        for &t in &p.targets {
            if let Some(tid) = idx.val_to_id.get(t) {
                if (tid as usize) >= idx.n_starts {
                    let mut drop = BitSet512::empty();
                    drop.set(tid as usize);
                    let (cone, csize) = idx.exclusive_cone(&p.targets, &drop);
                    if csize >= 2 {
                        t_cones.push((csize, t, tid, cone));
                    }
                }
            }
        }
        t_cones.sort_unstable_by(|a, b| b.0.cmp(&a.0));

        for (csize, t, tid, cone) in t_cones {
            let cands = find_mitm_candidates(&idx, t, &cone, csize, true);
            let had_cands = !cands.is_empty();
            let mut hit = false;
            for cand in cands {
                if let Some(prog) =
                    try_splice_and_schedule(p, &idx, &cone, &cand.exprs, current.len() - 1)
                {
                    if prog.len() < current.len() {
                        current = prog;
                        if current.len() < best.len() {
                            best = current.clone();
                        }
                        improved_this_pass = true;
                        hit = true;
                        break;
                    }
                }
            }
            // ONLY run local-live retry when full D_rem actually found shorter cands that spilled >48 regs!
            if !hit && had_cands && csize >= 4 {
                let t_pc = idx.live_lo[tid as usize];
                let mut local_forb = cone;
                for id in idx.n_starts..idx.vals.len() {
                    if idx.live_hi[id] + 24 < t_pc || idx.live_lo[id] > t_pc + 24 {
                        local_forb.set(id);
                    }
                }
                let local_cands = find_mitm_candidates(&idx, t, &local_forb, csize, true);
                for cand in local_cands {
                    if let Some(prog) =
                        try_splice_and_schedule(p, &idx, &cone, &cand.exprs, current.len() - 1)
                    {
                        if prog.len() < current.len() {
                            current = prog;
                            if current.len() < best.len() {
                                best = current.clone();
                            }
                            improved_this_pass = true;
                            break;
                        }
                    }
                }
            }
            if improved_this_pass {
                break;
            }
        }
        if improved_this_pass {
            continue;
        }

        // ------------------------------------------------------------------
        // PHASE B: Internal-Node Reverse-Dominator Cone Sweep (shrinks trunk!)
        // ------------------------------------------------------------------
        let mut u_cones: Vec<(usize, u64, u16, BitSet512, BitSet512)> = Vec::new();
        for id in idx.n_starts..idx.vals.len() {
            let v = idx.vals[id];
            if target_set.contains(&v) {
                continue;
            }
            let (cone, forb, csize) = idx.rev_dom_cone(&p.targets, id as u16);
            if csize >= 2 {
                u_cones.push((csize, v, id as u16, cone, forb));
            }
        }
        u_cones.sort_unstable_by(|a, b| b.0.cmp(&a.0));

        for (csize, v, uid, cone, forb) in u_cones.into_iter().take(28) {
            let cands = find_mitm_candidates(&idx, v, &forb, csize, csize >= 4);
            let had_cands = !cands.is_empty();
            let mut hit = false;
            for cand in cands {
                if let Some(prog) =
                    try_splice_and_schedule(p, &idx, &cone, &cand.exprs, current.len() - 1)
                {
                    if prog.len() < current.len() {
                        current = prog;
                        if current.len() < best.len() {
                            best = current.clone();
                        }
                        improved_this_pass = true;
                        hit = true;
                        break;
                    }
                }
            }
            if !hit && had_cands && csize >= 4 {
                let u_pc = idx.live_lo[uid as usize];
                let mut local_forb = forb;
                for id in idx.n_starts..idx.vals.len() {
                    if idx.live_hi[id] + 24 < u_pc || idx.live_lo[id] > u_pc + 24 {
                        local_forb.set(id);
                    }
                }
                let local_cands = find_mitm_candidates(&idx, v, &local_forb, csize, true);
                for cand in local_cands {
                    if let Some(prog) =
                        try_splice_and_schedule(p, &idx, &cone, &cand.exprs, current.len() - 1)
                    {
                        if prog.len() < current.len() {
                            current = prog;
                            if current.len() < best.len() {
                                best = current.clone();
                            }
                            improved_this_pass = true;
                            break;
                        }
                    }
                }
            }
            if improved_this_pass {
                break;
            }
        }
        if improved_this_pass {
            continue;
        }

        if t0.elapsed().as_millis() > budget_ms {
            break;
        }

        // ------------------------------------------------------------------
        // PHASE C: 2-Target Shared-Cone & Adjacent-Sorted Pair Destroy & Repair
        // ------------------------------------------------------------------
        let mut single_sz: Vec<(u64, u16, usize)> = Vec::with_capacity(p.targets.len());
        for &t in &p.targets {
            if let Some(tid) = idx.val_to_id.get(t) {
                if (tid as usize) >= idx.n_starts {
                    let mut drop = BitSet512::empty();
                    drop.set(tid as usize);
                    let (_, sz) = idx.exclusive_cone(&p.targets, &drop);
                    single_sz.push((t, tid, sz));
                }
            }
        }
        let mut pairs: Vec<(usize, usize, u64, u16, u64, u16, BitSet512)> = Vec::new();
        for i in 0..single_sz.len() {
            let (ti, idi, si) = single_sz[i];
            for j in (i + 1)..single_sz.len() {
                let (tj, idj, sj) = single_sz[j];
                let mut drop = BitSet512::empty();
                drop.set(idi as usize);
                drop.set(idj as usize);
                let (cone, sij) = idx.exclusive_cone(&p.targets, &drop);
                let bonus = sij.saturating_sub(si + sj);
                if bonus >= 1 && sij >= 4 {
                    pairs.push((bonus, sij, ti, idi, tj, idj, cone));
                }
            }
        }
        let mut by_val = single_sz.clone();
        by_val.sort_unstable_by_key(|x| x.0);
        let mut adj_cands: Vec<(u64, usize, u64, u16, u64, u16, BitSet512)> = Vec::new();
        for w in by_val.windows(2) {
            let (ti, idi, si) = w[0];
            let (tj, idj, sj) = w[1];
            if si >= 4 && sj >= 4 && tj > ti && (tj - ti) * 4 < tj {
                let mut drop = BitSet512::empty();
                drop.set(idi as usize);
                drop.set(idj as usize);
                let (cone, sij) = idx.exclusive_cone(&p.targets, &drop);
                adj_cands.push((tj - ti, sij, ti, idi, tj, idj, cone));
            }
        }
        adj_cands.sort_unstable_by_key(|x| x.0);
        for (_, sij, ti, idi, tj, idj, cone) in adj_cands.into_iter().take(4) {
            if !pairs.iter().any(|p| (p.3 == idi && p.5 == idj) || (p.3 == idj && p.5 == idi)) {
                pairs.push((0, sij, ti, idi, tj, idj, cone));
            }
        }
        pairs.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.cmp(&a.1)));

        'pair_loop: for (_, sij, ti, _idi, tj, _idj, cone) in pairs.into_iter().take(8) {
            if t0.elapsed().as_millis() > budget_ms + 2_000 {
                break;
            }
            for (t_first, t_second) in [(ti, tj), (tj, ti)] {
                let cap1 = sij.saturating_sub(1).min(9);
                let cands1 = find_mitm_candidates(&idx, t_first, &cone, cap1, true);
                for c1 in cands1.into_iter().take(2) {
                    let rem_cap = sij.saturating_sub(c1.cost);
                    if rem_cap <= 1 {
                        continue;
                    }
                    let diff = t_second.abs_diff(t_first);
                    let mut cands2 = find_mitm_candidates(&idx, t_second, &cone, rem_cap, rem_cap >= 5);
                    if rem_cap > 2 {
                        let d_cands = find_mitm_candidates(&idx, diff, &cone, rem_cap - 1, rem_cap >= 6);
                        for mut dc in d_cands {
                            let op = if t_second > t_first { Op::Add } else { Op::Sub };
                            dc.exprs.push((t_second, Expr(op, t_first, diff)));
                            dc.cost += 1;
                            cands2.push(dc);
                        }
                        cands2.sort_unstable_by_key(|c| (c.cost, c.span_pen));
                    }
                    for c2 in cands2.into_iter().take(2) {
                        if c1.cost + c2.cost >= sij {
                            continue;
                        }
                        let mut both = c1.exprs.clone();
                        both.extend_from_slice(&c2.exprs);
                        if let Some(prog) =
                            try_splice_and_schedule(p, &idx, &cone, &both, current.len() - 1)
                        {
                            if prog.len() < current.len() {
                                current = prog;
                                if current.len() < best.len() {
                                    best = current.clone();
                                }
                                improved_this_pass = true;
                                break 'pair_loop;
                            }
                        }
                    }
                }
            }
        }
        if improved_this_pass {
            continue;
        }

        // ------------------------------------------------------------------
        // PHASE C2 (GEN-5 WEAPON #3): Live-Snapshot 44-Reg BankIndex (F2±F2, F2*F2±F1, a^2+b)!
        // Runs ONLY on top 4 stubborn large cones (csize >= 6) when F1-MITM stalled!
        // ------------------------------------------------------------------
        if t0.elapsed().as_millis() < budget_ms {
            let mut big_cones: Vec<(usize, u64, u16, BitSet512)> = Vec::new();
            for &t in &p.targets {
                if let Some(tid) = idx.val_to_id.get(t) {
                    if (tid as usize) >= idx.n_starts {
                        let mut drop = BitSet512::empty();
                        drop.set(tid as usize);
                        let (cone, csize) = idx.exclusive_cone(&p.targets, &drop);
                        if csize >= 6 {
                            big_cones.push((csize, t, tid, cone));
                        }
                    }
                }
            }
            big_cones.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            for (csize, t, tid, cone) in big_cones.into_iter().take(4) {
                if t0.elapsed().as_millis() > budget_ms + 1_500 {
                    break;
                }
                let t_pc = idx.live_lo[tid as usize];
                let mut live_vals: Vec<u64> = Vec::with_capacity(44);
                for id in 0..idx.vals.len() {
                    if !cone.has(id)
                        && (id < idx.n_starts
                            || (idx.live_lo[id] <= t_pc && idx.live_hi[id] + 12 >= t_pc))
                    {
                        let v = idx.vals[id];
                        if !live_vals.contains(&v) {
                            live_vals.push(v);
                        }
                    }
                }
                if live_vals.len() > 42 {
                    // Prioritize starts + closest anchor + diverse small/mid values
                    live_vals = select_living_pool(&live_vals, &p.starting_values, t, 42);
                }
                if live_vals.len() < 8 {
                    continue;
                }
                let b = Bank {
                    vals: live_vals.clone(),
                    setup: Vec::new(),
                    limit: p.value_limit,
                };
                let bidx = BankIndex::build(b, true);
                let f2_divs = bidx.build_f2_scan_divs(&[t], 4_000);
                // Try direct T AND closest live anchor differential!
                let mut cand_insts: Option<(Vec<Inst>, Option<(u64, bool)>)> = None;
                let mut best_c = csize;
                if let Some(pl) = bidx.solve_target(t, best_c, &f2_divs, 60, true) {
                    if pl.cost() < best_c {
                        let mut tmp = Vec::with_capacity(pl.cost());
                        bidx.emit_plan(&pl, &mut tmp);
                        best_c = pl.cost();
                        cand_insts = Some((tmp, None));
                    }
                }
                // Also try closest anchor in live_vals!
                let mut best_anc: Option<(u64, u64, bool)> = None;
                for &av in &live_vals {
                    if av != t && av >= t / 4 {
                        let d = t.abs_diff(av);
                        if d < t / 3 && best_anc.is_none_or(|ba| d < ba.0) {
                            best_anc = Some((d, av, t < av));
                        }
                    }
                }
                if let Some((diff, av, is_sub)) = best_anc {
                    if best_c > 2 {
                        if let Some(pl) = bidx.solve_target(diff, best_c - 1, &f2_divs, 50, true) {
                            if pl.cost() + 1 < best_c {
                                let mut tmp = Vec::with_capacity(pl.cost());
                                bidx.emit_plan(&pl, &mut tmp);
                                cand_insts = Some((tmp, Some((av, is_sub))));
                            }
                        }
                    }
                }
                if let Some((insts, anc_opt)) = cand_insts {
                    let mut vregs = [0u64; REGISTERS];
                    for (i, &bv) in live_vals.iter().enumerate() {
                        vregs[i] = bv;
                    }
                    let mut exprs: Vec<(u64, Expr)> = Vec::with_capacity(insts.len() + 1);
                    let mut ok = true;
                    for Inst(op, ra, rb, rd) in insts {
                        let av = vregs[ra as usize];
                        let bv = vregs[rb as usize];
                        if let Some(rv) = evaluate(op, av, bv, p.value_limit) {
                            vregs[rd as usize] = rv;
                            exprs.push((rv, Expr(op, av, bv)));
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        if let Some((av, is_sub)) = anc_opt {
                            let diff = t.abs_diff(av);
                            exprs.push((
                                t,
                                Expr(if is_sub { Op::Sub } else { Op::Add }, av, diff),
                            ));
                        }
                        if exprs.last().is_some_and(|&(v, _)| v == t) {
                            if let Some(prog) =
                                try_splice_and_schedule(p, &idx, &cone, &exprs, current.len() - 1)
                            {
                                if prog.len() < current.len() {
                                    current = prog;
                                    if current.len() < best.len() {
                                        best = current.clone();
                                    }
                                    improved_this_pass = true;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            if improved_this_pass {
                continue;
            }
        }

        // ------------------------------------------------------------------
        // PHASE D: Tabu-Memory Equal-Cost / +1 Basin-Escape Jump!
        // ------------------------------------------------------------------
        if jumps_used < max_jumps && t0.elapsed().as_millis() < budget_ms {
            jumps_used += 1;
            rng = mix64(rng.wrapping_add(pass as u64 + 17));
            let mut jump_cands: Vec<(usize, u64, BitSet512)> = Vec::new();
            for &t in &p.targets {
                if let Some(tid) = idx.val_to_id.get(t) {
                    if (tid as usize) >= idx.n_starts {
                        let mut drop = BitSet512::empty();
                        drop.set(tid as usize);
                        let (cone, csize) = idx.exclusive_cone(&p.targets, &drop);
                        if csize >= 4 {
                            jump_cands.push((csize, t, cone));
                        }
                    }
                }
            }
            if !jump_cands.is_empty() {
                jump_cands.sort_unstable_by(|a, b| b.0.cmp(&a.0));
                let pick = (rng as usize) % jump_cands.len().min(8);
                let (csize, t, cone) = &jump_cands[pick];
                let tol = if jumps_used == max_jumps { 1 } else { 0 };
                let alt_cands = find_mitm_candidates(&idx, *t, cone, csize + 1 + tol, true);
                let mut jumped = false;
                for cand in alt_cands {
                    if let Some(prog) =
                        try_splice_and_schedule(p, &idx, cone, &cand.exprs, current.len() + tol)
                    {
                        if prog != current && prog.len() <= current.len() + tol {
                            if prog.len() < best.len() {
                                best = prog.clone();
                            }
                            current = prog;
                            jumped = true;
                            break;
                        }
                    }
                }
                if jumped {
                    continue;
                }
            }
        }
        break;
    }

    best
}

// ============================================================================
// 5B. GEN-6 WEAPONS: MULTI-DONOR CROSSOVER + JOINT SHARED-HUB DESCENT + K-TARGET LNS
// ============================================================================

/// GEN-6 WEAPON #4: Multi-Donor Sub-DAG Crossover & Hub-Cluster Transplant!
/// Transplants single-target cones AND multi-target hub clusters (`2..=14` targets)
/// from external verified donor solutions (Moonshot exact `/`, Astra Theorem-B, v7, etc.)
/// into the current best program whenever global CSE + Cost-Aware Belady strictly cuts ops!
pub fn donor_crossover_graft(
    p: &Puzzle,
    incumbent: &[Inst],
    donors: &[&Program],
) -> Program {
    let mut best = compact_program(p, incumbent);
    if verify(p, &best, Coverage::InitialAndWrites).is_err() {
        return incumbent.to_vec();
    }
    if donors.is_empty() {
        return best;
    }

    let mut changed = true;
    let mut rounds = 0usize;
    while changed && rounds < 4 {
        changed = false;
        rounds += 1;
        let Some(idx_inc) = DagMitmIndex::build(p, &best) else {
            break;
        };

        for donor in donors {
            if *donor == &best {
                continue;
            }
            let Some(idx_don) = DagMitmIndex::build(p, donor) else {
                continue;
            };

            // Build helper: extract all donor SSA exprs needed for `subset_targets`
            let extract_donor_sub = |subset: &[u64]| -> Vec<(u64, Expr)> {
                let mut need = BitSet512::empty();
                let mut stk: Vec<u16> = Vec::with_capacity(64);
                for &tv in subset {
                    if let Some(id) = idx_don.val_to_id.get(tv) {
                        if (id as usize) >= idx_don.n_starts && !need.has(id as usize) {
                            need.set(id as usize);
                            stk.push(id);
                        }
                    }
                }
                while let Some(u) = stk.pop() {
                    if let Some((_, a, b)) = idx_don.defs[u as usize] {
                        if (a as usize) >= idx_don.n_starts && !need.has(a as usize) {
                            need.set(a as usize);
                            stk.push(a);
                        }
                        if (b as usize) >= idx_don.n_starts && !need.has(b as usize) {
                            need.set(b as usize);
                            stk.push(b);
                        }
                    }
                }
                let mut out = Vec::new();
                for id in idx_don.n_starts..idx_don.vals.len() {
                    if need.has(id) {
                        if let Some((op, ia, ib)) = idx_don.defs[id] {
                            out.push((
                                idx_don.vals[id],
                                Expr(op, idx_don.vals[ia as usize], idx_don.vals[ib as usize]),
                            ));
                        }
                    }
                }
                out
            };

            // Collect candidate target subsets from Donor:
            // (A) Every individual target T_i
            // (B) Every multi-target hub cluster S(u_d) (2..=14 targets) in Donor (especially exact `/` hubs!)
            let mut subsets: Vec<(bool, Vec<u64>)> = Vec::new();
            for &t in &p.targets {
                subsets.push((false, vec![t]));
            }
            // Compute target reachability bitmask in Donor (supports up to 64 targets!)
            let nt = p.targets.len().min(64);
            let mut t_mask = vec![0u64; idx_don.vals.len()];
            for (ti, &tv) in p.targets.iter().take(nt).enumerate() {
                if let Some(id) = idx_don.val_to_id.get(tv) {
                    t_mask[id as usize] |= 1u64 << ti;
                }
            }
            for id in (idx_don.n_starts..idx_don.vals.len()).rev() {
                let m = t_mask[id];
                if m != 0 {
                    if let Some((_, a, b)) = idx_don.defs[id] {
                        t_mask[a as usize] |= m;
                        t_mask[b as usize] |= m;
                    }
                }
            }
            let mut seen_masks: HashSet<u64> = HashSet::new();
            for id in idx_don.n_starts..idx_don.vals.len() {
                let m = t_mask[id];
                let pop = m.count_ones() as usize;
                if (2..=14).contains(&pop) && seen_masks.insert(m) {
                    let is_div = matches!(idx_don.defs[id], Some((Op::Div, _, _)));
                    let mut sub = Vec::with_capacity(pop);
                    for ti in 0..nt {
                        if (m >> ti) & 1 != 0 {
                            sub.push(p.targets[ti]);
                        }
                    }
                    subsets.push((is_div, sub));
                }
            }
            // Prioritize exact-`/` clusters first!
            subsets.sort_by_key(|(is_div, sub)| (!*is_div, sub.len()));

            for (_, subset) in subsets.into_iter().take(60) {
                let mut drop_ids = BitSet512::empty();
                for &tv in &subset {
                    if let Some(id) = idx_inc.val_to_id.get(tv) {
                        if (id as usize) >= idx_inc.n_starts {
                            drop_ids.set(id as usize);
                        }
                    }
                }
                let (cone_inc, old_sz) = idx_inc.exclusive_cone(&p.targets, &drop_ids);
                if old_sz < 2 {
                    continue;
                }
                let don_exprs = extract_donor_sub(&subset);
                // Quick exact lower bound on new ops: count donor nodes NOT already in Inc_keep!
                let mut new_cnt = 0usize;
                for &(v, _) in &don_exprs {
                    if idx_inc.lookup_f0(v, &cone_inc).is_none() {
                        new_cnt += 1;
                    }
                }
                if new_cnt >= old_sz {
                    continue;
                }
                // Splice donor sub-DAG in place of cone_inc!
                let mut comb: Vec<(u64, Expr)> = Vec::with_capacity(idx_inc.vals.len() + new_cnt);
                for id in idx_inc.n_starts..idx_inc.vals.len() {
                    if !cone_inc.has(id) {
                        if let Some((op, ia, ib)) = idx_inc.defs[id] {
                            comb.push((
                                idx_inc.vals[id],
                                Expr(op, idx_inc.vals[ia as usize], idx_inc.vals[ib as usize]),
                            ));
                        }
                    }
                }
                comb.extend(don_exprs);
                if let Some(prog) = belady_schedule_v4(p, &comb, best.len() - 1) {
                    if prog.len() < best.len() {
                        best = prog;
                        changed = true;
                        break;
                    }
                }
            }
            if changed {
                break;
            }
        }
    }
    best
}

/// GEN-6 WEAPON #2: Joint Multi-Target Shared-Hub Promotion & Coordinate Descent!
/// Collects equal-cost (`c_i`) AND `+1`-cost (`c_i + 1`) syntheses across ALL targets simultaneously,
/// identifies non-bank intermediate hubs `h` shared by `k >= 2` targets whose joint CSE savings
/// strictly outweigh `cost(h)`, and splices ALL `k` target cones together via `belady_schedule_v4`!
fn joint_shared_hub_descent(
    p: &Puzzle,
    incumbent: &[Inst],
    budget_ms: u128,
    max_rounds: usize,
) -> Program {
    let mut best = compact_program(p, incumbent);
    if verify(p, &best, Coverage::InitialAndWrites).is_err() {
        return incumbent.to_vec();
    }
    let t0 = Instant::now();

    for _round in 0..max_rounds {
        if t0.elapsed().as_millis() > budget_ms {
            break;
        }
        let Some(idx) = DagMitmIndex::build(p, &best) else {
            break;
        };

        // Map: candidate shared hub value `h` -> best `(target_idx, target_val, cone, old_c, cand)` per target!
        let mut hub_users: HashMap<u64, Vec<(usize, u64, BitSet512, usize, MitmCand)>> =
            HashMap::with_capacity(512);

        for (ti, &t) in p.targets.iter().enumerate() {
            if t0.elapsed().as_millis() > budget_ms {
                break;
            }
            let Some(tid) = idx.val_to_id.get(t) else {
                continue;
            };
            if (tid as usize) < idx.n_starts {
                continue;
            }
            let mut drop = BitSet512::empty();
            drop.set(tid as usize);
            let (cone, csize) = idx.exclusive_cone(&p.targets, &drop);
            if csize < 3 {
                continue;
            }
            // Collect candidates up to `csize + 1` (cost_cap = csize + 2!) to discover shared 1-op & 2-op hubs!
            let cands = find_mitm_candidates(&idx, t, &cone, (csize + 2).min(9), csize >= 5);
            let mut seen_h_for_t: HashSet<u64> = HashSet::new();
            for cand in cands {
                for &(iv, _) in &cand.exprs {
                    if iv != t && !idx.val_to_id.contains(iv) && seen_h_for_t.insert(iv) {
                        hub_users
                            .entry(iv)
                            .or_default()
                            .push((ti, t, cone, csize, cand.clone()));
                    }
                }
            }
        }

        // Rank shared hubs by estimated net multi-target savings!
        let mut ranked_hubs: Vec<(isize, u64, Vec<(usize, u64, BitSet512, usize, MitmCand)>)> =
            Vec::new();
        for (h, mut users) in hub_users {
            if users.len() < 2 {
                continue;
            }
            // Prefer users with smallest (cand.cost - old_c)
            users.sort_by_key(|u| (u.4.cost as isize - u.3 as isize, u.4.span_pen));
            users.truncate(6);
            // Estimate exact joint ops via deduplicated value set!
            let mut drop_all = BitSet512::empty();
            for &(ti, _, _, _, _) in &users {
                if let Some(tid) = idx.val_to_id.get(p.targets[ti]) {
                    drop_all.set(tid as usize);
                }
            }
            let (cone_all, old_tot) = idx.exclusive_cone(&p.targets, &drop_all);
            // Filter users whose candidate expressions don't depend on anything inside cone_all!
            let valid_users: Vec<_> = users
                .into_iter()
                .filter(|(_, _, _, _, cand)| {
                    let mut loc: HashSet<u64> = HashSet::new();
                    for &(v, Expr(_, a, b)) in &cand.exprs {
                        let a_ok = idx.lookup_f0(a, &cone_all).is_some() || loc.contains(&a);
                        let b_ok = idx.lookup_f0(b, &cone_all).is_some() || loc.contains(&b);
                        if !a_ok || !b_ok {
                            return false;
                        }
                        loc.insert(v);
                    }
                    true
                })
                .collect();
            if valid_users.len() < 2 {
                continue;
            }
            // Recompute exact combined cone & unique new ops!
            let mut drop_v = BitSet512::empty();
            for &(ti, _, _, _, _) in &valid_users {
                if let Some(tid) = idx.val_to_id.get(p.targets[ti]) {
                    drop_v.set(tid as usize);
                }
            }
            let (cone_v, old_v) = idx.exclusive_cone(&p.targets, &drop_v);
            let mut uniq_new: HashSet<u64> = HashSet::new();
            for (_, _, _, _, cand) in &valid_users {
                for &(v, _) in &cand.exprs {
                    if idx.lookup_f0(v, &cone_v).is_none() {
                        uniq_new.insert(v);
                    }
                }
            }
            let gain = old_v as isize - uniq_new.len() as isize;
            if gain >= 1 && old_v == old_tot || gain >= 1 {
                ranked_hubs.push((gain, h, valid_users));
            }
        }
        ranked_hubs.sort_unstable_by(|a, b| b.0.cmp(&a.0));

        let mut improved = false;
        for (_, _h, users) in ranked_hubs.into_iter().take(16) {
            let mut drop_v = BitSet512::empty();
            for &(ti, _, _, _, _) in &users {
                if let Some(tid) = idx.val_to_id.get(p.targets[ti]) {
                    drop_v.set(tid as usize);
                }
            }
            let (cone_v, _) = idx.exclusive_cone(&p.targets, &drop_v);
            let mut new_exprs: Vec<(u64, Expr)> = Vec::new();
            for (_, _, _, _, cand) in &users {
                new_exprs.extend_from_slice(&cand.exprs);
            }
            if let Some(prog) = try_splice_and_schedule(p, &idx, &cone_v, &new_exprs, best.len() - 1) {
                if prog.len() < best.len() {
                    best = prog;
                    improved = true;
                    break;
                }
            }
        }
        if !improved {
            break;
        }
    }
    best
}

/// GEN-6 WEAPON #3: Multi-Target `k=3..5` Cluster Destroy-and-Repair LNS!
/// Destroys either a high-fanout internal hub's `k=3..5` target cluster OR `k=3..4` adjacent
/// sorted targets with minimal gap span, then sequentially re-synthesizes all `k` targets with
/// live intermediate accumulation + differential chaining + Gauss-Lattice `/`!
fn multi_target_k_lns(
    p: &Puzzle,
    incumbent: &[Inst],
    budget_ms: u128,
    max_rounds: usize,
) -> Program {
    let mut best = compact_program(p, incumbent);
    if verify(p, &best, Coverage::InitialAndWrites).is_err() {
        return incumbent.to_vec();
    }
    let t0 = Instant::now();

    for _round in 0..max_rounds {
        if t0.elapsed().as_millis() > budget_ms {
            break;
        }
        let Some(idx) = DagMitmIndex::build(p, &best) else {
            break;
        };

        // Gather candidate k=3..5 clusters:
        // (1) Internal high-fanout hubs feeding 3..=5 targets
        // (2) Consecutive sorted 3-target windows with tight differential gaps!
        let nt = p.targets.len().min(64);
        let mut t_mask = vec![0u64; idx.vals.len()];
        for (ti, &tv) in p.targets.iter().take(nt).enumerate() {
            if let Some(id) = idx.val_to_id.get(tv) {
                t_mask[id as usize] |= 1u64 << ti;
            }
        }
        for id in (idx.n_starts..idx.vals.len()).rev() {
            let m = t_mask[id];
            if m != 0 {
                if let Some((_, a, b)) = idx.defs[id] {
                    t_mask[a as usize] |= m;
                    t_mask[b as usize] |= m;
                }
            }
        }

        let mut clusters: Vec<(usize, Vec<u64>, BitSet512)> = Vec::new();
        let mut seen_masks: HashSet<u64> = HashSet::new();
        for id in idx.n_starts..idx.vals.len() {
            let m = t_mask[id];
            let pop = m.count_ones() as usize;
            if (3..=5).contains(&pop) && seen_masks.insert(m) {
                let mut drop = BitSet512::empty();
                let mut tlist = Vec::with_capacity(pop);
                for ti in 0..nt {
                    if (m >> ti) & 1 != 0 {
                        let tv = p.targets[ti];
                        tlist.push(tv);
                        if let Some(tid) = idx.val_to_id.get(tv) {
                            drop.set(tid as usize);
                        }
                    }
                }
                let (cone, sz) = idx.exclusive_cone(&p.targets, &drop);
                if sz >= pop * 3 {
                    clusters.push((sz, tlist, cone));
                }
            }
        }
        // Adjacent sorted 3-target clusters
        let mut sorted_t: Vec<(u64, usize)> = p.targets.iter().copied().enumerate().map(|(i, v)| (v, i)).collect();
        sorted_t.sort_unstable();
        for w in sorted_t.windows(3) {
            let (t0v, i0) = w[0];
            let (t1v, i1) = w[1];
            let (t2v, i2) = w[2];
            if i0 < 64 && i1 < 64 && i2 < 64 && t2v > t0v && (t2v - t0v) * 4 < t2v {
                let m = (1u64 << i0) | (1u64 << i1) | (1u64 << i2);
                if seen_masks.insert(m) {
                    let mut drop = BitSet512::empty();
                    for &tv in &[t0v, t1v, t2v] {
                        if let Some(tid) = idx.val_to_id.get(tv) {
                            drop.set(tid as usize);
                        }
                    }
                    let (cone, sz) = idx.exclusive_cone(&p.targets, &drop);
                    if sz >= 12 {
                        clusters.push((sz, vec![t0v, t1v, t2v], cone));
                    }
                }
            }
        }
        clusters.sort_unstable_by(|a, b| b.0.cmp(&a.0));

        let mut improved = false;
        'cl_loop: for (old_sz, mut tlist, cone) in clusters.into_iter().take(6) {
            if t0.elapsed().as_millis() > budget_ms {
                break;
            }
            tlist.sort_unstable();
            let rev_list: Vec<u64> = tlist.iter().copied().rev().collect();
            for ord in [&tlist, &rev_list] {
                // Sequentially re-synthesize ord[0], ord[1], ... updating `built_vals` for differential chaining!
                let mut acc_exprs: Vec<(u64, Expr)> = Vec::new();
                let mut built_targets: Vec<u64> = Vec::new();
                let mut rem_budget = old_sz;
                let mut ok = true;

                for &tv in ord {
                    if rem_budget <= 1 {
                        ok = false;
                        break;
                    }
                    let cap = rem_budget.min(9);
                    let mut cands = find_mitm_candidates(&idx, tv, &cone, cap, cap >= 5);
                    // Also try differential from already-rebuilt targets in this cluster!
                    for &prev_t in &built_targets {
                        let diff = tv.abs_diff(prev_t);
                        if diff > 0 && cap > 2 {
                            let dcands = find_mitm_candidates(&idx, diff, &cone, cap - 1, cap >= 6);
                            for mut dc in dcands {
                                let op = if tv > prev_t { Op::Add } else { Op::Sub };
                                dc.exprs.push((tv, Expr(op, prev_t, diff)));
                                dc.cost += 1;
                                cands.push(dc);
                            }
                        }
                    }
                    cands.sort_unstable_by_key(|c| (c.cost, c.span_pen));
                    if let Some(best_c) = cands.into_iter().next() {
                        if best_c.cost >= rem_budget {
                            ok = false;
                            break;
                        }
                        rem_budget -= best_c.cost;
                        acc_exprs.extend(best_c.exprs);
                        built_targets.push(tv);
                    } else {
                        ok = false;
                        break;
                    }
                }

                if ok && acc_exprs.len() < old_sz {
                    if let Some(prog) =
                        try_splice_and_schedule(p, &idx, &cone, &acc_exprs, best.len() - 1)
                    {
                        if prog.len() < best.len() {
                            best = prog;
                            improved = true;
                            break 'cl_loop;
                        }
                    }
                }
            }
        }
        if !improved {
            break;
        }
    }
    best
}

/// GEN-5 WEAPON #1: Hybrid Sub-DAG Grafting!
/// Drops ONLY the exclusive cone of the Bilinear targets inside `incumbent` and splices in
/// our Theorem 1A+1B+1C Register-Aware Bilinear core (sharing starts + CSE + Cost-Aware Belady!),
/// preserving the incumbent's already-optimized independent half intact!
fn graft_bilinear_into_incumbent(
    p: &Puzzle,
    incumbent: &[Inst],
    max_len: usize,
) -> Option<Program> {
    let (bilin_dag, _u_basis, cov_set) = build_bilinear_dag_core(p, 0.25)?;
    let idx = DagMitmIndex::build(p, incumbent)?;
    let mut drop_ids = BitSet512::empty();
    let mut drop_cnt = 0usize;
    for &ti in &cov_set {
        if let Some(id) = idx.val_to_id.get(p.targets[ti]) {
            if (id as usize) >= idx.n_starts {
                drop_ids.set(id as usize);
                drop_cnt += 1;
            }
        }
    }
    if drop_cnt < 5 {
        return None;
    }
    let (cone_bilin, _cone_sz) = idx.exclusive_cone(&p.targets, &drop_ids);

    // Extract incumbent's kept independent half!
    let mut inc_keep: Vec<(u64, Expr)> = Vec::with_capacity(idx.vals.len());
    for id in idx.n_starts..idx.vals.len() {
        if !cone_bilin.has(id) {
            if let Some((op, ia, ib)) = idx.defs[id] {
                inc_keep.push((
                    idx.vals[id],
                    Expr(op, idx.vals[ia as usize], idx.vals[ib as usize]),
                ));
            }
        }
    }

    let mut best_graft: Option<Program> = None;
    // Order A: Bilinear FIRST, Incumbent Indep SECOND
    let mut comb_a = Vec::with_capacity(bilin_dag.exprs.len() + inc_keep.len());
    comb_a.extend_from_slice(&bilin_dag.exprs);
    comb_a.extend_from_slice(&inc_keep);
    if let Some(pa) = belady_schedule_v4(p, &comb_a, max_len) {
        best_graft = Some(pa);
    }

    // Order B: Incumbent Indep FIRST, Bilinear SECOND
    let cap_b = best_graft.as_ref().map_or(max_len, |b| b.len().saturating_sub(1));
    let mut comb_b = Vec::with_capacity(bilin_dag.exprs.len() + inc_keep.len());
    comb_b.extend_from_slice(&inc_keep);
    comb_b.extend_from_slice(&bilin_dag.exprs);
    if let Some(pb) = belady_schedule_v4(p, &comb_b, cap_b) {
        best_graft = Some(pb);
    }

    best_graft
}

// ============================================================================
// 6. CLASSIFIER (MODE-DECADE FIXED!) & UNIFIED GRANDMASTER V4 DISPATCHER
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PuzzleClassV4 {
    Tiny,
    Independent,
    Mixed,
    PlantedDag,
}

pub fn classify_puzzle_v4(p: &Puzzle) -> PuzzleClassV4 {
    let max_t = *p.targets.iter().max().unwrap_or(&0);
    let max_s = *p.starting_values.iter().max().unwrap_or(&0);
    if max_t <= 80 && p.targets.len() <= 6 {
        return PuzzleClassV4::Tiny;
    }
    if max_s > 35 {
        return PuzzleClassV4::Independent;
    }
    // Fixed Mixed detector: check mode digit length >= 10 covering >= 40% of targets!
    if p.targets.len() >= 15 {
        let mut dig_cnt = [0usize; 22];
        for &t in &p.targets {
            let d = t.to_string().len().min(21);
            dig_cnt[d] += 1;
        }
        let mode_cnt = dig_cnt[10..].iter().copied().max().unwrap_or(0);
        if mode_cnt * 100 >= p.targets.len() * 40 {
            return PuzzleClassV4::Mixed;
        }
    }
    PuzzleClassV4::PlantedDag
}

pub fn solve_puzzle_v4(
    p: &Puzzle,
    incumbent: Option<&Program>,
    donors: &[&Program],
    intensity: usize,
    lns_rounds: usize,
    seed: u64,
) -> (Option<Program>, &'static str) {
    let cls = classify_puzzle_v4(p);
    let mut best: Option<Program> = incumbent.cloned();
    let mut winner: &'static str = "incumbent";

    if let Some(inc) = incumbent {
        let comp = compact_program(p, inc);
        if comp.len() < inc.len() && verify(p, &comp, Coverage::InitialAndWrites).is_ok() {
            best = Some(comp);
            winner = "dag_compact";
        }
    }

    let consider = |best: &mut Option<Program>,
                    winner: &mut &'static str,
                    cand_opt: Option<Program>,
                    tag: &'static str| {
        if let Some(c) = cand_opt {
            let c = compact_program(p, &c);
            if verify(p, &c, Coverage::InitialAndWrites).is_ok() {
                if best.as_ref().is_none_or(|b| c.len() < b.len()) {
                    *best = Some(c);
                    *winner = tag;
                }
            }
        }
    };

    // Tiered Gen-6 compute allocation: focus 80% of runtime on the ~400 highest-cost puzzles!
    let max_bits = p.targets.iter().copied().max().unwrap_or(1).ilog2() + 1;
    let inc_len = best.as_ref().map_or(300, |b| b.len());
    let is_top_hard = match cls {
        PuzzleClassV4::Independent => max_bits >= 35,
        PuzzleClassV4::Mixed => max_bits >= 41 || inc_len >= 150,
        PuzzleClassV4::PlantedDag => inc_len >= 135 && max_bits >= 45,
        PuzzleClassV4::Tiny => false,
    };

    let cur_cap = |b: &Option<Program>, slack: usize| -> usize {
        b.as_ref().map_or(MAX_OPS, |p| p.len() + slack)
    };
    let lns_budget_ms: u128 = if intensity >= 2 {
        if is_top_hard { 16_000 } else { 3_000 }
    } else if intensity == 1 {
        if is_top_hard { 10_000 } else { 2_000 }
    } else {
        2_500
    };

    // 0. GEN-6 WEAPON #4: Instant Multi-Donor Sub-DAG Crossover (Moonshot `/` + Astra + v7 + Neon!)
    if !donors.is_empty() {
        if let Some(ref cur) = best.clone() {
            let crossed = donor_crossover_graft(p, cur, donors);
            consider(&mut best, &mut winner, Some(crossed), "gen6_donor_graft");
        }
    }

    // 1. Run Theorem 1A+1B+1C Bilinear + Hybrid Sub-DAG Grafting + ACD Hubs on ALL non-independent puzzles!
    match cls {
        PuzzleClassV4::Tiny => {
            consider(&mut best, &mut winner, solve_tiny_exact(p), "tiny_exact");
        }
        PuzzleClassV4::PlantedDag | PuzzleClassV4::Mixed => {
            let slack = if cls == PuzzleClassV4::PlantedDag { 40 } else { 18 };
            if let Some(inc_ref) = best.clone() {
                if let Some(grafted) = graft_bilinear_into_incumbent(p, &inc_ref, inc_ref.len() + 20) {
                    let polished = if lns_rounds > 0 {
                        cone_mitm_lns_v4(
                            p,
                            &grafted,
                            (lns_rounds / 2).max(8),
                            lns_budget_ms / 2,
                            seed ^ 7,
                        )
                    } else {
                        grafted
                    };
                    consider(&mut best, &mut winner, Some(polished), "gen5_hybrid_graft");
                }
            }
            if is_top_hard || best.is_none() {
                let cap = cur_cap(&best, slack);
                if let Some(bilin_prog) = solve_bilinear_thm1(p, cap, seed ^ 11) {
                    let polished = if lns_rounds > 0 {
                        cone_mitm_lns_v4(
                            p,
                            &bilin_prog,
                            (lns_rounds / 2).max(6),
                            lns_budget_ms / 2,
                            seed ^ 17,
                        )
                    } else {
                        bilin_prog
                    };
                    consider(
                        &mut best,
                        &mut winner,
                        Some(polished),
                        if cls == PuzzleClassV4::Mixed {
                            "thm1_thm4_mixed"
                        } else {
                            "thm1_bilinear"
                        },
                    );
                }
                let cap2 = cur_cap(&best, slack);
                if let Some(acd_prog) = solve_acd_hubs(p, cap2, seed ^ 29) {
                    let polished = if lns_rounds > 0 {
                        cone_mitm_lns_v4(
                            p,
                            &acd_prog,
                            (lns_rounds / 3).max(5),
                            lns_budget_ms / 2,
                            seed ^ 31,
                        )
                    } else {
                        acd_prog
                    };
                    consider(&mut best, &mut winner, Some(polished), "thm1_acd_hubs");
                }
            }
        }
        PuzzleClassV4::Independent => {
            if best.is_none() {
                let mut dag = SmartDag::new(p);
                if !dag.val_set.contains(&1) {
                    dag.add_op(Op::Div, p.starting_values[0], p.starting_values[0]);
                }
                if !dag.val_set.contains(&2) && p.value_limit >= 2 {
                    dag.add_op(Op::Add, 1, 1);
                }
                let rem: Vec<u64> = p
                    .targets
                    .iter()
                    .copied()
                    .filter(|t| !dag.val_set.contains(t))
                    .collect();
                let cap = cur_cap(&best, 18);
                if finish_dag_with_living_pool(p, &mut dag, &[], &rem, cap, seed ^ 53).is_some() {
                    if let Some(lp_prog) = belady_schedule_v4(p, &dag.exprs, cap) {
                        consider(&mut best, &mut winner, Some(lp_prog), "thm2_living_pool");
                    }
                }
            }
        }
    }

    // 2. GEN-6 WEAPON #2: Joint Multi-Target Shared-Hub Promotion & Coordinate Descent!
    if lns_rounds > 0 && cls != PuzzleClassV4::Tiny {
        if let Some(ref cur) = best.clone() {
            let hub_res = joint_shared_hub_descent(
                p,
                cur,
                if is_top_hard { lns_budget_ms / 2 } else { 1_200 },
                if is_top_hard { 4 } else { 1 },
            );
            consider(&mut best, &mut winner, Some(hub_res), "gen6_joint_hub_cd");
        }
    }

    // 3. GEN-6 WEAPON #3: Multi-Target `k=3..5` Cluster Destroy-and-Repair LNS (top hard puzzles)!
    if lns_rounds > 0 && is_top_hard {
        if let Some(ref cur) = best.clone() {
            let k_res = multi_target_k_lns(p, cur, lns_budget_ms / 2, 3);
            consider(&mut best, &mut winner, Some(k_res), "gen6_multi_k_lns");
        }
    }

    // 4. Final Deep Gauss-Lattice `/` + Cone-MITM + Rev-Dom + 2-Target + Live-F2 LNS Polish!
    if lns_rounds > 0 && cls != PuzzleClassV4::Tiny {
        if let Some(ref cur) = best {
            let passes = if is_top_hard {
                lns_rounds.max(16)
            } else {
                lns_rounds.min(6).max(3)
            };
            let lns_res = cone_mitm_lns_v4(p, cur, passes, lns_budget_ms, seed ^ 0xBEEF);
            if lns_res.len() < cur.len()
                && verify(p, &lns_res, Coverage::InitialAndWrites).is_ok()
            {
                best = Some(lns_res);
                winner = if winner == "incumbent" {
                    "gen6_cone_gauss_lns"
                } else {
                    "gen6_combo_win"
                };
            }
        }
    }

    (best, winner)
}
