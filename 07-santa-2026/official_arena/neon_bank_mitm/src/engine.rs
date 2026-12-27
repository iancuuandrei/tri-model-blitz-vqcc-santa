//! Unified Grandmaster Engines:
//! 1. Exact Tiny BFS Optimizer (`solve_tiny_exact`)
//! 2. Belady Optimal Furthest-in-the-Future Register Allocator (`belady_schedule`)
//! 3. Structural-Heuristic Planted-DAG + Hidden-Trunk + Continued-Fraction Rational Clustering
//!    + Smooth-Offset Multiplicative + Two-Phase Mixed Hybrid Solver (`solve_planted_dag_portfolio`)
//! 4. Adaptive-Memory Hill-or-Jump LNS + F2/F3-MITM Sub-DAG Re-Synthesizer (`adaptive_hill_jump_lns`)

use crate::bank_v2::{
    Bank, BankArchetype, BankIndex, MAX_BANK, construct_bank, solve_puzzle_bank_mitm,
    solve_with_bank,
};
use crate::dag::{Dag, Expr, FastBloom, FastU64Map, compact_program, mix64};
use referee::{Coverage, Inst, MAX_OPS, Op, Program, Puzzle, REGISTERS, evaluate, verify};
use std::collections::{HashMap, HashSet, VecDeque};

#[inline]
fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Non-Adjacent Form (NAF) Hamming weight of positive integer `n`:
/// exact minimum number of nonzero signed powers of two (+/- 2^k) summing to `n`.
#[inline]
pub fn naf_weight(mut n: u64) -> u32 {
    let mut w = 0u32;
    while n > 0 {
        if (n & 1) != 0 {
            let rem = n & 3;
            if rem == 3 {
                n = n.saturating_add(1);
            } else {
                n -= 1;
            }
            w += 1;
        }
        n >>= 1;
    }
    w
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

/// Continued-fraction convergents of a/b with p <= max_p, q <= max_q.
fn cf_convergents(mut a: u64, mut b: u64, max_p: u64, max_q: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::with_capacity(12);
    let (mut p0, mut p1) = (0u128, 1u128);
    let (mut q0, mut q1) = (1u128, 0u128);
    while b != 0 {
        let k = (a / b) as u128;
        let rem = a % b;
        let p2 = k * p1 + p0;
        let q2 = k * q1 + q0;
        if p2 > max_p as u128 || q2 > max_q as u128 {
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

/// Exact BFS optimizer for `tiny` puzzles (max_target <= 80, n_targets <= 6).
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

                    let mut cov = 0u64;
                    for (ti, &t) in p.targets.iter().enumerate() {
                        if nvals.binary_search(&t).is_ok() {
                            cov |= 1u64 << ti;
                        }
                    }
                    let expr = Expr(op, x, y);
                    if cov == target_mask_all {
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

// ============================================================================
// WEAPON 2: BELADY OPTIMAL FURTHEST-IN-THE-FUTURE REGISTER ALLOCATOR
// ============================================================================

/// Schedule an arbitrary sequence of SSA `(val, Expr)` into a 48-register Program
/// using dead-code elimination, CSE, and Belady optimal furthest-in-the-future
/// eviction with recursive rematerialization if live pressure ever exceeds 48!
pub fn belady_schedule(p: &Puzzle, raw_exprs: &[(u64, Expr)]) -> Option<Program> {
    // First try standard zero-spill min-pressure DAG scheduler (always minimal op count if it fits!)
    let mut dag = Dag::new(p);
    for &(_, e) in raw_exprs {
        dag.push(e);
    }
    if let Some(prog) = dag.schedule() {
        if verify(p, &prog, Coverage::InitialAndWrites).is_ok() {
            return Some(prog);
        }
    }

    // Build value -> defining Expr map (first legal definition) + prune unreachable nodes
    let mut def_map: HashMap<u64, Expr> = HashMap::with_capacity(raw_exprs.len() * 2);
    let mut order_vals: Vec<u64> = Vec::with_capacity(raw_exprs.len());
    let start_set: HashSet<u64> = p.starting_values.iter().copied().collect();
    for &(v, e) in raw_exprs {
        if !start_set.contains(&v) && !def_map.contains_key(&v) {
            def_map.insert(v, e);
            order_vals.push(v);
        }
    }
    // Mark reachable from targets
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
    if live_order.len() > MAX_OPS {
        return None;
    }

    // Precompute next-use index for Belady eviction!
    let mut use_positions: HashMap<u64, Vec<usize>> = HashMap::new();
    for (step, &v) in live_order.iter().enumerate() {
        if let Some(&Expr(_, a, b)) = def_map.get(&v) {
            use_positions.entry(a).or_default().push(step);
            if b != a {
                use_positions.entry(b).or_default().push(step);
            }
        }
    }

    let next_use_after = |val: u64, cur_step: usize, use_pos: &HashMap<u64, Vec<usize>>| -> usize {
        match use_pos.get(&val) {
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

    let mut reg_val = [0u64; REGISTERS];
    let mut val_reg: HashMap<u64, u8> = HashMap::with_capacity(64);
    for (i, &sv) in p.starting_values.iter().enumerate() {
        reg_val[i] = sv;
        val_reg.entry(sv).or_insert(i as u8);
    }

    let mut prog: Vec<Inst> = Vec::with_capacity(live_order.len() + 16);
    let mut covered: HashSet<u64> = p.starting_values.iter().copied().collect();

    // Pick a register to write `new_val`, never evicting `pinned_a` or `pinned_b`!
    let alloc_reg = |reg_val: &[u64; REGISTERS],
                     cur_step: usize,
                     pinned_a: u8,
                     pinned_b: u8,
                     use_pos: &HashMap<u64, Vec<usize>>|
     -> u8 {
        // 1. Prefer completely empty register
        for r in 0..REGISTERS {
            if reg_val[r] == 0 {
                return r as u8;
            }
        }
        // 2. Belady optimal: evict register with FURTHEST next use (usize::MAX = dead!)
        let mut best_r = 0u8;
        let mut best_dist = 0usize;
        for r in 0..REGISTERS {
            let ru = r as u8;
            if ru == pinned_a || ru == pinned_b {
                continue;
            }
            let d = next_use_after(reg_val[r], cur_step, use_pos);
            if d == usize::MAX {
                return ru;
            }
            if d > best_dist {
                best_dist = d;
                best_r = ru;
            }
        }
        best_r
    };

    // Helper to ensure `val` is resident in a register (rematerializing from def_map if evicted!)
    fn ensure_resident(
        val: u64,
        cur_step: usize,
        avoid_reg: u8,
        reg_val: &mut [u64; REGISTERS],
        val_reg: &mut HashMap<u64, u8>,
        def_map: &HashMap<u64, Expr>,
        use_pos: &HashMap<u64, Vec<usize>>,
        prog: &mut Vec<Inst>,
        covered: &mut HashSet<u64>,
        limit: u64,
        depth: usize,
    ) -> Option<u8> {
        if let Some(&r) = val_reg.get(&val) {
            if reg_val[r as usize] == val {
                return Some(r);
            }
        }
        if depth > 12 || prog.len() >= MAX_OPS {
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
            use_pos,
            prog,
            covered,
            limit,
            depth + 1,
        )?;
        let rb = ensure_resident(
            b,
            cur_step,
            ra,
            reg_val,
            val_reg,
            def_map,
            use_pos,
            prog,
            covered,
            limit,
            depth + 1,
        )?;
        if evaluate(op, reg_val[ra as usize], reg_val[rb as usize], limit)? != val {
            return None;
        }
        // Pick Belady destination avoiding ra, rb, avoid_reg
        let mut dst = None;
        let mut best_dist = 0usize;
        for r in 0..REGISTERS {
            let ru = r as u8;
            if reg_val[r] == 0 && ru != avoid_reg {
                dst = Some(ru);
                break;
            }
        }
        let dst = dst.unwrap_or_else(|| {
            let mut br = 0u8;
            for r in 0..REGISTERS {
                let ru = r as u8;
                if ru == ra || ru == rb || ru == avoid_reg {
                    continue;
                }
                let d = match use_pos.get(&reg_val[r]) {
                    None => usize::MAX,
                    Some(list) => {
                        let idx = list.partition_point(|&pos| pos <= cur_step);
                        if idx < list.len() { list[idx] } else { usize::MAX }
                    }
                };
                if d == usize::MAX {
                    return ru;
                }
                if d > best_dist {
                    best_dist = d;
                    br = ru;
                }
            }
            br
        });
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
        let &Expr(op, a, b) = def_map.get(&v)?;
        let ra = ensure_resident(
            a,
            step,
            u8::MAX,
            &mut reg_val,
            &mut val_reg,
            &def_map,
            &use_positions,
            &mut prog,
            &mut covered,
            p.value_limit,
            0,
        )?;
        let rb = ensure_resident(
            b,
            step,
            ra,
            &mut reg_val,
            &mut val_reg,
            &def_map,
            &use_positions,
            &mut prog,
            &mut covered,
            p.value_limit,
            0,
        )?;
        if evaluate(op, reg_val[ra as usize], reg_val[rb as usize], p.value_limit)? != v {
            return None;
        }
        // Notice: if ra or rb is dead right after THIS instruction, Belady immediately reuses it!
        let dst = alloc_reg(&reg_val, step, ra, rb, &use_positions);
        // Check if ra or rb itself has NO future uses after `step`, we can even overwrite it cleanly
        let dst = if next_use_after(reg_val[ra as usize], step, &use_positions) == usize::MAX {
            ra
        } else if next_use_after(reg_val[rb as usize], step, &use_positions) == usize::MAX {
            rb
        } else {
            dst
        };
        let old = reg_val[dst as usize];
        if old != 0 && val_reg.get(&old) == Some(&dst) {
            val_reg.remove(&old);
        }
        reg_val[dst as usize] = v;
        val_reg.insert(v, dst);
        prog.push(Inst(op, ra, rb, dst));
        covered.insert(v);
        if prog.len() > MAX_OPS {
            return None;
        }
    }

    if verify(p, &prog, Coverage::InitialAndWrites).is_ok() {
        Some(prog)
    } else {
        None
    }
}

// ============================================================================
// PLANTED-DAG + HIDDEN-TRUNK + RATIONAL CLUSTERING + SMOOTH + TWO-PHASE HYBRID
// ============================================================================

/// Recover the EXACT hidden bilinear basis `{B_0, B_1, B_2, ...}` of `shared` / `PlantedDag` / `Mixed`
/// puzzles using tight modulo alignment + cross-ratio recovery + 2-round quotient closure!
pub fn recover_bilinear_basis(p: &Puzzle) -> Vec<u64> {
    let ts = &p.targets;
    let n = ts.len();
    if n < 3 {
        return Vec::new();
    }

    // Tight modulo alignment score: true B_i divides targets with tiny remainders!
    let score_cand = |c: u64| -> (usize, usize, u64) {
        if c < 150 {
            return (0, 0, 0);
        }
        let tol = (c / 100).clamp(80, 15_000);
        let tight_tol = (c / 500).clamp(60, 2_000);
        let mut hits = 0usize;
        let mut tight_hits = 0usize;
        let mut qual = 0u64;
        for &t in ts {
            if t < c.saturating_mul(50) {
                continue;
            }
            let r = t % c;
            let rem = r.min(c - r);
            if rem <= tol {
                hits += 1;
                qual += 2000 / (1 + rem);
                if rem <= tight_tol {
                    tight_hits += 1;
                }
            }
        }
        (tight_hits, hits, qual)
    };

    let mut seeds: Vec<u64> = Vec::new();

    // 1. Direct near-squares ONLY (tight: |T - c^2| <= max(500, c/50) -> ZERO false positives!)
    for &t in ts {
        if t < 100_000 {
            continue;
        }
        let s = t.isqrt();
        for c in [s, s + 1] {
            if c < 150 {
                continue;
            }
            let diff = t.abs_diff(c.saturating_mul(c));
            if diff <= (c / 50).max(500) {
                let (th, h, _) = score_cand(c);
                if h >= 2 && (th >= 2 || diff <= 5_000) {
                    seeds.push(c);
                }
            }
        }
    }

    // 2. Cross-ratio bilinear recovery: if T[a]=B0*B1, T[b]=B0*B2, T[c]=B1*B2 -> B0 = isqrt(T[a]*T[b]/T[c])!
    if seeds.is_empty() {
        let m = n.min(16);
        for a in 0..m {
            if ts[a] < 100_000 {
                continue;
            }
            for b in (a + 1)..m {
                let ab = (ts[a] as u128) * (ts[b] as u128);
                for c in 0..m {
                    if c == a || c == b {
                        continue;
                    }
                    let q128 = ab / (ts[c] as u128);
                    if q128 < 100_000 || q128 > (u64::MAX as u128) {
                        continue;
                    }
                    let q = q128 as u64;
                    let s = q.isqrt();
                    for cand in [s, s + 1] {
                        if cand >= 150 && q.abs_diff(cand.saturating_mul(cand)) <= (cand / 100).max(500) {
                            let (th, h, _) = score_cand(cand);
                            if th >= 2 || h >= 3 {
                                seeds.push(cand);
                            }
                        }
                    }
                }
            }
        }
    }

    if seeds.is_empty() {
        return Vec::new();
    }

    seeds.sort_unstable();
    seeds.dedup();
    let mut ranked_s: Vec<((usize, usize, u64), u64)> = seeds
        .into_iter()
        .map(|s| {
            // Local exact +/-2 refinement
            let mut best_s = s;
            let mut best_sc = score_cand(s);
            for d in -2i64..=2i64 {
                if d == 0 {
                    continue;
                }
                let cand = (s as i64 + d) as u64;
                let sc = score_cand(cand);
                if sc > best_sc {
                    best_sc = sc;
                    best_s = cand;
                }
            }
            (best_sc, best_s)
        })
        .collect();
    ranked_s.sort_unstable_by(|a, b| b.0.cmp(&a.0));

    let is_dup_or_mult = |x: u64, basis: &[u64]| -> bool {
        basis.iter().any(|&b| {
            b.abs_diff(x) <= 5
                || (x > b && x.is_multiple_of(b) && x / b <= 16)
                || (b > x && b.is_multiple_of(x) && b / x <= 16)
        })
    };

    let mut basis: Vec<u64> = Vec::new();
    for (_, s) in ranked_s {
        if s > p.value_limit || is_dup_or_mult(s, &basis) {
            continue;
        }
        if let Some(&first) = basis.first() {
            if s > first.saturating_mul(25) || first > s.saturating_mul(25) {
                continue;
            }
        }
        basis.push(s);
        if basis.len() >= 4 {
            break;
        }
    }

    // 3. 2-round Bilinear Quotient Closure: recovers ALL sibling basis elements B_j = round(T / B_i)!
    for _ in 0..2 {
        let cur = basis.clone();
        for b in cur {
            let tol = (b / 100).clamp(100, 15_000);
            for &t in ts {
                if t < b.saturating_mul(50) {
                    continue;
                }
                let q = (t + b / 2) / b;
                if q < 150 || q > p.value_limit || q > b.saturating_mul(25) || b > q.saturating_mul(25) {
                    continue;
                }
                let rem = ((q as u128) * (b as u128)).abs_diff(t as u128);
                if rem <= tol as u128 {
                    let (th, h, _) = score_cand(q);
                    if h >= 2 && (th >= 1 || rem <= 500) && !is_dup_or_mult(q, &basis) {
                        basis.push(q);
                    }
                }
            }
        }
    }

    basis.sort_unstable_by(|&a, &b| score_cand(b).cmp(&score_cand(a)));
    basis.truncate(6);
    basis
}

/// Mine hidden shared trunk anchors & smooth multiplicative GCD hubs.
fn mine_hidden_trunks(p: &Puzzle) -> Vec<u64> {
    let ts = &p.targets;
    let n = ts.len();
    let limit = p.value_limit;
    let mut votes: HashMap<u64, u64> = HashMap::new();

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
            let q = (b + a / 2) / a;
            if q >= 2 && q <= 512 {
                let prod = (q as u128) * (a as u128);
                let diff = prod.abs_diff(b as u128);
                let tol = ((q as u128) * 1500).max((a as u128) / 2000);
                if diff <= tol {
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
            for (pr, qr) in cf_convergents(b, a, 200, 48) {
                if qr < 2 || pr <= qr {
                    continue;
                }
                let lhs = (qr as u128) * (b as u128);
                let rhs = (pr as u128) * (a as u128);
                let err = lhs.abs_diff(rhs);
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
    for i in 0..smooth_neighbors.len() {
        for j in (i + 1)..smooth_neighbors.len() {
            let g = gcd(smooth_neighbors[i], smooth_neighbors[j]);
            if g >= 64 {
                *votes.entry(g).or_default() += 2;
            }
        }
    }

    let existing: HashSet<u64> = ts.iter().chain(p.starting_values.iter()).copied().collect();
    let mut ranked: Vec<(u64, u64)> = votes
        .into_iter()
        .filter(|&(v, w)| w >= 6 && !existing.contains(&v) && v >= 64 && v <= limit)
        .collect();
    ranked.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| b.0.cmp(&a.0)));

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

const PSC0: u8 = 44;
const PSC1: u8 = 45;
const PSC2: u8 = 46;

#[derive(Clone, Copy)]
struct PF1 {
    val: u64,
    op: Op,
    ra: u8,
    rb: u8,
}

struct PinnedEngine {
    vals: Vec<u64>,
    val_to_reg: FastU64Map<u8>,
    prog: Vec<Inst>,
    covered: HashSet<u64>,
    limit: u64,
    max_regs: usize,
}

impl PinnedEngine {
    fn new(p: &Puzzle, max_regs: usize) -> Self {
        let vals = p.starting_values.clone();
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

    fn rebuild_map(&mut self) {
        self.val_to_reg = FastU64Map::with_capacity(self.vals.len() * 2 + 16);
        for (i, &v) in self.vals.iter().enumerate() {
            self.val_to_reg.insert_if_absent(v, i as u8);
        }
    }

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
            if v <= 35 {
                score += 60;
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

    fn pin_compute(
        &mut self,
        op: Op,
        ra: u8,
        rb: u8,
        remaining: &[u64],
        protected: usize,
    ) -> Option<u8> {
        let v = evaluate(op, self.vals[ra as usize], self.vals[rb as usize], self.limit)?;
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

    fn emit_small_into(
        &mut self,
        k: u64,
        dst: u8,
        f1: &[PF1],
        f1_map: &FastU64Map<u32>,
    ) -> Option<u8> {
        let tmp = if dst == PSC1 { PSC2 } else { PSC1 };
        self.emit_small_rec(k, dst, tmp, f1, f1_map, 0)
    }

    fn emit_small_rec(
        &mut self,
        k: u64,
        dst: u8,
        tmp: u8,
        f1: &[PF1],
        f1_map: &FastU64Map<u32>,
        depth: usize,
    ) -> Option<u8> {
        if let Some(r) = self.val_to_reg.get(k) {
            return Some(r);
        }
        if let Some(idx) = f1_map.get(k) {
            let e = f1[idx as usize];
            self.emit_inst(e.op, e.ra, e.rb, dst, k);
            return Some(dst);
        }
        // 2-op from bank + F1
        if k % 2 == 0 {
            if let Some(idx) = f1_map.get(k / 2) {
                let e = f1[idx as usize];
                self.emit_inst(e.op, e.ra, e.rb, dst, e.val);
                self.emit_inst(Op::Add, dst, dst, dst, k);
                return Some(dst);
            }
        }
        let sq = k.isqrt();
        if sq * sq == k {
            if let Some(idx) = f1_map.get(sq) {
                let e = f1[idx as usize];
                self.emit_inst(e.op, e.ra, e.rb, dst, e.val);
                self.emit_inst(Op::Mul, dst, dst, dst, k);
                return Some(dst);
            }
        }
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
        // 3-op: F1 op F1 (uses dst + tmp, ONLY at depth 0 so tmp is free!)
        if depth == 0 && k <= 2_000_000 {
            for e in f1 {
                let a = e.val;
                if a > 1 && a < k && k.is_multiple_of(a) {
                    if let Some(j) = f1_map.get(k / a) {
                        let ej = f1[j as usize];
                        self.emit_inst(e.op, e.ra, e.rb, dst, a);
                        self.emit_inst(ej.op, ej.ra, ej.rb, tmp, ej.val);
                        self.emit_inst(Op::Mul, dst, tmp, dst, k);
                        return Some(dst);
                    }
                }
                if k > a {
                    if let Some(j) = f1_map.get(k - a) {
                        let ej = f1[j as usize];
                        self.emit_inst(e.op, e.ra, e.rb, dst, a);
                        self.emit_inst(ej.op, ej.ra, ej.rb, tmp, ej.val);
                        self.emit_inst(Op::Add, dst, tmp, dst, k);
                        return Some(dst);
                    }
                }
                if k <= self.limit - a {
                    if let Some(j) = f1_map.get(k + a) {
                        let ej = f1[j as usize];
                        self.emit_inst(ej.op, ej.ra, ej.rb, dst, ej.val);
                        self.emit_inst(e.op, e.ra, e.rb, tmp, a);
                        self.emit_inst(Op::Sub, dst, tmp, dst, k);
                        return Some(dst);
                    }
                }
            }
        }
        // Recursive bank-radix decomposition: k = q * b +/- r (huge win over binary chain for k in 100..100_000!)
        if depth < 5 && k > 16 {
            // Check perfect square first
            if sq * sq == k && sq > 1 {
                let rs = self.emit_small_rec(sq, dst, tmp, f1, f1_map, depth + 1)?;
                self.emit_inst(Op::Mul, rs, rs, dst, k);
                return Some(dst);
            }
            // Pick best bank divisor b in self.vals (2 <= b < k) minimizing rem cost + log(q)
            let mut best_split: Option<(usize, u64, u8, u64, bool)> = None;
            for (bi, &bv) in self.vals.iter().enumerate() {
                if bv < 2 || bv >= k {
                    continue;
                }
                let q0 = k / bv;
                let r0 = k % bv;
                let c0 = (q0.ilog2() as usize) * 3
                    + if r0 == 0 {
                        0
                    } else if self.val_to_reg.contains(r0) {
                        2
                    } else if f1_map.contains(r0) {
                        4
                    } else {
                        100
                    };
                if c0 < 90 && best_split.is_none_or(|x| c0 < x.0) {
                    best_split = Some((c0, q0, bi as u8, r0, false));
                }
                if r0 > 0 && k <= self.limit - (bv - r0) {
                    let q1 = q0 + 1;
                    let r1 = bv - r0;
                    let c1 = (q1.ilog2() as usize) * 3
                        + if self.val_to_reg.contains(r1) {
                            2
                        } else if f1_map.contains(r1) {
                            4
                        } else {
                            100
                        };
                    if c1 < 90 && best_split.is_none_or(|x| c1 < x.0) {
                        best_split = Some((c1, q1, bi as u8, r1, true));
                    }
                }
            }
            if let Some((_, q, rb, r, is_sub)) = best_split {
                let rq = self.emit_small_rec(q, dst, tmp, f1, f1_map, depth + 1)?;
                let prod_v = q * self.vals[rb as usize];
                self.emit_inst(Op::Mul, rq, rb, dst, prod_v);
                if r != 0 {
                    let rr = if let Some(reg_r) = self.val_to_reg.get(r) {
                        reg_r
                    } else {
                        let idx = f1_map.get(r)?;
                        let e = f1[idx as usize];
                        self.emit_inst(e.op, e.ra, e.rb, tmp, r);
                        tmp
                    };
                    self.emit_inst(if is_sub { Op::Sub } else { Op::Add }, dst, rr, dst, k);
                }
                return Some(dst);
            }
        }
        // Fallback: binary addition chain from `1`
        let one_r = self.val_to_reg.get(1)?;
        let bits = k.ilog2();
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
        Some(dst)
    }

    fn est_small_cost(&self, k: u64, f1_map: &FastU64Map<u32>, f1_bloom: &FastBloom) -> usize {
        if self.val_to_reg.contains(k) {
            return 0;
        }
        if f1_bloom.might_contain(k) && f1_map.contains(k) {
            return 1;
        }
        if k % 2 == 0 && f1_bloom.might_contain(k / 2) && f1_map.contains(k / 2) {
            return 2;
        }
        let sq = k.isqrt();
        if sq * sq == k && f1_bloom.might_contain(sq) && f1_map.contains(sq) {
            return 2;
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
            if cv > 1
                && k.is_multiple_of(cv)
                && f1_bloom.might_contain(k / cv)
                && f1_map.contains(k / cv)
            {
                return 2;
            }
        }
        // Better estimate reflecting recursive bank-radix cost (~bits/3.5 instead of binary 1.3*bits)
        ((k.ilog2() as usize + 3) / 3).max(3)
    }

    fn find_2op(
        &self,
        t: u64,
        f1_map: &FastU64Map<u32>,
        f1_bloom: &FastBloom,
    ) -> Option<(u32, Op, u8, bool)> {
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
        None
    }

    fn find_3op(
        &self,
        t: u64,
        f1: &[PF1],
        f1_map: &FastU64Map<u32>,
        f1_bloom: &FastBloom,
    ) -> Option<Vec<(Op, u8, u8, u8, u64)>> {
        let limit = self.limit;
        for e in f1 {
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
        }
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
            if let Some((f1_idx, op2, r2, r2_first)) = self.find_2op(u, f1_map, f1_bloom) {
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

    /// Find best rational/affine/factored link from any live register!
    /// Supports BOTH `m * t = n * lv +/- d` AND factored form `t = n * (lv +/- q_d) +/- r_d`
    /// (massive win when `d` is divisible by or close to a multiple of `n`, e.g. `T[26] = 1386*(T[13]-43)`!)
    fn find_best_affine_link(
        &self,
        t: u64,
        f1_map: &FastU64Map<u32>,
        f1_bloom: &FastBloom,
    ) -> Option<(usize, u8, u64, u64, i64, i64)> {
        // Returns (est_cost, reg_idx, m_div, n_mul, pre_shift_signed, post_shift_signed)
        // Semantics: m_div * t = n_mul * (lv + pre_shift) + post_shift
        let limit = self.limit;
        let mut best: Option<(usize, u8, u64, u64, i64, i64)> = None;
        for (ri, &lv) in self.vals.iter().enumerate() {
            if lv < 100 {
                continue;
            }
            let direct_d = t.abs_diff(lv);
            if direct_d > 0 && direct_d < t / 4 {
                let c = self.est_small_cost(direct_d, f1_map, f1_bloom) + 1;
                let post = if t > lv { direct_d as i64 } else { -(direct_d as i64) };
                if best.is_none_or(|b| c < b.0) {
                    best = Some((c, ri as u8, 1, 1, 0, post));
                }
            }
            // Integer multiple: allow n up to 50_000 (catches 1386*T[13], 15876*P_12, 47244*B_0^2!)
            if t > lv {
                let n = (t + lv / 2) / lv;
                if n >= 2 && n <= 50_000 {
                    let cn = self.est_small_cost(n, f1_map, f1_bloom);
                    // Option A: direct n * lv + post
                    if let Some(prod) = lv.checked_mul(n).filter(|&v| v <= limit) {
                        let d = prod.abs_diff(t);
                        if d < lv / 4 || d < 100_000 {
                            let c = cn
                                + 1
                                + if d == 0 {
                                    0
                                } else {
                                    self.est_small_cost(d, f1_map, f1_bloom) + 1
                                };
                            let post = if t >= prod { d as i64 } else { -(d as i64) };
                            if best.is_none_or(|b| c < b.0) {
                                best = Some((c, ri as u8, 1, n, 0, post));
                            }
                        }
                    }
                    // Option B: FACTORED `t = n * (lv + pre) + post`!
                    // Here `lv + pre = round(t / n)`!
                    let target_base = (t + n / 2) / n;
                    let pre_abs = target_base.abs_diff(lv);
                    if pre_abs > 0 && pre_abs <= 50_000 && target_base > 0 && target_base <= limit {
                        if let Some(fprod) = target_base.checked_mul(n).filter(|&v| v <= limit) {
                            let r_abs = fprod.abs_diff(t);
                            if r_abs <= 50_000 {
                                let c = self.est_small_cost(pre_abs, f1_map, f1_bloom)
                                    + 1
                                    + cn
                                    + 1
                                    + if r_abs == 0 {
                                        0
                                    } else {
                                        self.est_small_cost(r_abs, f1_map, f1_bloom) + 1
                                    };
                                let pre = if target_base > lv {
                                    pre_abs as i64
                                } else {
                                    -(pre_abs as i64)
                                };
                                let post = if t >= fprod {
                                    r_abs as i64
                                } else {
                                    -(r_abs as i64)
                                };
                                if best.is_none_or(|b| c < b.0) {
                                    best = Some((c, ri as u8, 1, n, pre, post));
                                }
                            }
                        }
                    }
                }
            }
            // Rational ratio m * t ~= n * lv via continued fractions!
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
                let post = if scaled_t >= prod {
                    d as i64
                } else {
                    -(d as i64)
                };
                if best.is_none_or(|b| c < b.0) {
                    best = Some((c, ri as u8, m, n, 0, post));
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
        pre_shift: i64,
        post_shift: i64,
        remaining: &[u64],
        protected: usize,
        f1: &[PF1],
        f1_map: &FastU64Map<u32>,
    ) -> Option<()> {
        let lv = self.vals[reg as usize];
        // Step 1: base_v = lv + pre_shift
        let (base_r, base_v) = if pre_shift == 0 {
            (reg, lv)
        } else {
            let pa = pre_shift.unsigned_abs();
            let rp = self.emit_small_into(pa, PSC1, f1, f1_map)?;
            let bv = if pre_shift > 0 {
                lv.checked_add(pa)?
            } else {
                lv.checked_sub(pa)?
            };
            if bv == 0 || bv > self.limit {
                return None;
            }
            self.emit_inst(
                if pre_shift > 0 { Op::Add } else { Op::Sub },
                reg,
                rp,
                PSC0,
                bv,
            );
            (PSC0, bv)
        };
        // Step 2: prod_v = base_v * n_mul
        let prod_v = base_v.checked_mul(n_mul)?;
        if prod_v > self.limit {
            return None;
        }
        let mut cur_r = if n_mul == 1 {
            base_r
        } else {
            let rn = self.emit_small_into(n_mul, PSC1, f1, f1_map)?;
            self.emit_inst(Op::Mul, base_r, rn, PSC0, prod_v);
            PSC0
        };
        // Step 3: scaled_v = prod_v + post_shift
        let scaled_v = if post_shift == 0 {
            prod_v
        } else {
            let da = post_shift.unsigned_abs();
            let rd = self.emit_small_into(da, PSC1, f1, f1_map)?;
            let sv = if post_shift > 0 {
                prod_v.checked_add(da)?
            } else {
                prod_v.checked_sub(da)?
            };
            if sv == 0 || sv > self.limit {
                return None;
            }
            let op = if post_shift > 0 { Op::Add } else { Op::Sub };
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
        let rm = self.emit_small_into(m_div, PSC1, f1, f1_map)?;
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

    fn find_best_smooth_plan(
        &self,
        t: u64,
        f1_map: &FastU64Map<u32>,
        f1_bloom: &FastBloom,
    ) -> Option<(usize, i64, Vec<u64>)> {
        let mut best: Option<(usize, i64, Vec<u64>)> = None;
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
            let mut rem = sv;
            let mut mults = Vec::new();
            let mut cost = if d == 0 {
                0
            } else {
                self.est_small_cost(d.unsigned_abs(), f1_map, f1_bloom) + 1
            };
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
                let mut chunks: Vec<u64> = Vec::new();
                if cof > 1 {
                    chunks.push(cof);
                }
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
            if !mults.is_empty() {
                cost = cost.saturating_sub(1);
            }
            if best.as_ref().is_none_or(|b| cost < b.0) {
                best = Some((cost, d, mults));
            }
        }
        best
    }

    fn emit_smooth_plan(
        &mut self,
        t: u64,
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
        let mut acc_r = self.emit_small_into(acc_v, PSC0, f1, f1_map)?;
        for &m in &mults[1..] {
            let rm = self.emit_small_into(m, PSC1, f1, f1_map)?;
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
        let rd = self.emit_small_into(ad, PSC1, f1, f1_map)?;
        let op = if d > 0 { Op::Add } else { Op::Sub };
        let slot = self.pick_pin_slot(remaining, protected);
        self.emit_inst(op, acc_r, rd, slot, t);
        if (slot as usize) == self.vals.len() {
            self.vals.push(t);
        } else {
            self.vals[slot as usize] = t;
        }
        self.rebuild_map();
        Some(())
    }
        // Synthesize a single intermediate value `val` (e.g., hidden basis element B_i)
        // cleanly using smooth-offset decomposition or quick BankIndex MITM, then pin it!
        fn synthesize_and_pin_value(
            &mut self,
            val: u64,
            remaining: &[u64],
            protected: usize,
        ) -> bool {
            if self.val_to_reg.contains(val) {
                return true;
            }
            let (f1, f1_map, f1_bloom) = self.build_f1();
            if let Some(idx) = f1_map.get(val) {
                let e = f1[idx as usize];
                return self
                    .pin_compute(e.op, e.ra, e.rb, remaining, protected)
                    .is_some();
            }
            if let Some((f1_idx, op2, r2, r2_first)) = self.find_2op(val, &f1_map, &f1_bloom) {
                let e1 = f1[f1_idx as usize];
                self.emit_inst(e1.op, e1.ra, e1.rb, PSC0, e1.val);
                let (a2, b2) = if r2 == 255 {
                    (PSC0, PSC0)
                } else if r2_first {
                    (r2, PSC0)
                } else {
                    (PSC0, r2)
                };
                let slot = self.pick_pin_slot(remaining, protected);
                self.emit_inst(op2, a2, b2, slot, val);
                if (slot as usize) == self.vals.len() {
                    self.vals.push(val);
                } else {
                    self.vals[slot as usize] = val;
                }
                self.rebuild_map();
                return true;
            }
            if let Some(steps) = self.find_3op(val, &f1, &f1_map, &f1_bloom) {
                let slot = self.pick_pin_slot(remaining, protected);
                for (si, &(op, ra, rb, dst, sv)) in steps.iter().enumerate() {
                    let real_dst = if si + 1 == steps.len() { slot } else { dst };
                    self.emit_inst(op, ra, rb, real_dst, sv);
                }
                if (slot as usize) == self.vals.len() {
                    self.vals.push(val);
                } else {
                    self.vals[slot as usize] = val;
                }
                self.rebuild_map();
                return true;
            }
            // Check smooth-offset plan (super common for hidden basis B_i like 261389 = 261360 + 29!)
            let sm_plan = self.find_best_smooth_plan(val, &f1_map, &f1_bloom);
            let aff_plan = self.find_best_affine_link(val, &f1_map, &f1_bloom);
            let sm_c = sm_plan.as_ref().map_or(usize::MAX, |x| x.0);
            let aff_c = aff_plan.as_ref().map_or(usize::MAX, |x| x.0);
            if aff_c <= sm_c && aff_c <= 8 {
                let (_, reg, m, n, pre, post) = aff_plan.unwrap();
                return self
                    .emit_affine_link(val, reg, m, n, pre, post, remaining, protected, &f1, &f1_map)
                    .is_some();
            }
            if sm_c <= 8 {
                let (_, d, mults) = sm_plan.unwrap();
                return self
                    .emit_smooth_plan(val, d, &mults, remaining, protected, &f1, &f1_map)
                    .is_some();
            }
            // Quick BankIndex MITM for medium 16-24 bit basis value!
            let cur_bank = Bank {
                vals: self.vals.clone(),
                setup: Vec::new(),
                limit: self.limit,
            };
            let bidx = BankIndex::build(cur_bank, false);
            if let Some(pl) = bidx.solve_target(val, 10, &[], 50, true) {
                let mut tmp_insts = Vec::new();
                bidx.emit_plan(&pl, &mut tmp_insts);
                if !tmp_insts.is_empty() {
                    let slot = self.pick_pin_slot(remaining, protected);
                    if let Some(last) = tmp_insts.last_mut() {
                        last.3 = slot;
                    }
                    for inst in tmp_insts {
                        self.prog.push(inst);
                    }
                    self.covered.insert(val);
                    if (slot as usize) == self.vals.len() {
                        self.vals.push(val);
                    } else {
                        self.vals[slot as usize] = val;
                    }
                    self.rebuild_map();
                    return true;
                }
            }
            false
        }
    }

    fn finish_with_phase2_bank(
    p: &Puzzle,
    prefix_prog: &[Inst],
    cur_vals: &[u64],
    remaining: &[u64],
    intensity: usize,
    seed: u64,
) -> Option<Program> {
    let max_b = if remaining.len() >= 14 { 44 } else { 36 };
    let keep_n = cur_vals.len().min(10);
    let mini_p = Puzzle {
        id: p.id.clone(),
        starting_values: cur_vals[..keep_n].to_vec(),
        targets: remaining.to_vec(),
        value_limit: p.value_limit,
        family: p.family.clone(),
    };

    let archs = if intensity >= 2 {
        vec![
            BankArchetype::LogSpanFull,
            BankArchetype::SqrtFactor,
            BankArchetype::HybridMulti,
        ]
    } else {
        vec![BankArchetype::LogSpanFull, BankArchetype::SqrtFactor]
    };

    let mut best_full: Option<Program> = None;
    for (ai, arch) in archs.into_iter().enumerate() {
        let core_b = if max_b >= 36 { max_b - 4 } else { max_b };
        let b = construct_bank(&mini_p, arch, core_b.min(MAX_BANK), seed ^ (ai as u64 + 77));
        if let Some(sub_prog) = solve_with_bank(
            &mini_p,
            b,
            if intensity >= 2 { 120_000 } else { 70_000 },
            if intensity >= 2 { 160 } else { 100 },
            max_b >= 36,
            true,
            seed ^ (ai as u64 + 99),
        ) {
            let mut full = prefix_prog.to_vec();
            full.extend(sub_prog);
            if full.len() <= MAX_OPS && verify(p, &full, Coverage::InitialAndWrites).is_ok() {
                let comp = compact_program(p, &full);
                if best_full.as_ref().is_none_or(|bf| comp.len() < bf.len()) {
                    best_full = Some(comp);
                }
            }
        }
    }
    best_full
}

pub fn solve_pinned_dag_hybrid(
    p: &Puzzle,
    helper_budget: usize,
    use_trunks: bool,
    use_bilinear_basis: bool,
    two_phase_threshold: usize,
    intensity: usize,
    seed: u64,
) -> Option<Program> {
    let mut eng = PinnedEngine::new(p, 44);

    if !eng.val_to_reg.contains(1) && eng.vals.len() < 44 {
        let dst = eng.vals.len() as u8;
        eng.emit_inst(Op::Div, 0, 0, dst, 1);
        eng.vals.push(1);
        eng.rebuild_map();
    }

    let desired_helpers: [u64; 12] = [2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 25];
    let mut built_helpers = 0usize;
    for &h in &desired_helpers {
        if built_helpers >= helper_budget || eng.vals.len() >= 18 || h > eng.limit {
            break;
        }
        if eng.val_to_reg.contains(h) {
            continue;
        }
        let mut found = None;
        let n = eng.vals.len();
        'outer: for i in 0..n {
            for j in i..n {
                for (op, ra, rb) in [
                    (Op::Add, i as u8, j as u8),
                    (Op::Mul, i as u8, j as u8),
                    (Op::Sub, j as u8, i as u8),
                    (Op::Sub, i as u8, j as u8),
                    (Op::Div, j as u8, i as u8),
                    (Op::Div, i as u8, j as u8),
                ] {
                    if evaluate(op, eng.vals[ra as usize], eng.vals[rb as usize], eng.limit)
                        == Some(h)
                    {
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

    let mut remaining: Vec<u64> = p
        .targets
        .iter()
        .copied()
        .filter(|t| !eng.covered.contains(t))
        .collect();

    // NUCLEAR BREAKTHROUGH: Recover & pin the hidden bilinear basis {B_0, B_1, ...} FIRST!
    if use_bilinear_basis && remaining.len() >= 5 {
        let basis = recover_bilinear_basis(p);
        if !basis.is_empty() {
            // Synthesize basis elements smallest-first so later basis elements can reuse earlier ones!
            let mut b_sorted = basis.clone();
            b_sorted.sort_unstable();
            let prot_now = eng.vals.len().min(10);
            let mut built_basis_regs: Vec<u8> = Vec::new();
            for &bval in &b_sorted {
                if eng.synthesize_and_pin_value(bval, &remaining, prot_now) {
                    if let Some(r) = eng.val_to_reg.get(bval) {
                        built_basis_regs.push(r);
                    }
                }
            }
            // Pin any high-leverage bilinear products P_ij = B_i * B_j that explain >= 2 targets!
            let mut prod_cands: Vec<(usize, u8, u8, u64)> = Vec::new();
            for i in 0..built_basis_regs.len() {
                let ra = built_basis_regs[i];
                let va = eng.vals[ra as usize];
                for j in i..built_basis_regs.len() {
                    let rb = built_basis_regs[j];
                    let vb = eng.vals[rb as usize];
                    if let Some(pv) = evaluate(Op::Mul, va, vb, eng.limit) {
                        if eng.val_to_reg.contains(pv) {
                            continue;
                        }
                        let mut cover_cnt = 0usize;
                        for &t in &remaining {
                            if t.abs_diff(pv) <= 5000 {
                                cover_cnt += 2;
                            } else if t > pv {
                                let q = (t + pv / 2) / pv;
                                if q >= 2 && q <= 2000 {
                                    let err = ((q as u128) * (pv as u128)).abs_diff(t as u128);
                                    if err <= ((q as u128) * 2000).max((pv as u128) / 2000) {
                                        cover_cnt += 1;
                                    }
                                }
                            }
                        }
                        if cover_cnt >= 3 {
                            prod_cands.push((cover_cnt, ra, rb, pv));
                        }
                    }
                }
            }
            prod_cands.sort_unstable_by(|a, b| b.0.cmp(&a.0));
            let prot_b = eng.vals.len().min(18);
            for (_, ra, rb, _) in prod_cands.into_iter().take(10) {
                if eng.vals.len() >= 38 {
                    break;
                }
                eng.pin_compute(Op::Mul, ra, rb, &remaining, prot_b);
            }
        }
    }

    let protected_prefix = eng.vals.len().min(16);

    let mut trunks = if use_trunks && remaining.len() >= 4 {
        mine_hidden_trunks(p)
    } else {
        Vec::new()
    };

    while !remaining.is_empty() {
        remaining.retain(|t| !eng.covered.contains(t));
        if remaining.is_empty() {
            break;
        }
        trunks.retain(|x| !eng.val_to_reg.contains(*x));

        let (f1, f1_map, f1_bloom) = eng.build_f1();

        // 1-op target closure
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

        // 2-op target closure
        let mut hit_2 = None;
        for &t in &remaining {
            if let Some((f1_idx, op2, r2, r2_first)) = eng.find_2op(t, &f1_map, &f1_bloom) {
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

        // 1-op hidden trunk promotion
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

        // 3-op target closure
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

        // Best affine link vs best smooth plan
        let mut best_aff: Option<(usize, u64, u8, u64, u64, i64, i64)> = None;
        let mut best_sm: Option<(usize, u64, i64, Vec<u64>)> = None;

        for &t in &remaining {
            if let Some((c, reg, m, n, pre, post)) =
                eng.find_best_affine_link(t, &f1_map, &f1_bloom)
            {
                if best_aff.is_none_or(|b| c < b.0) {
                    best_aff = Some((c, t, reg, m, n, pre, post));
                }
            }
            if let Some((c, d, mults)) = eng.find_best_smooth_plan(t, &f1_map, &f1_bloom) {
                if best_sm.as_ref().is_none_or(|b| c < b.0) {
                    best_sm = Some((c, t, d, mults));
                }
            }
        }

        let aff_c = best_aff.map_or(usize::MAX, |b| b.0);
        let sm_c = best_sm.as_ref().map_or(usize::MAX, |b| b.0);
        let best_struct_c = aff_c.min(sm_c);

        // Two-Phase Hybrid Switch for mixed puzzles!
        if best_struct_c >= two_phase_threshold
            && remaining.len() >= 5
            && remaining.iter().copied().max().unwrap_or(0) > (1u64 << 28)
        {
            if let Some(phase2) =
                finish_with_phase2_bank(p, &eng.prog, &eng.vals, &remaining, intensity, seed)
            {
                return Some(phase2);
            }
        }

        if aff_c <= sm_c && aff_c < 14 {
            let (_, t, reg, m, n, pre, post) = best_aff.unwrap();
            eng.emit_affine_link(
                t,
                reg,
                m,
                n,
                pre,
                post,
                &remaining,
                protected_prefix,
                &f1,
                &f1_map,
            )?;
            continue;
        }
        if sm_c < 14 {
            let (_, t, d, mults) = best_sm.unwrap();
            eng.emit_smooth_plan(t, d, &mults, &remaining, protected_prefix, &f1, &f1_map)?;
            continue;
        }

        // Fast Single-target BankIndex fallback using current pinned bank!
        let cur_bank = Bank {
            vals: eng.vals.clone(),
            setup: Vec::new(),
            limit: eng.limit,
        };
        let bidx = BankIndex::build(cur_bank, false);
        let f2_divs = bidx.build_f2_scan_divs(&remaining, 8_000);
        let mut best_plan_t = None;
        for &t in remaining.iter().take(3) {
            if let Some(pl) = bidx.solve_target(t, 14, &f2_divs, 45, true) {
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

        if let Some(phase2) =
            finish_with_phase2_bank(p, &eng.prog, &eng.vals, &remaining, intensity, seed)
        {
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

// ============================================================================
// WEAPON 3: ADAPTIVE-MEMORY HILL-OR-JUMP LNS + BANK-MITM SUB-DAG RE-SYNTHESIS
// ============================================================================

/// Replay a verified program into SSA `(val, Expr)` + exact register state before each instruction.
fn lift_with_reg_states(p: &Puzzle, prog: &[Inst]) -> Option<Vec<(u64, Expr)>> {
    let dag = Dag::lift(p, prog)?;
    Some(dag.expressions())
}

/// Adaptive-Memory Hill-or-Jump LNS:
/// Repeatedly destroys SSA windows (or single/multi-node cones around overused nodes),
/// builds a fast `BankIndex` over the prefix values (<= 44 values, prioritizing boundary operands
/// + smallest/most-useful prefix values!), and re-synthesizes all escaping live outputs
/// using exact F0/F1/F2/F3/F4 MITM + Two-Pointer `f2_sorted`!
/// On Jump rounds, penalizes frequently-untouched / stuck intermediate nodes and allows
/// plateau or +1 basin escapes, then Hills down into a deeper basin!
pub fn adaptive_hill_jump_lns(
    p: &Puzzle,
    incumbent: &[Inst],
    rounds: usize,
    seed: u64,
) -> Program {
    let mut best = compact_program(p, incumbent);
    if verify(p, &best, Coverage::InitialAndWrites).is_err() {
        return incumbent.to_vec();
    }
    let floor = p.lower_bound(Coverage::InitialAndWrites);
    if best.len() <= floor || rounds == 0 {
        return best;
    }

    let mut current = best.clone();
    let mut code = match lift_with_reg_states(p, &current) {
        Some(c) => c,
        None => return best,
    };
    let mut rng = mix64(seed ^ 0xA5A5_5A5A_1234_5678);
    let mut penalty: HashMap<u64, u32> = HashMap::new();
    let mut stagnation = 0usize;

    let target_set: HashSet<u64> = p.targets.iter().copied().collect();

    for r in 0..rounds {
        if code.is_empty() || best.len() <= floor {
            break;
        }
        rng = mix64(rng.wrapping_add(r as u64 + 1));
        let is_jump = stagnation >= 18 && (r % 5 == 0);

        // Pick destroy window [start..end)
        let n = code.len();
        let win_size = match (rng >> 8) % 5 {
            0 => 2 + ((rng >> 16) as usize % 4),
            1 => 4 + ((rng >> 16) as usize % 7),
            2 => 8 + ((rng >> 16) as usize % 10),
            3 => 3 + ((rng >> 16) as usize % 5),
            _ => 6 + ((rng >> 16) as usize % 14),
        }
        .min(n);

        // On Jump rounds, bias window center toward highest-penalty non-target intermediate node!
        let end = if is_jump {
            let mut best_pos = 1 + ((rng >> 24) as usize % n);
            let mut best_pen = 0u32;
            for (idx, &(v, _)) in code.iter().enumerate() {
                if !target_set.contains(&v) {
                    let pv = *penalty.get(&v).unwrap_or(&0);
                    if pv > best_pen {
                        best_pen = pv;
                        best_pos = (idx + win_size / 2 + 1).min(n);
                    }
                }
            }
            best_pos.max(1).min(n)
        } else {
            1 + ((rng >> 24) as usize % n)
        };
        let start = end.saturating_sub(win_size);

        // Identify values escaping [start..end) that are needed by suffix or are uncovered targets!
        let mut prefix_set: HashSet<u64> = p.starting_values.iter().copied().collect();
        for &(v, _) in &code[..start] {
            prefix_set.insert(v);
        }
        let mut needed: HashSet<u64> = HashSet::new();
        for &t in &p.targets {
            if !prefix_set.contains(&t) {
                needed.insert(t);
            }
        }
        for &(_, Expr(_, a, b)) in &code[end..] {
            if !prefix_set.contains(&a) {
                needed.insert(a);
            }
            if !prefix_set.contains(&b) {
                needed.insert(b);
            }
        }
        // Escaping outputs produced inside [start..end)
        let escaping: Vec<u64> = code[start..end]
            .iter()
            .filter_map(|&(v, _)| needed.contains(&v).then_some(v))
            .collect();

        if escaping.is_empty() {
            // Pure dead window! Immediately delete!
            let mut new_code = Vec::with_capacity(n - (end - start));
            new_code.extend_from_slice(&code[..start]);
            new_code.extend_from_slice(&code[end..]);
            if let Some(cand) = belady_schedule(p, &new_code) {
                if cand.len() < best.len() {
                    best = cand.clone();
                    stagnation = 0;
                }
                current = cand;
                if let Some(nc) = lift_with_reg_states(p, &current) {
                    code = nc;
                }
            }
            continue;
        }
        // Only repair windows with <= 3 escaping outputs (keeps MITM blazingly fast!)
        if escaping.len() > 3 {
            stagnation += 1;
            continue;
        }

        // Select up to 36 prefix values for fast F0/F1/F2/F3 BankIndex!
        // Always include operands referenced inside [start..end), plus starts, plus diverse prefix vals!
        let mut bank_vals: Vec<u64> = Vec::with_capacity(38);
        let mut in_bank: HashSet<u64> = HashSet::with_capacity(64);
        let mut push_b = |v: u64| {
            if bank_vals.len() < 36 && prefix_set.contains(&v) && in_bank.insert(v) {
                bank_vals.push(v);
            }
        };
        for &(_, Expr(_, a, b)) in &code[start..end] {
            push_b(a);
            push_b(b);
        }
        for &sv in &p.starting_values {
            push_b(sv);
        }
        // Add recent prefix values (highest locality!)
        for &(v, _) in code[..start].iter().rev() {
            push_b(v);
        }
        if bank_vals.is_empty() {
            continue;
        }

        let b_obj = Bank {
            vals: bank_vals.clone(),
            setup: Vec::new(),
            limit: p.value_limit,
        };
        let bidx = BankIndex::build(b_obj, false);
        let orig_cost = end - start;
        let budget = if is_jump { orig_cost + 1 } else { orig_cost };

        // Try synthesizing each escaping value in order (adding each synthesized output into prefix!)
        let mut repair_exprs: Vec<(u64, Expr)> = Vec::new();
        let mut rem_budget = budget;
        let mut ok = true;

        for &out_v in &escaping {
            if rem_budget == 0 {
                ok = false;
                break;
            }
            // Fast solve with cap = rem_budget + 1 (so strictly <= rem_budget!)
            let cap = (rem_budget + 1).min(9);
            if let Some(plan) = bidx.solve_target(out_v, cap, &[], if cap >= 6 { 40 } else { 0 }, cap >= 5) {
                let c = plan.cost();
                if c > rem_budget {
                    ok = false;
                    break;
                }
                // Replay plan on virtual regs to extract exact SSA (val, Expr) steps!
                let mut tmp_insts = Vec::new();
                bidx.emit_plan(&plan, &mut tmp_insts);
                let mut vregs = [0u64; REGISTERS];
                for (i, &bv) in bank_vals.iter().enumerate() {
                    vregs[i] = bv;
                }
                let mut plan_ok = true;
                for Inst(op, ra, rb, rd) in tmp_insts {
                    let av = vregs[ra as usize];
                    let bv = vregs[rb as usize];
                    if let Some(rv) = evaluate(op, av, bv, p.value_limit) {
                        vregs[rd as usize] = rv;
                        repair_exprs.push((rv, Expr(op, av, bv)));
                    } else {
                        plan_ok = false;
                        break;
                    }
                }
                if !plan_ok {
                    ok = false;
                    break;
                }
                rem_budget -= c;
            } else {
                ok = false;
                break;
            }
        }

        if !ok {
            stagnation += 1;
            for &(v, _) in &code[start..end] {
                *penalty.entry(v).or_default() += 1;
            }
            continue;
        }

        // Only accept if repair has fewer ops OR (is_jump and <= budget)
        if repair_exprs.len() > budget || (!is_jump && repair_exprs.len() > orig_cost) {
            stagnation += 1;
            continue;
        }

        let mut new_code = Vec::with_capacity(code.len() - orig_cost + repair_exprs.len());
        new_code.extend_from_slice(&code[..start]);
        new_code.extend(repair_exprs);
        new_code.extend_from_slice(&code[end..]);

        if let Some(cand) = belady_schedule(p, &new_code) {
            let delta = cand.len() as isize - current.len() as isize;
            if cand.len() < best.len() {
                best = cand.clone();
                current = cand;
                stagnation = 0;
                if let Some(nc) = lift_with_reg_states(p, &current) {
                    code = nc;
                }
            } else if delta <= 0 || (is_jump && delta <= 1) {
                current = cand;
                if let Some(nc) = lift_with_reg_states(p, &current) {
                    code = nc;
                }
                if delta < 0 {
                    stagnation = 0;
                } else {
                    stagnation += 1;
                }
            } else {
                stagnation += 1;
            }
        } else {
            stagnation += 1;
        }
    }

    best
}

// ============================================================================
// UNIFIED GRANDMASTER PORTFOLIO DISPATCHER PER PUZZLE
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PuzzleClass {
    Tiny,
    Independent,
    Mixed,
    PlantedDag,
}

pub fn classify_puzzle(p: &Puzzle) -> PuzzleClass {
    let max_t = *p.targets.iter().max().unwrap_or(&0);
    let max_s = *p.starting_values.iter().max().unwrap_or(&0);
    if max_t <= 80 && p.targets.len() <= 6 {
        return PuzzleClass::Tiny;
    }
    if max_s > 35 {
        return PuzzleClass::Independent;
    }
    // Distinguish Mixed vs PlantedDag by decade clustering
    let mut top_dec = 0usize;
    let max_dig = max_t.to_string().len();
    for &t in &p.targets {
        if t.to_string().len() == max_dig {
            top_dec += 1;
        }
    }
    if p.targets.len() >= 15 && top_dec * 100 >= p.targets.len() * 40 {
        PuzzleClass::Mixed
    } else {
        PuzzleClass::PlantedDag
    }
}

/// Run the full Grandmaster portfolio on puzzle `p`, strictly improving over `incumbent`!
/// Returns `(best_program, winning_strategy_name)`.
pub fn solve_puzzle_grandmaster(
    p: &Puzzle,
    incumbent: Option<&Program>,
    intensity: usize,
    lns_rounds: usize,
    seed: u64,
) -> (Option<Program>, &'static str) {
    let cls = classify_puzzle(p);
    let mut best: Option<Program> = incumbent.cloned();
    let mut winner: &'static str = "incumbent";

    // Always try Belady/DAG compaction on incumbent first!
    if let Some(inc) = incumbent {
        let comp = compact_program(p, inc);
        if comp.len() < inc.len() && verify(p, &comp, Coverage::InitialAndWrites).is_ok() {
            best = Some(comp);
            winner = "dag_compact";
        }
    }

    let mut consider = |cand_opt: Option<Program>, tag: &'static str| {
        if let Some(c) = cand_opt {
            let c = compact_program(p, &c);
            if verify(p, &c, Coverage::InitialAndWrites).is_ok() {
                if best.as_ref().is_none_or(|b| c.len() < b.len()) {
                    best = Some(c);
                    winner = tag;
                }
            }
        }
    };

    match cls {
        PuzzleClass::Tiny => {
            consider(solve_tiny_exact(p), "tiny_exact");
            consider(solve_puzzle_bank_mitm(p, 0, seed), "bank_mitm");
        }
        PuzzleClass::Independent => {
            // Primary weapon: 44-reg Shared-Bank + Two-Pointer f2_sorted + Backward Beam + Phased Refresh!
            consider(solve_puzzle_bank_mitm(p, intensity, seed), "bank_mitm");
            // Also try pinned-DAG on smaller independent puzzles (6-9 digits)
            if *p.targets.iter().max().unwrap_or(&0) < 2_000_000_000 {
                consider(
                    solve_pinned_dag_hybrid(p, 8, false, false, 99, intensity, seed ^ 19),
                    "pinned_dag",
                );
            }
        }
        PuzzleClass::Mixed => {
            // Primary weapons: Bilinear-Basis + Two-Phase Pinned-DAG -> 44-reg Bank-MITM Hybrid!
            consider(
                solve_pinned_dag_hybrid(p, 8, true, true, 6, intensity, seed ^ 11),
                "mixed_bilinear_hybrid",
            );
            consider(
                solve_pinned_dag_hybrid(p, 6, true, true, 8, intensity, seed ^ 23),
                "mixed_bilinear_deep",
            );
            consider(
                solve_pinned_dag_hybrid(p, 6, false, false, 7, intensity, seed ^ 37),
                "mixed_direct_hybrid",
            );
            consider(solve_puzzle_bank_mitm(p, intensity.min(1), seed ^ 51), "bank_mitm");
        }
        PuzzleClass::PlantedDag => {
            // Primary weapons: Bilinear Basis Recovery + Pinned-Target DAG + Hidden Trunks!
            consider(
                solve_pinned_dag_hybrid(p, 6, true, true, 12, intensity, seed ^ 13),
                "bilinear_dag_h6",
            );
            consider(
                solve_pinned_dag_hybrid(p, 10, true, true, 12, intensity, seed ^ 29),
                "bilinear_dag_h10",
            );
            consider(
                solve_pinned_dag_hybrid(p, 6, true, false, 12, intensity, seed ^ 43),
                "planted_dag_trunks",
            );
            if intensity >= 1 {
                consider(
                    solve_pinned_dag_hybrid(p, 4, false, false, 12, intensity, seed ^ 59),
                    "planted_dag_direct",
                );
            }
        }
    }

    // Adaptive-Memory Hill-or-Jump LNS + Bank-MITM Sub-DAG Re-Synthesis on the winner!
    if lns_rounds > 0 {
        if let Some(ref cur) = best {
            let lns_res = adaptive_hill_jump_lns(p, cur, lns_rounds, seed ^ 0xBEEF);
            if lns_res.len() < cur.len()
                && verify(p, &lns_res, Coverage::InitialAndWrites).is_ok()
            {
                best = Some(lns_res);
                winner = "lns_hill_jump";
            }
        }
    }

    (best, winner)
}
