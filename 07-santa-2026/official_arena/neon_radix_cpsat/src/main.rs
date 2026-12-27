//! Santa 2026 Official Island B — Multi-Radix Balanced-Digit + Algebraic-DAG Archeology
//! + Smooth-Nearby Factoring + Multi-Scale S1/S2 Bank-MITM + Exact-Liveness Scheduler & Target-Cone LNS.
mod dag;
mod referee;

use anyhow::Result;
use dag::{
    Dag, Expr, FastDiv, FastU64Map, Rng, bits, cf_convergents, complexity_score, factor_full, gcd,
    signed_divrem, trial_factor_small,
};
use rayon::prelude::*;
use referee::{
    Inst, MAX_OPS, Op, Program, Puzzle, REGISTERS, Submission, evaluate, file_sha256, read_puzzles,
    read_submission, verify, write_submission,
};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::Instant;

// ============================================================================
// SHARED SMALL-CONSTANT SYNTHESIS HELPER
// ============================================================================

fn direct_1op(dag: &Dag<'_>, t: u64) -> Option<Expr> {
    if t == 1 && !dag.nodes.is_empty() {
        let x = dag.nodes[0].val;
        return Some(Expr(Op::Div, x, x));
    }
    let lim = dag.p.value_limit;
    for k in dag.values().rev() {
        if t > k && dag.has(t - k) {
            return Some(Expr(Op::Add, t - k, k));
        }
        if t + k <= lim && dag.has(t + k) {
            return Some(Expr(Op::Sub, t + k, k));
        }
        if k > t && dag.has(k - t) {
            return Some(Expr(Op::Sub, k, k - t));
        }
        if k > 1 && t % k == 0 && dag.has(t / k) {
            return Some(Expr(Op::Mul, t / k, k));
        }
        if k > 1 && t <= lim / k && dag.has(t * k) {
            return Some(Expr(Op::Div, t * k, k));
        }
        if k >= t && k % t == 0 && dag.has(k / t) {
            return Some(Expr(Op::Div, k, k / t));
        }
    }
    None
}

fn build_small_in_dag(dag: &mut Dag<'_>, v: u64) -> Option<u64> {
    if v == 0 || v > dag.p.value_limit {
        return None;
    }
    if dag.has(v) {
        return Some(v);
    }
    if v == 1 {
        return dag.one();
    }
    if let Some(e) = direct_1op(dag, v) {
        return dag.push(e);
    }
    let sq = v.isqrt();
    if sq * sq == v && sq > 1 {
        build_small_in_dag(dag, sq)?;
        return dag.push(Expr(Op::Mul, sq, sq));
    }
    // Check 1-op off a square
    if v >= 16 {
        let s1 = sq;
        let d1 = v - s1 * s1;
        if d1 > 0 && dag.has(d1) && dag.has(s1) {
            let p = dag.push(Expr(Op::Mul, s1, s1))?;
            return dag.push(Expr(Op::Add, p, d1));
        }
    }
    // Try small prime/radix factor
    for f in [2u64, 3, 5, 7, 11, 13, 17, 19] {
        if v > f && v % f == 0 {
            build_small_in_dag(dag, f)?;
            build_small_in_dag(dag, v / f)?;
            return dag.push(Expr(Op::Mul, v / f, f));
        }
    }
    // Try existing large value as base when v > 64
    if v > 64 {
        let mut best: Option<(u64, u64, u64, bool)> = None;
        for b in dag.values() {
            if b < 4 || b >= v {
                continue;
            }
            let (q, r) = signed_divrem(v, b);
            let ar = r.unsigned_abs();
            if r < 0 && v + ar > dag.p.value_limit {
                continue;
            }
            if ar == 0 || dag.has(ar) {
                let sc = bits(q) as u64 * 10 + if ar == 0 { 0 } else { 8 };
                if best.is_none_or(|old| sc < old.0) {
                    best = Some((sc, q, b, r < 0));
                }
            }
        }
        if let Some((_, q, b, neg)) = best {
            build_small_in_dag(dag, q)?;
            let prod = dag.push(Expr(Op::Mul, q, b))?;
            if prod == v {
                return Some(prod);
            }
            let diff = prod.abs_diff(v);
            build_small_in_dag(dag, diff)?;
            return dag.push(Expr(if neg { Op::Sub } else { Op::Add }, prod, diff));
        }
    }
    let a = build_small_in_dag(dag, v / 2)?;
    let b = build_small_in_dag(dag, v - a)?;
    dag.push(Expr(Op::Add, a, b))
}

// ============================================================================
// WEAPON 1: MULTI-SCALE ALGEBRAIC BANK + S1/S2/S3 MITM + RECIPROCAL SCALING
// ============================================================================

#[derive(Clone, Copy)]
struct S1Entry {
    val: u64,
    op: Op,
    a: u8,
    b: u8,
}

#[derive(Clone, Copy)]
enum BasePlan {
    InBank(u8),
    InS1(u32),
    InS2(u32),
    SqS1(u32),
    SqS2(u32),
    S2OpV { s2: u32, op: Op, v: u8, rev: bool },
    S1OpS1 { a: u32, op: Op, b: u32 },
}

#[derive(Clone, Copy)]
enum BackStep {
    OpV { op: Op, v: u8, rev: bool },
    Square,
    MulVAddSubV { m: u8, r: u8, sub: bool },
    MulS1 { m: u32 },
    MulS1AddSubV { m: u32, r: u8, sub: bool },
    MulS1AddSubS1 { m: u32, r: u32, sub: bool },
    MulVAddSubS2 { m: u8, r_s2: u32, sub: bool },
    MulS1AddSubS2 { m: u32, r_s2: u32, sub: bool },
    RatMulVDivV { m: u8, d: u8 },
}

#[derive(Clone)]
struct ValuePlan {
    cost: usize,
    base: BasePlan,
    steps: Vec<BackStep>,
}

struct Bank {
    limit: u64,
    vals: Vec<u64>,
    init_prog: Vec<Inst>,
    v_map: FastU64Map<u8>,
    v_divs: Vec<(FastDiv, u8)>,
    s1_list: Vec<S1Entry>,
    s1_map: FastU64Map<u32>,
    s1_divs: Vec<(FastDiv, u32)>,
    s2_map: FastU64Map<u32>,
    s2_list: Vec<(u64, u32)>,
    s2_sorted: Vec<u64>,
    max_s1: u64,
}

#[inline(always)]
fn pack_s2(s1_idx: u32, op: Op, v_idx: u8, rev: bool) -> u32 {
    let op_bits = match op {
        Op::Add => 0u32,
        Op::Sub => 1u32,
        Op::Mul => 2u32,
        Op::Div => 3u32,
    };
    (s1_idx << 9) | (op_bits << 7) | ((v_idx as u32) << 1) | (rev as u32)
}

#[inline(always)]
fn unpack_s2(code: u32) -> (u32, Op, u8, bool) {
    let rev = (code & 1) != 0;
    let v_idx = ((code >> 1) & 0x3F) as u8;
    let op = match (code >> 7) & 3 {
        0 => Op::Add,
        1 => Op::Sub,
        2 => Op::Mul,
        _ => Op::Div,
    };
    let s1_idx = code >> 9;
    (s1_idx, op, v_idx, rev)
}

impl Bank {
    fn from_vals(vals: Vec<u64>, init_prog: Vec<Inst>, limit: u64, build_s2: bool) -> Self {
        let k = vals.len();
        let mut v_map = FastU64Map::with_capacity(k * 2 + 16);
        let mut v_divs = Vec::with_capacity(k);
        for (i, &v) in vals.iter().enumerate() {
            v_map.insert_if_absent(v, i as u8);
            if v >= 2 {
                v_divs.push((FastDiv::new(v), i as u8));
            }
        }

        let mut s1_list = Vec::with_capacity(k * k * 2);
        let mut s1_map = FastU64Map::with_capacity(k * k * 3);
        let mut max_s1 = 0u64;

        let mut push_s1 = |val: u64, op: Op, a: u8, b: u8| {
            if v_map.contains(val) {
                return;
            }
            let idx = s1_list.len() as u32;
            if idx >= (1 << 14) {
                return;
            }
            if s1_map.insert_if_absent(val, idx) {
                s1_list.push(S1Entry { val, op, a, b });
                if val > max_s1 {
                    max_s1 = val;
                }
            }
        };

        for i in 0..k {
            let vi = vals[i];
            for j in i..k {
                let vj = vals[j];
                if let Some(v) = evaluate(Op::Add, vi, vj, limit) {
                    push_s1(v, Op::Add, i as u8, j as u8);
                }
                if let Some(v) = evaluate(Op::Mul, vi, vj, limit) {
                    push_s1(v, Op::Mul, i as u8, j as u8);
                }
                if vi > vj {
                    if let Some(v) = evaluate(Op::Sub, vi, vj, limit) {
                        push_s1(v, Op::Sub, i as u8, j as u8);
                    }
                    if vi % vj == 0 {
                        push_s1(vi / vj, Op::Div, i as u8, j as u8);
                    }
                } else if vj > vi {
                    if let Some(v) = evaluate(Op::Sub, vj, vi, limit) {
                        push_s1(v, Op::Sub, j as u8, i as u8);
                    }
                    if vj % vi == 0 {
                        push_s1(vj / vi, Op::Div, j as u8, i as u8);
                    }
                }
            }
        }

        let mut s1_divs = Vec::with_capacity(s1_list.len());
        for (idx, e) in s1_list.iter().enumerate() {
            if e.val >= 16 {
                s1_divs.push((FastDiv::new(e.val), idx as u32));
            }
        }
        s1_divs.sort_unstable_by(|a, b| b.0.d.cmp(&a.0.d));

        let mut s2_map = if build_s2 {
            FastU64Map::with_capacity((s1_list.len() * k * 2).min(700_000))
        } else {
            FastU64Map::with_capacity(16)
        };
        let mut s2_list: Vec<(u64, u32)> = if build_s2 { Vec::with_capacity(450_000) } else { Vec::new() };
        let mut s2_sorted: Vec<u64> = Vec::new();

        if build_s2 {
            let max_s2 = 650_000usize;
            let mut add_s2 = |res: u64, code: u32, s2_map: &mut FastU64Map<u32>, s2_list: &mut Vec<(u64, u32)>, s2_sorted: &mut Vec<u64>| {
                if !v_map.contains(res) && !s1_map.contains(res) {
                    if s2_map.insert_if_absent(res, code) {
                        s2_list.push((res, code));
                        if s2_sorted.len() < 80_000 {
                            s2_sorted.push(res);
                        }
                    }
                }
            };
            'mul_pass: for (s1_idx, e) in s1_list.iter().enumerate() {
                let x = e.val;
                for (vi_idx, &v) in vals.iter().enumerate() {
                    if let Some(res) = evaluate(Op::Mul, x, v, limit) {
                        add_s2(res, pack_s2(s1_idx as u32, Op::Mul, vi_idx as u8, false), &mut s2_map, &mut s2_list, &mut s2_sorted);
                    }
                    if s2_map.len() >= max_s2 {
                        break 'mul_pass;
                    }
                }
            }
            'add_pass: for (s1_idx, e) in s1_list.iter().enumerate() {
                let x = e.val;
                for (vi_idx, &v) in vals.iter().enumerate() {
                    if let Some(res) = evaluate(Op::Add, x, v, limit) {
                        add_s2(res, pack_s2(s1_idx as u32, Op::Add, vi_idx as u8, false), &mut s2_map, &mut s2_list, &mut s2_sorted);
                    }
                    if x > v {
                        add_s2(x - v, pack_s2(s1_idx as u32, Op::Sub, vi_idx as u8, false), &mut s2_map, &mut s2_list, &mut s2_sorted);
                    } else if v > x {
                        add_s2(v - x, pack_s2(s1_idx as u32, Op::Sub, vi_idx as u8, true), &mut s2_map, &mut s2_list, &mut s2_sorted);
                    }
                    if v > 1 && x % v == 0 {
                        add_s2(x / v, pack_s2(s1_idx as u32, Op::Div, vi_idx as u8, false), &mut s2_map, &mut s2_list, &mut s2_sorted);
                    }
                    if s2_map.len() >= max_s2 {
                        break 'add_pass;
                    }
                }
            }
            s2_sorted.sort_unstable();
        }

        Self {
            limit,
            vals,
            init_prog,
            v_map,
            v_divs,
            s1_list,
            s1_map,
            s1_divs,
            s2_map,
            s2_list,
            s2_sorted,
            max_s1,
        }
    }

    /// Batch ModTable Pass: Indexes ALL `r in S2` (EVEN `r > M_i`!!) by `r % M_i` for every large bank multiplier `M_i in V`!
    /// Finds ALL 4-op transitions `val = q * M_i +- r` (r in S2) across a batch of query values in ~2ms per M_i!
    /// Returns per-query list of `(q, BackStep::MulVAddSubS2)`.
    fn modtable_query_batch(&self, queries: &[u64], min_m: u64) -> Vec<Vec<(u64, BackStep)>> {
        let mut results: Vec<Vec<(u64, BackStep)>> = vec![Vec::new(); queries.len()];
        if self.s2_list.is_empty() || queries.is_empty() {
            return results;
        }
        // Select up to 24 largest bank multipliers >= min_m!
        let mut huge_divs: Vec<(FastDiv, u8)> = self
            .v_divs
            .iter()
            .copied()
            .filter(|&(fd, _)| fd.d >= min_m)
            .collect();
        huge_divs.sort_unstable_by(|a, b| b.0.d.cmp(&a.0.d));
        huge_divs.truncate(24);
        if huge_divs.is_empty() {
            return results;
        }

        // Filter s2_list once to exclude gigantic values that could never fit tight value_limit offsets
        let max_r = (self.limit / 4).max(1_000_000);
        let mut mod_map = FastU64Map::<u32>::with_capacity(self.s2_list.len().min(600_000) + 16);

        for (fd, vi) in huge_divs {
            mod_map.clear();
            let d = fd.d;
            for (pos, &(r, _)) in self.s2_list.iter().enumerate() {
                if r > max_r {
                    continue;
                }
                let (_, rem) = fd.divrem(r);
                mod_map.insert_if_absent(rem + 1, pos as u32);
            }
            for (qi, &val) in queries.iter().enumerate() {
                if val <= d {
                    continue;
                }
                let (_, trem) = fd.divrem(val);
                // Check +r: (val - r) % d == 0  <=>  r % d == trem
                if let Some(pos) = mod_map.get(trem + 1) {
                    let (r, r_code) = self.s2_list[pos as usize];
                    if val > r {
                        let q = (val - r) / d;
                        if q >= 1 {
                            results[qi].push((q, BackStep::MulVAddSubS2 { m: vi, r_s2: r_code, sub: false }));
                        }
                    }
                }
                // Check -r: (val + r) % d == 0  <=>  r % d == (d - trem) % d
                let need = if trem == 0 { 0 } else { d - trem };
                if let Some(pos) = mod_map.get(need + 1) {
                    let (r, r_code) = self.s2_list[pos as usize];
                    if val <= self.limit.saturating_sub(r) {
                        let q = (val + r) / d;
                        if q >= 1 {
                            results[qi].push((q, BackStep::MulVAddSubS2 { m: vi, r_s2: r_code, sub: true }));
                        }
                    }
                }
            }
        }
        results
    }

    #[inline(always)]
    fn f2_proximity_bonus(&self, x: u64) -> u32 {
        if self.s2_sorted.is_empty() {
            return 0;
        }
        let pos = self.s2_sorted.partition_point(|&v| v < x);
        let mut best_d = u64::MAX;
        if pos < self.s2_sorted.len() {
            best_d = best_d.min(self.s2_sorted[pos] - x);
        }
        if pos > 0 {
            best_d = best_d.min(x - self.s2_sorted[pos - 1]);
        }
        if best_d == 0 {
            120
        } else if self.v_map.contains(best_d) {
            100
        } else if self.s1_map.contains(best_d) {
            70
        } else {
            let db = bits(best_d);
            if db <= 12 { (16 - db) * 4 } else { 0 }
        }
    }

    fn try_close(&self, x: u64, max_base_cost: usize, allow_s1_pair: bool) -> Option<(usize, BasePlan)> {
        if let Some(idx) = self.v_map.get(x) {
            return Some((0, BasePlan::InBank(idx)));
        }
        if max_base_cost == 0 {
            return None;
        }
        if let Some(idx) = self.s1_map.get(x) {
            return Some((1, BasePlan::InS1(idx)));
        }
        if max_base_cost == 1 {
            return None;
        }
        if let Some(code) = self.s2_map.get(x) {
            return Some((2, BasePlan::InS2(code)));
        }
        let sq = x.isqrt();
        if sq * sq == x {
            if let Some(idx) = self.s1_map.get(sq) {
                return Some((2, BasePlan::SqS1(idx)));
            }
        }
        if max_base_cost == 2 {
            return None;
        }
        if self.s2_map.len() > 0 {
            for (vi, &v) in self.vals.iter().enumerate() {
                if x > v {
                    if let Some(code) = self.s2_map.get(x - v) {
                        return Some((3, BasePlan::S2OpV { s2: code, op: Op::Add, v: vi as u8, rev: false }));
                    }
                }
                if x + v <= self.limit {
                    if let Some(code) = self.s2_map.get(x + v) {
                        return Some((3, BasePlan::S2OpV { s2: code, op: Op::Sub, v: vi as u8, rev: false }));
                    }
                }
                if v > x {
                    if let Some(code) = self.s2_map.get(v - x) {
                        return Some((3, BasePlan::S2OpV { s2: code, op: Op::Sub, v: vi as u8, rev: true }));
                    }
                }
                if v > 1 && x % v == 0 {
                    if let Some(code) = self.s2_map.get(x / v) {
                        return Some((3, BasePlan::S2OpV { s2: code, op: Op::Mul, v: vi as u8, rev: false }));
                    }
                }
                if v > 1 && x <= self.limit / v {
                    if let Some(code) = self.s2_map.get(x * v) {
                        return Some((3, BasePlan::S2OpV { s2: code, op: Op::Div, v: vi as u8, rev: false }));
                    }
                }
            }
        }
        if sq * sq == x {
            if let Some(code) = self.s2_map.get(sq) {
                return Some((3, BasePlan::SqS2(code)));
            }
        }
        if allow_s1_pair {
            let max_prod = (self.max_s1 as u128) * (self.max_s1 as u128);
            if (x as u128) <= max_prod {
                if x >= 32 {
                    for &(fd, idx_a) in &self.s1_divs {
                        let a = fd.d;
                        if a >= x {
                            continue;
                        }
                        if (a as u128) * (self.max_s1 as u128) < x as u128 {
                            break;
                        }
                        let (q, rem) = fd.divrem(x);
                        if rem == 0 {
                            if let Some(idx_b) = self.s1_map.get(q) {
                                return Some((3, BasePlan::S1OpS1 { a: idx_a, op: Op::Mul, b: idx_b }));
                            }
                        }
                    }
                }
                if x <= self.max_s1.saturating_mul(2) {
                    for (idx_a, e) in self.s1_list.iter().enumerate() {
                        let a = e.val;
                        if x > a {
                            if let Some(idx_b) = self.s1_map.get(x - a) {
                                return Some((3, BasePlan::S1OpS1 { a: idx_a as u32, op: Op::Add, b: idx_b }));
                            }
                        }
                        if x + a <= self.limit {
                            if let Some(idx_b) = self.s1_map.get(x + a) {
                                return Some((3, BasePlan::S1OpS1 { a: idx_b, op: Op::Sub, b: idx_a as u32 }));
                            }
                        }
                    }
                }
            }
        }
        None
    }

    fn solve_value(&self, target: u64, max_cost: usize, beam_width: usize) -> Option<ValuePlan> {
        self.solve_value_full(target, max_cost, beam_width, None, &[])
    }

    fn solve_value_full(
        &self,
        target: u64,
        max_cost: usize,
        beam_width: usize,
        resonant: Option<&FastU64Map<u8>>,
        seed_c4: &[(u64, BackStep)],
    ) -> Option<ValuePlan> {
        if let Some((c, b)) = self.try_close(target, max_cost.min(3), true) {
            return Some(ValuePlan {
                cost: c,
                base: b,
                steps: vec![],
            });
        }
        if max_cost <= 3 {
            return None;
        }

        let mut nodes: Vec<(u32, BackStep)> = Vec::with_capacity(beam_width * max_cost * 4);
        let mut buckets: Vec<Vec<(u64, u32)>> = vec![Vec::new(); max_cost + 1];
        buckets[0].push((target, u32::MAX));

        let mut best_cost = max_cost + 1;
        let mut best_end: Option<(u32, BasePlan)> = None;
        let mut seen_cost = FastU64Map::<u8>::with_capacity(beam_width * 16 + 64);
        seen_cost.insert_if_absent(target, 0);

        // Inject precomputed ModTable 4-op `MulVAddSubS2` jumps (ALL 500k S2 residues mod M_i!)
        if max_cost >= 4 {
            for &(q, st) in seed_c4 {
                if q > 0 && seen_cost.insert_if_absent(q, 4) {
                    let id = nodes.len() as u32;
                    nodes.push((u32::MAX, st));
                    buckets[4].push((q, id));
                }
            }
        }

        if max_cost >= 5 {
            let mut recip_added = 0usize;
            for (vi, &v) in self.vals.iter().enumerate() {
                if v >= 2 && v <= 24 && target <= self.limit / v {
                    let scaled = target * v;
                    if seen_cost.insert_if_absent(scaled, 1) {
                        let id = nodes.len() as u32;
                        nodes.push((u32::MAX, BackStep::OpV { op: Op::Div, v: vi as u8, rev: false }));
                        buckets[1].push((scaled, id));
                        recip_added += 1;
                        if recip_added >= 5 {
                            break;
                        }
                    }
                }
            }
        }

        for c in 0..max_cost {
            if c >= best_cost {
                break;
            }
            let mut layer = std::mem::take(&mut buckets[c]);
            if layer.is_empty() {
                continue;
            }
            layer.sort_unstable_by_key(|&(v, _)| v);
            layer.dedup_by_key(|x| x.0);

            let mut scored: Vec<(u32, u64, u32)> = layer
                .into_iter()
                .map(|(v, nid)| {
                    let mut sc = complexity_score(v);
                    sc = sc.saturating_sub(self.f2_proximity_bonus(v));
                    if let Some(rmap) = resonant {
                        if let Some(cnt) = rmap.get(v) {
                            if cnt >= 2 {
                                sc = sc.saturating_sub(80);
                            }
                        }
                    }
                    (sc, v, nid)
                })
                .collect();
            scored.sort_unstable_by_key(|&(sc, v, _)| (sc, v));

            let check_lim = scored.len().min(beam_width * 2);
            let avail_base = (best_cost - 1 - c).min(3);
            if c > 0 {
                for (rank_i, &(_, val, nid)) in scored[..check_lim].iter().enumerate() {
                    let cur_avail = (best_cost - 1 - c).min(avail_base);
                    if let Some((bc, bp)) = self.try_close(val, cur_avail, rank_i < 6) {
                        if c + bc < best_cost {
                            best_cost = c + bc;
                            best_end = Some((nid, bp));
                            if best_cost <= c + 1 {
                                break;
                            }
                        }
                    }
                }
            }
            if c + 1 >= best_cost {
                break;
            }

            let expand_lim = scored.len().min(beam_width);

            let push_state = |next_c: usize,
                              q: u64,
                              parent: u32,
                              step: BackStep,
                              buckets: &mut [Vec<(u64, u32)>],
                              nodes: &mut Vec<(u32, BackStep)>,
                              seen_cost: &mut FastU64Map<u8>| {
                if q == 0 || next_c >= best_cost {
                    return;
                }
                if let Some(prev_c) = seen_cost.get(q) {
                    if (prev_c as usize) <= next_c {
                        return;
                    }
                }
                seen_cost.insert_if_absent(q, next_c as u8);
                let id = nodes.len() as u32;
                nodes.push((parent, step));
                buckets[next_c].push((q, id));
            };

            for (exp_idx, &(_, val, nid)) in scored[..expand_lim].iter().enumerate() {
                if c + 1 < best_cost {
                    let sq = val.isqrt();
                    if sq * sq == val && sq > 1 {
                        push_state(c + 1, sq, nid, BackStep::Square, &mut buckets, &mut nodes, &mut seen_cost);
                    }
                }

                for &(fd, vi) in &self.v_divs {
                    let d = fd.d;
                    if d >= val {
                        continue;
                    }
                    let (q, rem) = fd.divrem(val);
                    if rem == 0 {
                        if c + 1 < best_cost {
                            push_state(
                                c + 1,
                                q,
                                nid,
                                BackStep::OpV { op: Op::Mul, v: vi, rev: false },
                                &mut buckets,
                                &mut nodes,
                                &mut seen_cost,
                            );
                        }
                    } else if c + 2 < best_cost {
                        if let Some(ri) = self.v_map.get(rem) {
                            push_state(
                                c + 2,
                                q,
                                nid,
                                BackStep::MulVAddSubV { m: vi, r: ri, sub: false },
                                &mut buckets,
                                &mut nodes,
                                &mut seen_cost,
                            );
                        } else if c + 4 < best_cost && d >= 10_000 && self.s2_map.len() > 0 {
                            // 4-op MulVAddSubS2: val = q * v + s2 (0.3 us for all huge V!)
                            if let Some(r_s2) = self.s2_map.get(rem) {
                                push_state(
                                    c + 4,
                                    q,
                                    nid,
                                    BackStep::MulVAddSubS2 { m: vi, r_s2, sub: false },
                                    &mut buckets,
                                    &mut nodes,
                                    &mut seen_cost,
                                );
                            }
                        }
                        let up = d - rem;
                        if val + up <= self.limit {
                            if let Some(ri) = self.v_map.get(up) {
                                push_state(
                                    c + 2,
                                    q + 1,
                                    nid,
                                    BackStep::MulVAddSubV { m: vi, r: ri, sub: true },
                                    &mut buckets,
                                    &mut nodes,
                                    &mut seen_cost,
                                );
                            } else if c + 4 < best_cost && d >= 10_000 && self.s2_map.len() > 0 {
                                if let Some(r_s2) = self.s2_map.get(up) {
                                    push_state(
                                        c + 4,
                                        q + 1,
                                        nid,
                                        BackStep::MulVAddSubS2 { m: vi, r_s2, sub: true },
                                        &mut buckets,
                                        &mut nodes,
                                        &mut seen_cost,
                                    );
                                }
                            }
                        }
                    }
                }

                // Rational scaling (+2) for top-4 states only
                if exp_idx < 4 && c + 2 < best_cost {
                    for &(fd_d, di) in &self.v_divs {
                        let dd = fd_d.d;
                        if dd > 24 || val > self.limit / dd {
                            continue;
                        }
                        let scaled = val * dd;
                        for &(fd_m, mi) in &self.v_divs {
                            if fd_m.d <= dd * 4 || fd_m.d >= scaled {
                                continue;
                            }
                            let (q, rem) = fd_m.divrem(scaled);
                            if rem == 0 {
                                push_state(
                                    c + 2,
                                    q,
                                    nid,
                                    BackStep::RatMulVDivV { m: mi, d: di },
                                    &mut buckets,
                                    &mut nodes,
                                    &mut seen_cost,
                                );
                            }
                        }
                    }
                }

                // Single-pass 2/3/4/5-op moves via s1_divs!
                // MulS1AddSubS2 (+5 ops) achieves ~31 bits in 5 ops (3.3 BILLION pairs!), smashing 60-bit targets in 7-8 ops!
                if exp_idx < 8 && c + 2 < best_cost && val > 256 {
                    let allow_3 = c + 3 < best_cost;
                    let allow_4 = c + 4 < best_cost;
                    let allow_5 = exp_idx < 3 && c <= 2 && c + 5 < best_cost && self.s2_map.len() > 0 && val > 10_000_000;
                    let min_d_3 = if val > 100_000_000 { 4_000 } else { 256 };
                    let min_d_4 = if val > 1_000_000_000 { 50_000 } else { 2_000 };
                    let min_d_5 = if val > 1_000_000_000_000 { 500_000 } else { 100_000 };
                    for &(fd, m_s1) in &self.s1_divs {
                        let d = fd.d;
                        if d >= val {
                            continue;
                        }
                        if d < min_d_3 {
                            break;
                        }
                        let (q, rem) = fd.divrem(val);
                        if rem == 0 {
                            push_state(c + 2, q, nid, BackStep::MulS1 { m: m_s1 }, &mut buckets, &mut nodes, &mut seen_cost);
                            continue;
                        }
                        if allow_3 {
                            if let Some(ri) = self.v_map.get(rem) {
                                push_state(
                                    c + 3,
                                    q,
                                    nid,
                                    BackStep::MulS1AddSubV { m: m_s1, r: ri, sub: false },
                                    &mut buckets,
                                    &mut nodes,
                                    &mut seen_cost,
                                );
                            } else if allow_4 && d >= min_d_4 {
                                if let Some(r_s1) = self.s1_map.get(rem) {
                                    push_state(
                                        c + 4,
                                        q,
                                        nid,
                                        BackStep::MulS1AddSubS1 { m: m_s1, r: r_s1, sub: false },
                                        &mut buckets,
                                        &mut nodes,
                                        &mut seen_cost,
                                    );
                                } else if allow_5 && d >= min_d_5 {
                                    if let Some(r_s2) = self.s2_map.get(rem) {
                                        push_state(
                                            c + 5,
                                            q,
                                            nid,
                                            BackStep::MulS1AddSubS2 { m: m_s1, r_s2, sub: false },
                                            &mut buckets,
                                            &mut nodes,
                                            &mut seen_cost,
                                        );
                                    }
                                }
                            }
                            let up = d - rem;
                            if val + up <= self.limit {
                                if let Some(ri) = self.v_map.get(up) {
                                    push_state(
                                        c + 3,
                                        q + 1,
                                        nid,
                                        BackStep::MulS1AddSubV { m: m_s1, r: ri, sub: true },
                                        &mut buckets,
                                        &mut nodes,
                                        &mut seen_cost,
                                    );
                                } else if allow_4 && d >= min_d_4 {
                                    if let Some(r_s1) = self.s1_map.get(up) {
                                        push_state(
                                            c + 4,
                                            q + 1,
                                            nid,
                                            BackStep::MulS1AddSubS1 { m: m_s1, r: r_s1, sub: true },
                                            &mut buckets,
                                            &mut nodes,
                                            &mut seen_cost,
                                        );
                                    } else if allow_5 && d >= min_d_5 {
                                        if let Some(r_s2) = self.s2_map.get(up) {
                                            push_state(
                                                c + 5,
                                                q + 1,
                                                nid,
                                                BackStep::MulS1AddSubS2 { m: m_s1, r_s2, sub: true },
                                                &mut buckets,
                                                &mut nodes,
                                                &mut seen_cost,
                                            );
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }

        let (mut cur, base) = best_end?;
        let mut steps = Vec::new();
        while cur != u32::MAX {
            let (par, st) = nodes[cur as usize];
            steps.push(st);
            cur = par;
        }
        Some(ValuePlan {
            cost: best_cost,
            base,
            steps,
        })
    }

    fn emit_plan(&self, plan: &ValuePlan, s0: u8, s1: u8, prog: &mut Vec<Inst>) -> u8 {
        let mut cur = match plan.base {
            BasePlan::InBank(idx) => idx,
            BasePlan::InS1(idx) => {
                let e = self.s1_list[idx as usize];
                prog.push(Inst(e.op, e.a, e.b, s0));
                s0
            }
            BasePlan::InS2(code) => {
                let (s1_idx, op, v_idx, rev) = unpack_s2(code);
                let e = self.s1_list[s1_idx as usize];
                prog.push(Inst(e.op, e.a, e.b, s0));
                if rev {
                    prog.push(Inst(op, v_idx, s0, s0));
                } else {
                    prog.push(Inst(op, s0, v_idx, s0));
                }
                s0
            }
            BasePlan::SqS1(idx) => {
                let e = self.s1_list[idx as usize];
                prog.push(Inst(e.op, e.a, e.b, s0));
                prog.push(Inst(Op::Mul, s0, s0, s0));
                s0
            }
            BasePlan::SqS2(code) => {
                let (s1_idx, op, v_idx, rev) = unpack_s2(code);
                let e = self.s1_list[s1_idx as usize];
                prog.push(Inst(e.op, e.a, e.b, s0));
                if rev {
                    prog.push(Inst(op, v_idx, s0, s0));
                } else {
                    prog.push(Inst(op, s0, v_idx, s0));
                }
                prog.push(Inst(Op::Mul, s0, s0, s0));
                s0
            }
            BasePlan::S2OpV { s2, op: op2, v: v2, rev: rev2 } => {
                let (s1_idx, op1, v1, rev1) = unpack_s2(s2);
                let e = self.s1_list[s1_idx as usize];
                prog.push(Inst(e.op, e.a, e.b, s0));
                if rev1 {
                    prog.push(Inst(op1, v1, s0, s0));
                } else {
                    prog.push(Inst(op1, s0, v1, s0));
                }
                if rev2 {
                    prog.push(Inst(op2, v2, s0, s0));
                } else {
                    prog.push(Inst(op2, s0, v2, s0));
                }
                s0
            }
            BasePlan::S1OpS1 { a, op, b } => {
                let ea = self.s1_list[a as usize];
                let eb = self.s1_list[b as usize];
                prog.push(Inst(ea.op, ea.a, ea.b, s0));
                prog.push(Inst(eb.op, eb.a, eb.b, s1));
                prog.push(Inst(op, s0, s1, s0));
                s0
            }
        };

        for &st in &plan.steps {
            match st {
                BackStep::OpV { op, v, rev } => {
                    if rev {
                        prog.push(Inst(op, v, cur, s0));
                    } else {
                        prog.push(Inst(op, cur, v, s0));
                    }
                    cur = s0;
                }
                BackStep::Square => {
                    prog.push(Inst(Op::Mul, cur, cur, s0));
                    cur = s0;
                }
                BackStep::MulVAddSubV { m, r, sub } => {
                    prog.push(Inst(Op::Mul, cur, m, s0));
                    prog.push(Inst(if sub { Op::Sub } else { Op::Add }, s0, r, s0));
                    cur = s0;
                }
                BackStep::MulS1 { m } => {
                    let em = self.s1_list[m as usize];
                    prog.push(Inst(em.op, em.a, em.b, s1));
                    prog.push(Inst(Op::Mul, cur, s1, s0));
                    cur = s0;
                }
                BackStep::MulS1AddSubV { m, r, sub } => {
                    let em = self.s1_list[m as usize];
                    prog.push(Inst(em.op, em.a, em.b, s1));
                    prog.push(Inst(Op::Mul, cur, s1, s0));
                    prog.push(Inst(if sub { Op::Sub } else { Op::Add }, s0, r, s0));
                    cur = s0;
                }
                BackStep::MulS1AddSubS1 { m, r, sub } => {
                    let em = self.s1_list[m as usize];
                    let er = self.s1_list[r as usize];
                    prog.push(Inst(em.op, em.a, em.b, s1));
                    prog.push(Inst(Op::Mul, cur, s1, s0));
                    prog.push(Inst(er.op, er.a, er.b, s1));
                    prog.push(Inst(if sub { Op::Sub } else { Op::Add }, s0, s1, s0));
                    cur = s0;
                }
                BackStep::MulVAddSubS2 { m, r_s2, sub } => {
                    let (rs1, rop, rv, rrev) = unpack_s2(r_s2);
                    let er = self.s1_list[rs1 as usize];
                    prog.push(Inst(Op::Mul, cur, m, s0));
                    prog.push(Inst(er.op, er.a, er.b, s1));
                    if rrev {
                        prog.push(Inst(rop, rv, s1, s1));
                    } else {
                        prog.push(Inst(rop, s1, rv, s1));
                    }
                    prog.push(Inst(if sub { Op::Sub } else { Op::Add }, s0, s1, s0));
                    cur = s0;
                }
                BackStep::MulS1AddSubS2 { m, r_s2, sub } => {
                    let em = self.s1_list[m as usize];
                    let (rs1, rop, rv, rrev) = unpack_s2(r_s2);
                    let er = self.s1_list[rs1 as usize];
                    prog.push(Inst(em.op, em.a, em.b, s1));
                    prog.push(Inst(Op::Mul, cur, s1, s0));
                    prog.push(Inst(er.op, er.a, er.b, s1));
                    if rrev {
                        prog.push(Inst(rop, rv, s1, s1));
                    } else {
                        prog.push(Inst(rop, s1, rv, s1));
                    }
                    prog.push(Inst(if sub { Op::Sub } else { Op::Add }, s0, s1, s0));
                    cur = s0;
                }
                BackStep::RatMulVDivV { m, d } => {
                    prog.push(Inst(Op::Mul, cur, m, s0));
                    prog.push(Inst(Op::Div, s0, d, s0));
                    cur = s0;
                }
            }
        }
        cur
    }

    fn emit_fallback(&self, target: u64, s0: u8, s1: u8, prog: &mut Vec<Inst>) -> Option<u8> {
        if let Some(idx) = self.v_map.get(target) {
            return Some(idx);
        }
        let (b_idx, b_val) = self
            .vals
            .iter()
            .enumerate()
            .filter(|&(_, &v)| (2..=4096).contains(&v))
            .max_by_key(|&(_, &v)| v)?;
        let one_idx = self.v_map.get(1)?;
        let two_idx = self.v_map.get(2);

        let mut rem_digits: Vec<(u64, bool)> = Vec::new();
        let mut x = target;
        let mut top_plan: Option<ValuePlan> = None;
        while x > 0 {
            if let Some(p) = self.solve_value(x, 5, 16) {
                top_plan = Some(p);
                break;
            }
            let rem = x % b_val;
            let up = rem > b_val / 2 && x + (b_val - rem) <= self.limit;
            if up {
                rem_digits.push((b_val - rem, true));
                x = x / b_val + 1;
            } else {
                rem_digits.push((rem, false));
                x /= b_val;
            }
        }

        let emit_binary = |val: u64, dst: u8, prog: &mut Vec<Inst>| -> bool {
            let Some(two) = two_idx else { return false; };
            let b = bits(val);
            if b == 0 {
                return false;
            }
            if val == 1 {
                prog.push(Inst(Op::Mul, one_idx, one_idx, dst));
                return true;
            }
            let mut started = false;
            for bit in (0..b).rev() {
                if !started {
                    prog.push(Inst(Op::Mul, one_idx, one_idx, dst));
                    started = true;
                    continue;
                }
                prog.push(Inst(Op::Mul, dst, two, dst));
                if (val >> bit) & 1 == 1 {
                    prog.push(Inst(Op::Add, dst, one_idx, dst));
                }
            }
            true
        };

        let mut cur = if let Some(tp) = top_plan {
            self.emit_plan(&tp, s0, s1, prog)
        } else {
            let (top_d, _) = rem_digits.pop()?;
            if let Some(vi) = self.v_map.get(top_d) {
                vi
            } else if let Some(p) = self.solve_value(top_d, 4, 8) {
                self.emit_plan(&p, s0, s1, prog)
            } else if emit_binary(top_d, s0, prog) {
                s0
            } else {
                return None;
            }
        };

        for &(d, sub) in rem_digits.iter().rev() {
            prog.push(Inst(Op::Mul, cur, b_idx as u8, s0));
            cur = s0;
            if d == 0 {
                continue;
            }
            let op = if sub { Op::Sub } else { Op::Add };
            if let Some(vi) = self.v_map.get(d) {
                prog.push(Inst(op, s0, vi, s0));
            } else if let Some(si) = self.s1_map.get(d) {
                let e = self.s1_list[si as usize];
                prog.push(Inst(e.op, e.a, e.b, s1));
                prog.push(Inst(op, s0, s1, s0));
            } else if let Some(code) = self.s2_map.get(d) {
                let (s1_idx, op2, v_idx, rev) = unpack_s2(code);
                let e = self.s1_list[s1_idx as usize];
                prog.push(Inst(e.op, e.a, e.b, s1));
                if rev {
                    prog.push(Inst(op2, v_idx, s1, s1));
                } else {
                    prog.push(Inst(op2, s1, v_idx, s1));
                }
                prog.push(Inst(op, s0, s1, s0));
            } else if emit_binary(d, s1, prog) {
                prog.push(Inst(op, s0, s1, s0));
            } else {
                return None;
            }
        }
        Some(cur)
    }
}

fn build_multiscale_bank(
    starts: &[u64],
    limit: u64,
    k: usize,
    med_range: (u64, u64),
    hi_range: (u64, u64),
    n_small: usize,
    n_med: usize,
    seed: u64,
    build_s2: bool,
) -> Bank {
    let mut rng = Rng(seed);
    let mut vals: Vec<u64> = Vec::with_capacity(k);
    let mut prog: Vec<Inst> = Vec::with_capacity(k);
    let mut seen: HashMap<u64, u8> = HashMap::with_capacity(k * 2);

    for &v in starts {
        if vals.len() < k {
            seen.entry(v).or_insert(vals.len() as u8);
            vals.push(v);
        }
    }

    let add_op = |op: Op, a: u8, b: u8, vals: &mut Vec<u64>, prog: &mut Vec<Inst>, seen: &mut HashMap<u64, u8>| -> bool {
        if vals.len() >= k {
            return false;
        }
        let Some(v) = evaluate(op, vals[a as usize], vals[b as usize], limit) else {
            return false;
        };
        if seen.contains_key(&v) {
            return false;
        }
        let dst = vals.len() as u8;
        vals.push(v);
        prog.push(Inst(op, a, b, dst));
        seen.insert(v, dst);
        true
    };

    if !seen.contains_key(&1) {
        add_op(Op::Div, 0, 0, &mut vals, &mut prog, &mut seen);
    }
    if let Some(&i1) = seen.get(&1) {
        if !seen.contains_key(&2) {
            add_op(Op::Add, i1, i1, &mut vals, &mut prog, &mut seen);
        }
    }

    let desired_smalls: [u64; 14] = [3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 4, 6, 8, 9];
    for &ds in &desired_smalls {
        if vals.len() >= (starts.len() + n_small).min(k) {
            break;
        }
        if seen.contains_key(&ds) || ds > limit {
            continue;
        }
        'find_ds: for i in 0..vals.len() {
            for j in i..vals.len() {
                for &(op, a, b) in &[
                    (Op::Add, i, j),
                    (Op::Mul, i, j),
                    (Op::Sub, i, j),
                    (Op::Sub, j, i),
                    (Op::Div, i, j),
                    (Op::Div, j, i),
                ] {
                    if evaluate(op, vals[a], vals[b], limit) == Some(ds) {
                        add_op(op, a as u8, b as u8, &mut vals, &mut prog, &mut seen);
                        break 'find_ds;
                    }
                }
            }
        }
    }

    let mut grow_to = |target_len: usize, lo: u64, hi: u64| {
        let hi = hi.min(limit);
        let lo = lo.min(hi);
        while vals.len() < target_len.min(k) {
            let mut best: Option<(i64, Op, u8, u8)> = None;
            let n = vals.len();
            for i in 0..n {
                for j in i..n {
                    for &(op, a, b) in &[
                        (Op::Add, i, j),
                        (Op::Mul, i, j),
                        (Op::Sub, i, j),
                        (Op::Sub, j, i),
                        (Op::Div, i, j),
                        (Op::Div, j, i),
                    ] {
                        let Some(v) = evaluate(op, vals[a], vals[b], limit) else {
                            continue;
                        };
                        if seen.contains_key(&v) {
                            continue;
                        }
                        let mut score: i64 = if v >= lo && v <= hi {
                            10_000
                        } else {
                            let dist = if v < lo {
                                bits(lo).saturating_sub(bits(v)) as i64
                            } else {
                                bits(v).saturating_sub(bits(hi)) as i64
                            };
                            -dist * 400
                        };
                        if v % 2 == 1 { score += 500; }
                        if v % 3 != 0 { score += 250; }
                        if v % 5 != 0 { score += 150; }
                        if v % 7 != 0 { score += 100; }
                        let mut coprime_bonus = 0i64;
                        let mut min_gap = u64::MAX;
                        let tail_start = vals.len().saturating_sub(10);
                        for &ev in &vals[tail_start..] {
                            if ev >= lo / 2 && ev <= hi.saturating_mul(2) {
                                if gcd(v, ev) == 1 { coprime_bonus += 80; }
                                min_gap = min_gap.min(v.abs_diff(ev));
                            }
                        }
                        score += coprime_bonus.min(800);
                        if min_gap < (hi - lo) / 60 + 2 {
                            score -= 700;
                        }
                        score += (rng.next_u64() % 350) as i64;
                        if best.is_none_or(|old| score > old.0) {
                            best = Some((score, op, a as u8, b as u8));
                        }
                    }
                }
            }
            if let Some((_, op, a, b)) = best {
                if !add_op(op, a, b, &mut vals, &mut prog, &mut seen) {
                    break;
                }
            } else {
                break;
            }
        }
    };

    let t_sm = (starts.len() + n_small).min(k);
    grow_to(t_sm, 3, 60);
    let t_md = (t_sm + n_med).min(k);
    grow_to(t_md, med_range.0, med_range.1);
    grow_to(k, hi_range.0, hi_range.1);

    Bank::from_vals(vals, prog, limit, build_s2)
}

fn solve_with_bank(
    p: &Puzzle,
    bank: &Bank,
    beam_width: usize,
    use_mst: bool,
    budget_cap: usize,
) -> Option<Program> {
    let k = bank.vals.len();
    if k > REGISTERS - 2 {
        return None;
    }
    let s0 = k as u8;
    let s1 = (k + 1) as u8;
    let n = p.targets.len();
    let max_per_target = match p.max_bits() {
        0..=25 => 6,
        26..=38 => 8,
        39..=50 => 10,
        _ => 12,
    };

    let mut standalone: Vec<Option<ValuePlan>> = Vec::with_capacity(n);
    let mut total_est = bank.init_prog.len();

    let mut res_counts: HashMap<u64, u8> = HashMap::with_capacity(n * 32);
    for &t in &p.targets {
        for &(fd, _) in &bank.v_divs {
            if fd.d >= t { continue; }
            let (q, rem) = fd.divrem(t);
            if rem == 0 || bank.v_map.contains(rem) {
                let e = res_counts.entry(q).or_default();
                *e = e.saturating_add(1);
            }
            if rem != 0 && t + (fd.d - rem) <= p.value_limit && bank.v_map.contains(fd.d - rem) {
                let e = res_counts.entry(q + 1).or_default();
                *e = e.saturating_add(1);
            }
        }
    }
    let mut resonant_map = FastU64Map::<u8>::with_capacity(res_counts.len() + 16);
    for (q, cnt) in res_counts {
        if cnt >= 2 {
            resonant_map.insert_if_absent(q, cnt);
        }
    }

    // ModTable Batch Pass 1 & Pass 2 across ALL targets simultaneously!
    // Indexes ALL ~500k S2 residues modulo each huge M_i in V (even when r > M_i!!).
    let min_m_mod = if p.max_bits() >= 50 { 200_000 } else { 30_000 };
    let pass1_hits = bank.modtable_query_batch(&p.targets, min_m_mod);

    // Pass 2: collect top 8 smallest Pass-1 quotients per target and run ONE MORE ModTable pass!
    // Finds `4 + 4 + 0/1 = 8..9 OPS` paths on 60-bit random targets in ~30ms for ALL 32 targets!
    let mut pass2_best: Vec<Option<ValuePlan>> = vec![None; n];
    let mut p2_queries: Vec<u64> = Vec::new();
    let mut p2_meta: Vec<(usize, BackStep)> = Vec::new();
    for idx in 0..n {
        let mut hits = pass1_hits[idx].clone();
        hits.sort_unstable_by_key(|&(q, _)| q);
        hits.dedup_by_key(|x| x.0);
        // Check immediate Pass 1 closes (4..7 ops!)
        for &(q1, st1) in &hits {
            if let Some((bc, bp)) = bank.try_close(q1, 3, false) {
                let tot = 4 + bc;
                if pass2_best[idx].as_ref().is_none_or(|b| tot < b.cost) {
                    pass2_best[idx] = Some(ValuePlan {
                        cost: tot,
                        base: bp,
                        steps: vec![st1],
                    });
                }
            }
        }
        if pass2_best[idx].as_ref().is_some_and(|b| b.cost <= 7) {
            continue;
        }
        for &(q1, st1) in hits.iter().take(10) {
            if q1 > min_m_mod {
                p2_queries.push(q1);
                p2_meta.push((idx, st1));
            }
        }
    }
    if !p2_queries.is_empty() {
        let p2_res = bank.modtable_query_batch(&p2_queries, min_m_mod);
        for (qi, hits2) in p2_res.into_iter().enumerate() {
            let (t_idx, st1) = p2_meta[qi];
            let cur_best = pass2_best[t_idx].as_ref().map_or(max_per_target + 1, |b| b.cost);
            if cur_best <= 8 {
                continue;
            }
            for (q2, st2) in hits2 {
                let avail = (cur_best - 1).saturating_sub(8).min(2);
                if let Some((bc, bp)) = bank.try_close(q2, avail, false) {
                    let tot = 8 + bc;
                    if pass2_best[t_idx].as_ref().is_none_or(|b| tot < b.cost) {
                        // Forward order: base -> st2 -> st1!
                        pass2_best[t_idx] = Some(ValuePlan {
                            cost: tot,
                            base: bp,
                            steps: vec![st2, st1],
                        });
                    }
                }
            }
        }
    }

    for (idx, &t) in p.targets.iter().enumerate() {
        let cap = pass2_best[idx]
            .as_ref()
            .map_or(max_per_target, |b| b.cost.saturating_sub(1));
        let beam_plan = if cap >= 1 {
            bank.solve_value_full(t, cap, beam_width, Some(&resonant_map), &pass1_hits[idx])
        } else {
            None
        };
        let winner_plan = match (beam_plan, pass2_best[idx].clone()) {
            (Some(a), Some(b)) => Some(if a.cost <= b.cost { a } else { b }),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };
        total_est += winner_plan.as_ref().map_or(14, |pl| pl.cost);
        standalone.push(winner_plan);
        if total_est > budget_cap + 25 {
            return None;
        }
    }

    let mut direct_prog = bank.init_prog.clone();
    let mut ok = true;
    for (idx, &t) in p.targets.iter().enumerate() {
        if let Some(ref pl) = standalone[idx] {
            bank.emit_plan(pl, s0, s1, &mut direct_prog);
        } else if bank.emit_fallback(t, s0, s1, &mut direct_prog).is_none() {
            ok = false;
            break;
        }
    }

    let mut best_prog: Option<Program> = if ok {
        let mut best = direct_prog.clone();
        if let Some(dag) = Dag::lift(p, &direct_prog) {
            if let Some(sched) = dag.schedule() {
                if sched.len() < best.len() {
                    best = sched;
                }
            }
        }
        Some(best)
    } else {
        None
    };

    if use_mst && n >= 2 {
        #[derive(Clone)]
        enum EdgeKind {
            Diff(ValuePlan),
            ExactMul(ValuePlan),
            MulDiff(u64, bool, ValuePlan),
        }
        let mut chosen: Vec<Option<(usize, usize, EdgeKind)>> = vec![None; n];
        let mut any_edge = false;
        for j in 1..n {
            let tj = p.targets[j];
            let mut best_c = standalone[j].as_ref().map_or(14, |pl| pl.cost);
            if best_c <= 2 {
                continue;
            }
            for i in 0..j {
                let ti = p.targets[i];
                if j - i <= 5 {
                    let diff = tj - ti;
                    if bits(diff) + 4 < bits(tj) || diff <= 1_000_000 {
                        if let Some(dplan) = bank.solve_value(diff, best_c.saturating_sub(2), 10) {
                            let c = 1 + dplan.cost;
                            if c < best_c {
                                best_c = c;
                                chosen[j] = Some((i, c, EdgeKind::Diff(dplan)));
                                any_edge = true;
                            }
                        }
                    }
                }
                if tj % ti == 0 {
                    let q = tj / ti;
                    if let Some(qplan) = bank.solve_value(q, best_c.saturating_sub(2), 10) {
                        let c = 1 + qplan.cost;
                        if c < best_c {
                            best_c = c;
                            chosen[j] = Some((i, c, EdgeKind::ExactMul(qplan)));
                            any_edge = true;
                        }
                    }
                } else {
                    for m in 2..=8u64 {
                        if !bank.v_map.contains(m) {
                            continue;
                        }
                        let Some(prod) = ti.checked_mul(m) else { break; };
                        if prod > p.value_limit {
                            break;
                        }
                        let diff = prod.abs_diff(tj);
                        if diff == 0 || (diff > 5_000_000 && bits(diff) + 12 >= bits(tj)) {
                            continue;
                        }
                        if let Some(dplan) = bank.solve_value(diff, best_c.saturating_sub(3), 8) {
                            let c = 2 + dplan.cost;
                            if c < best_c {
                                best_c = c;
                                chosen[j] = Some((i, c, EdgeKind::MulDiff(m, tj < prod, dplan)));
                                any_edge = true;
                            }
                        }
                    }
                }
            }
        }
        if any_edge {
            let mut dag = Dag::new(p);
            let mut regs = [0u64; REGISTERS];
            regs[..p.starting_values.len()].copy_from_slice(&p.starting_values);
            let mut valid = true;
            for &Inst(op, a, b, c) in &bank.init_prog {
                if let Some(v) = dag.push(Expr(op, regs[a as usize], regs[b as usize])) {
                    regs[c as usize] = v;
                } else {
                    valid = false;
                    break;
                }
            }
            if valid {
                let emit_plan_dag = |pl: &ValuePlan, dag: &mut Dag<'_>| -> Option<u64> {
                    let mut tmp = Vec::with_capacity(pl.cost);
                    let r_out = bank.emit_plan(pl, s0, s1, &mut tmp);
                    let mut r = regs;
                    for &Inst(op, a, b, c) in &tmp {
                        let v = dag.push(Expr(op, r[a as usize], r[b as usize]))?;
                        r[c as usize] = v;
                    }
                    Some(r[r_out as usize])
                };
                for j in 0..n {
                    let tj = p.targets[j];
                    if dag.has(tj) {
                        continue;
                    }
                    if let Some((par, _, ref kind)) = chosen[j] {
                        let ti = p.targets[par];
                        let res = match kind {
                            EdgeKind::Diff(dp) => emit_plan_dag(dp, &mut dag).and_then(|dv| dag.push(Expr(Op::Add, ti, dv))),
                            EdgeKind::ExactMul(qp) => emit_plan_dag(qp, &mut dag).and_then(|qv| dag.push(Expr(Op::Mul, ti, qv))),
                            EdgeKind::MulDiff(m, sub, dp) => dag.push(Expr(Op::Mul, ti, *m)).and_then(|prod| {
                                emit_plan_dag(dp, &mut dag)
                                    .and_then(|dv| dag.push(Expr(if *sub { Op::Sub } else { Op::Add }, prod, dv)))
                            }),
                        };
                        if res != Some(tj) {
                            valid = false;
                            break;
                        }
                    } else if let Some(ref pl) = standalone[j] {
                        if emit_plan_dag(pl, &mut dag) != Some(tj) {
                            valid = false;
                            break;
                        }
                    } else {
                        let mut tmp = Vec::new();
                        if let Some(r_out) = bank.emit_fallback(tj, s0, s1, &mut tmp) {
                            let mut r = regs;
                            for &Inst(op, a, b, c) in &tmp {
                                if let Some(v) = dag.push(Expr(op, r[a as usize], r[b as usize])) {
                                    r[c as usize] = v;
                                } else {
                                    valid = false;
                                    break;
                                }
                            }
                            if r[r_out as usize] != tj {
                                valid = false;
                            }
                        } else {
                            valid = false;
                        }
                        if !valid {
                            break;
                        }
                    }
                }
                if valid {
                    if let Some(sched) = dag.schedule() {
                        if best_prog.as_ref().is_none_or(|b| sched.len() < b.len()) {
                            best_prog = Some(sched);
                        }
                    }
                }
            }
        }
    }
    best_prog
}

fn solve_bank_mitm(p: &Puzzle, incumbent_len: usize, seed: u64, intensive: bool) -> Option<Program> {
    let mb = p.max_bits();
    let nt = p.targets.len();
    if nt == 0 {
        return Some(vec![]);
    }
    // 3-Band Pyramid Profiles + Multi-Scale Profiles!
    // Pyramid banks put 18-22 HUGE multipliers directly in V so MulVAddSubS2 (4 ops, 24 bits) AND
    // MulS1AddSubS2 (5 ops, 30+ bits) fire at peak density!
    let profiles: Vec<(usize, (u64, u64), (u64, u64), usize, usize)> = if mb >= 53 {
        vec![
            // 3-Band Pyramid Banks (60-bit nuclear weapon!)
            (46, (60, 2200), (1_500_000, 25_000_000), 8, 17),
            (46, (80, 3200), (3_000_000, 60_000_000), 7, 17),
            (45, (50, 1800), (800_000, 15_000_000), 8, 18),
            (46, (100, 4000), (5_000_000, 120_000_000), 7, 16),
            // High-Scale S1*S1 -> 10^9 Banks (for 5-op MulS1AddSubS2!)
            (46, (100, 2500), (8_000, 35_000), 7, 14),
            (46, (120, 3000), (12_000, 50_000), 7, 13),
            // Classic balanced multi-scale
            (46, (100, 1600), (1400, 7500), 8, 14),
            (45, (80, 1400), (2200, 12000), 8, 13),
        ]
    } else if mb >= 42 {
        vec![
            (46, (50, 1600), (400_000, 10_000_000), 8, 17),
            (46, (60, 2000), (1_000_000, 20_000_000), 7, 17),
            (45, (40, 1200), (150_000, 4_000_000), 8, 18),
            (46, (80, 2000), (4_000, 20_000), 7, 15),
            (46, (60, 1100), (900, 5000), 8, 16),
            (45, (80, 1400), (1500, 8000), 8, 15),
        ]
    } else if mb >= 31 {
        vec![
            (46, (30, 900), (80_000, 2_500_000), 8, 18),
            (45, (40, 1100), (200_000, 5_000_000), 8, 17),
            (45, (40, 600), (500, 2800), 9, 16),
            (46, (50, 800), (1500, 8000), 8, 16),
            (42, (30, 450), (400, 2200), 10, 16),
        ]
    } else {
        vec![
            (38, (15, 220), (200, 1200), 10, 14),
            (42, (20, 350), (300, 1800), 10, 14),
            (32, (12, 160), (150, 900), 9, 12),
        ]
    };

    let n_trials = if intensive { profiles.len() * 3 } else { profiles.len() };
    let max_k = if nt <= 6 {
        (nt * 3 + 10).min(28)
    } else if nt <= 14 {
        (nt * 2 + 16).min(38)
    } else {
        46
    };

    let mut best_prog: Option<Program> = None;
    let mut best_len = incumbent_len;
    let mut top_banks: Vec<(usize, Vec<u64>, Vec<Inst>)> = Vec::new();

    for t in 0..n_trials {
        let (rk, mr, hr, nsm, nmd) = profiles[t % profiles.len()];
        let k = rk.min(max_k).max(p.starting_values.len() + 6);
        let bank = build_multiscale_bank(
            &p.starting_values,
            p.value_limit,
            k,
            mr,
            hr,
            nsm,
            nmd,
            seed.wrapping_add((t as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15)),
            true,
        );
        let beam = if intensive { 28 } else { 18 };
        if let Some(prog) = solve_with_bank(p, &bank, beam, true, best_len) {
            let plen = prog.len();
            if plen < best_len {
                best_len = plen;
                best_prog = Some(prog);
            }
            if top_banks.len() < 2 || plen < top_banks.last().unwrap().0 {
                top_banks.push((plen, bank.vals, bank.init_prog));
                top_banks.sort_by_key(|x| x.0);
                top_banks.truncate(2);
            }
        }
    }

    let mut rng = Rng(seed ^ 0xCAFEBABE12345678);
    for (_, bvals, bprog) in top_banks {
        let db = Bank::from_vals(bvals.clone(), bprog.clone(), p.value_limit, true);
        if let Some(prog) = solve_with_bank(p, &db, if intensive { 64 } else { 40 }, true, best_len) {
            if prog.len() < best_len {
                best_len = prog.len();
                best_prog = Some(prog);
            }
        }
        if intensive && bvals.len() >= 20 {
            let mut cur_vals = bvals;
            let mut cur_prog = bprog;
            let mut cur_best = best_len;
            let ns = p.starting_values.len();
            for _ in 0..10 {
                let k = cur_vals.len();
                let mut used = vec![false; k];
                for &Inst(_, a, b, _) in &cur_prog {
                    used[a as usize] = true;
                    used[b as usize] = true;
                }
                let leaves: Vec<usize> = (ns..k).filter(|&i| !used[i]).collect();
                if leaves.is_empty() {
                    break;
                }
                let slot = leaves[rng.gen_range(leaves.len())];
                let op_idx = slot - ns;
                for _ in 0..24 {
                    let a = rng.gen_range(slot);
                    let b = rng.gen_range(slot);
                    let op = match rng.gen_range(4) {
                        0 => Op::Add,
                        1 => Op::Sub,
                        2 => Op::Mul,
                        _ => Op::Div,
                    };
                    if let Some(nv) = evaluate(op, cur_vals[a], cur_vals[b], p.value_limit) {
                        if !cur_vals.contains(&nv) && (30..=20000).contains(&nv) {
                            let mut cv = cur_vals.clone();
                            let mut cp = cur_prog.clone();
                            cv[slot] = nv;
                            cp[op_idx] = Inst(op, a as u8, b as u8, slot as u8);
                            let cb = Bank::from_vals(cv.clone(), cp.clone(), p.value_limit, true);
                            if let Some(prog) = solve_with_bank(p, &cb, 32, true, cur_best) {
                                if prog.len() < cur_best {
                                    cur_best = prog.len();
                                    cur_vals = cv;
                                    cur_prog = cp;
                                    if prog.len() < best_len {
                                        best_len = prog.len();
                                        best_prog = Some(prog);
                                    }
                                }
                            }
                            break;
                        }
                    }
                }
            }
        }
    }
    best_prog
}

// ============================================================================
// WEAPON 2: SHARED MIXED-RADIX BALANCED-DIGIT PREFIX-TRIE + RECIPROCAL SCALING
// ============================================================================

fn balanced_mixed_expand(mut t: u64, radices: &[u64], limit: u64) -> Vec<(i64, u64)> {
    let mut digits = Vec::with_capacity(12);
    let mut idx = 0usize;
    let last_r = *radices.last().unwrap_or(&64);
    while t > 0 {
        let b = *radices.get(idx).unwrap_or(&last_r);
        if t <= b / 2 {
            digits.push((t as i64, b));
            break;
        }
        let (q, r) = signed_divrem(t, b);
        if r < 0 && t + (-r) as u64 > limit {
            digits.push(((t % b) as i64, b));
            t /= b;
        } else {
            digits.push((r, b));
            t = q;
        }
        idx += 1;
    }
    digits.reverse();
    digits
}

fn solve_mixed_radix_trie(p: &Puzzle, incumbent_len: usize) -> Option<Program> {
    if p.targets.is_empty() {
        return Some(vec![]);
    }
    let mut schedules: Vec<Vec<u64>> = vec![
        vec![64], vec![128], vec![256], vec![512], vec![1024], vec![2048], vec![4096], vec![8192],
        vec![100], vec![216], vec![360], vec![625], vec![729], vec![1000], vec![1296], vec![1728],
        vec![2500], vec![3600], vec![10000],
        vec![512, 512, 256], vec![1024, 1024, 512], vec![4096, 1024, 256], vec![4096, 4096, 512],
        vec![256, 256, 128, 64], vec![2048, 2048, 256],
    ];
    for &s in &p.starting_values {
        if (16..=8192).contains(&s) {
            schedules.push(vec![s]);
            if s <= 128 {
                schedules.push(vec![s * s]);
            }
        }
    }
    let mut g_all = 0u64;
    for &t in &p.targets {
        g_all = gcd(g_all, t);
    }
    if (16..=16384).contains(&g_all) {
        schedules.push(vec![g_all, 1024]);
        schedules.push(vec![g_all, 4096]);
    }

    let mut best_prog: Option<Program> = None;
    let mut best_len = incumbent_len;

    for rads in &schedules {
        if rads.iter().any(|&r| r < 4 || r > p.value_limit) {
            continue;
        }
        for use_recip in [false, true] {
            let mut dag = Dag::new(p);
            if dag.one().is_none() {
                continue;
            }
            let mut ok = true;
            for &r in rads {
                if build_small_in_dag(&mut dag, r).is_none() {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            let mut expansions: Vec<(u64, u64, Vec<(i64, u64)>)> = Vec::with_capacity(p.targets.len());
            let mut digit_freq: BTreeMap<u64, usize> = BTreeMap::new();
            for &t in &p.targets {
                let mut best_exp = balanced_mixed_expand(t, rads, p.value_limit);
                let mut best_m = 1u64;
                let score_exp = |exp: &[(i64, u64)], m: u64| -> usize {
                    let nz = exp.iter().filter(|&&(d, _)| d != 0).count();
                    let big = exp.iter().filter(|&&(d, _)| d.unsigned_abs() > 32).count();
                    nz * 2 + big + if m > 1 { 2 } else { 0 }
                };
                let mut best_sc = score_exp(&best_exp, 1);
                if use_recip {
                    for m in [2u64, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 16] {
                        if t > p.value_limit / m {
                            break;
                        }
                        let cand = balanced_mixed_expand(t * m, rads, p.value_limit);
                        let sc = score_exp(&cand, m);
                        if sc + 1 < best_sc {
                            best_sc = sc;
                            best_m = m;
                            best_exp = cand;
                        }
                    }
                }
                for &(d, _) in &best_exp {
                    let ad = d.unsigned_abs();
                    if ad > 0 {
                        *digit_freq.entry(ad).or_default() += 1;
                    }
                }
                expansions.push((t, best_m, best_exp));
            }

            let max_d = digit_freq.keys().copied().max().unwrap_or(0);
            if (40..=8192).contains(&max_d) && digit_freq.len() >= 18 {
                let s = (max_d / 2).isqrt().clamp(4, 16);
                let step = 2 * s + 1;
                for v in 1..=s {
                    let _ = build_small_in_dag(&mut dag, v);
                }
                let _ = build_small_in_dag(&mut dag, step);
                let mut mult_hits: HashMap<u64, usize> = HashMap::new();
                for &d in digit_freq.keys() {
                    if d > s {
                        let (q, _) = signed_divrem(d, step);
                        if q >= 1 {
                            *mult_hits.entry(q * step).or_default() += 1;
                        }
                    }
                }
                let mut mults: Vec<u64> = mult_hits.into_iter().filter(|&(_, c)| c >= 2).map(|(m, _)| m).collect();
                mults.sort_unstable();
                for m in mults.into_iter().take(24) {
                    if m <= p.value_limit {
                        let _ = build_small_in_dag(&mut dag, m);
                    }
                }
            }

            for &d in digit_freq.keys() {
                if build_small_in_dag(&mut dag, d).is_none() {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }

            expansions.sort_by(|a, b| a.2.cmp(&b.2));
            for (orig_t, m, exp) in &expansions {
                if dag.has(*orig_t) {
                    continue;
                }
                if exp.is_empty() {
                    ok = false;
                    break;
                }
                let mut acc = exp[0].0.unsigned_abs();
                if !dag.has(acc) {
                    ok = false;
                    break;
                }
                for &(d, r) in &exp[1..] {
                    if let Some(prod) = dag.push(Expr(Op::Mul, acc, r)) {
                        acc = prod;
                    } else {
                        ok = false;
                        break;
                    }
                    if d > 0 {
                        if let Some(nx) = dag.push(Expr(Op::Add, acc, d as u64)) {
                            acc = nx;
                        } else {
                            ok = false;
                            break;
                        }
                    } else if d < 0 {
                        if let Some(nx) = dag.push(Expr(Op::Sub, acc, (-d) as u64)) {
                            acc = nx;
                        } else {
                            ok = false;
                            break;
                        }
                    }
                }
                if !ok {
                    break;
                }
                if *m > 1 {
                    if build_small_in_dag(&mut dag, *m).is_none() || dag.push(Expr(Op::Div, acc, *m)) != Some(*orig_t) {
                        ok = false;
                        break;
                    }
                } else if acc != *orig_t {
                    ok = false;
                    break;
                }
            }

            if ok {
                if let Some(live) = dag.live_op_count() {
                    if live < best_len {
                        if let Some(prog) = dag.schedule() {
                            if prog.len() < best_len {
                                best_len = prog.len();
                                best_prog = Some(prog);
                            }
                        }
                    }
                }
            }
        }
    }
    best_prog
}

// ============================================================================
// WEAPON 3: PLANTED-DAG HIDDEN-BASIS ARCHEOLOGY + TARGET-PINNED CLOSURE + HYBRID PHASE-2
// ============================================================================

/// Mine hidden approximate common divisors (roots, CF convergents, exact GCDs, cascading quotients).
fn mine_hidden_basis(p: &Puzzle) -> Vec<u64> {
    let ts = &p.targets;
    let n = ts.len();
    if n < 2 {
        return vec![];
    }
    let mut cands: HashSet<u64> = HashSet::with_capacity(512);

    // 1. Roots & scaled roots
    for &t in ts {
        if t < 1000 {
            continue;
        }
        let s = t.isqrt();
        for d in -2i64..=2 {
            let v = (s as i64 + d) as u64;
            if v > 32 && v <= p.value_limit {
                cands.insert(v);
            }
        }
        for k in 2..=32u64 {
            let sk = (t / k).isqrt();
            if sk > 32 {
                cands.insert(sk);
                cands.insert(sk + 1);
            }
        }
    }

    // 2. Pairwise exact GCDs & CF convergents
    for i in 0..n {
        let ti = ts[i];
        if ti < 1000 {
            continue;
        }
        for j in (i + 1)..n {
            let tj = ts[j];
            let g = gcd(ti, tj);
            if g > 32 {
                cands.insert(g);
            }
            for (num, den) in cf_convergents(tj, ti, 100_000) {
                if den >= 1 && num >= 1 {
                    let d1 = (ti + den / 2) / den;
                    let d2 = (tj + num / 2) / num;
                    if d1 > 100 && d1.abs_diff(d2) <= 2 {
                        cands.insert(d1);
                    }
                }
            }
        }
    }

    // 3. Cascading quotient rounds (discovers B from A*B +- r once A is found!)
    let mut winners: Vec<(usize, u64)> = Vec::new();
    for _round in 0..3 {
        let mut scored: Vec<(usize, u64, Vec<u64>)> = Vec::new();
        for &d in &cands {
            if d < 100 || d > p.value_limit {
                continue;
            }
            let max_err = 5000u64.min(d / 100).max(50);
            let mut hits = 0usize;
            let mut quots = Vec::new();
            for &t in ts {
                if t < d / 2 {
                    continue;
                }
                let (q, r) = signed_divrem(t, d);
                if q >= 1 && r.unsigned_abs() <= max_err {
                    hits += 1;
                    if q > 100 && q <= p.value_limit {
                        quots.push(q);
                    }
                }
            }
            if hits >= 2 {
                scored.push((hits, d, quots));
            }
        }
        scored.sort_by(|a, b| b.0.cmp(&a.0).then(b.1.cmp(&a.1)));
        let mut added = false;
        winners.clear();
        for (hits, d, quots) in scored.into_iter().take(40) {
            if !winners.iter().any(|&(_, kd)| kd.abs_diff(d) <= 2 || d % kd == 0 || kd % d == 0) {
                winners.push((hits, d));
                for q in quots {
                    if cands.insert(q) {
                        added = true;
                    }
                    for k in [2u64, 3, 4, 5, 6, 7, 8, 10, 12, 14, 15, 16] {
                        if q % k == 0 && q / k > 100 {
                            if cands.insert(q / k) {
                                added = true;
                            }
                        }
                    }
                }
            }
        }
        if !added {
            break;
        }
    }

    // Keep top basis nodes that are NOT already targets and explain >= 2 targets strongly!
    let tset: HashSet<u64> = ts.iter().copied().collect();
    let mut out = Vec::new();
    for (hits, d) in winners {
        if hits >= 3 && !tset.contains(&d) && d <= 1_000_000_000_000 {
            out.push(d);
            if out.len() >= 10 {
                break;
            }
        }
    }
    out
}

#[derive(Clone)]
enum PlantedRecipe {
    OneOp(Expr),
    TwoOp(Expr, Expr),
    Affine { base: u64, mul: u64, div: u64, diff: u64, sub: bool }, // t = (base * mul +- diff) / div
    ProdOffset { a: u64, b: u64, scale: u64, diff: u64, sub: bool }, // t = a * b * scale +- diff
    SquareOffset { s: u64, diff: u64, sub: bool },
    DivOffset { d: u64, q: u64, diff: u64, sub: bool }, // t = q * d +- diff
}

fn est_small_cost(v: u64, has_fn: &impl Fn(u64) -> bool) -> usize {
    if v == 0 || has_fn(v) {
        0
    } else if v <= 32 {
        1
    } else if v <= 2048 {
        2
    } else {
        (bits(v) as usize / 5) + 1
    }
}

/// Find cheapest exact algebraic step to synthesize `t` from ALL currently computed DAG values `vals`!
fn best_planted_recipe(
    t: u64,
    dag: &Dag<'_>,
    vals: &[u64],
    s1_map: &FastU64Map<(u8, u32, u32)>,
) -> Option<(usize, PlantedRecipe)> {
    let lim = dag.p.value_limit;
    if let Some(e) = direct_1op(dag, t) {
        return Some((1, PlantedRecipe::OneOp(e)));
    }

    // Check exact 2-op closure against s1_map (1-op values from current DAG!)
    for &k in vals.iter().rev() {
        let checks: [(Option<u64>, Op, bool); 6] = [
            (t.checked_sub(k).filter(|&x| x > 0), Op::Add, false),
            ((t + k <= lim).then_some(t + k), Op::Sub, false),
            (k.checked_sub(t).filter(|&x| x > 0), Op::Sub, true),
            ((k > 1 && t % k == 0).then_some(t / k), Op::Mul, false),
            ((k > 1 && t <= lim / k).then_some(t * k), Op::Div, false),
            ((k >= t && k % t == 0).then_some(k / t), Op::Div, true),
        ];
        for (cand, op, rev) in checks {
            if let Some(x) = cand {
                if let Some((op1_b, i1, i2)) = s1_map.get(x) {
                    let op1 = match op1_b {
                        0 => Op::Add,
                        1 => Op::Sub,
                        2 => Op::Mul,
                        _ => Op::Div,
                    };
                    let e1 = Expr(op1, vals[i1 as usize], vals[i2 as usize]);
                    let e2 = if rev { Expr(op, k, x) } else { Expr(op, x, k) };
                    return Some((2, PlantedRecipe::TwoOp(e1, e2)));
                }
            }
        }
    }

    let has = |x: u64| dag.has(x);
    let mut best: Option<(usize, PlantedRecipe)> = None;
    let mut consider = |cost: usize, rec: PlantedRecipe| {
        if best.as_ref().is_none_or(|b| cost < b.0) {
            best = Some((cost, rec));
        }
    };

    // Check near-square: t = s^2 +- diff
    if t >= 100 {
        let s = t.isqrt();
        for cand_s in [s, s + 1] {
            let Some(sq) = cand_s.checked_mul(cand_s) else { continue; };
            if sq > lim {
                continue;
            }
            let diff = sq.abs_diff(t);
            if diff <= 10_000 || (cand_s > 1000 && diff < cand_s / 5) {
                let c = 1 + est_small_cost(cand_s, &has) + if diff == 0 { 0 } else { 1 + est_small_cost(diff, &has) };
                consider(c, PlantedRecipe::SquareOffset { s: cand_s, diff, sub: t < sq });
            }
        }
    }

    // Check existing big values x >= 64 for:
    //   a) direct difference t = x +- diff
    //   b) rational affine t = (x * m +- diff) / n
    //   c) general quotient t = q * x +- diff
    //   d) product of two big existing values x * y * scale +- diff!
    let big_vals: Vec<u64> = vals.iter().copied().filter(|&v| v >= 64).collect();

    for &x in &big_vals {
        // Direct diff
        let d0 = t.abs_diff(x);
        if d0 > 0 && bits(d0) + 4 < bits(t) {
            let c = 1 + est_small_cost(d0, &has);
            consider(
                c,
                PlantedRecipe::Affine {
                    base: x,
                    mul: 1,
                    div: 1,
                    diff: d0,
                    sub: t < x,
                },
            );
        }

        // General quotient t = q * x +- r (for x < t)
        if x < t && x >= 100 {
            let (q, r) = signed_divrem(t, x);
            let ar = r.unsigned_abs();
            if q >= 2 && !(r < 0 && t + ar > lim) {
                if ar <= 20_000 || bits(ar) + 6 < bits(x) {
                    let c = 1
                        + est_small_cost(q, &has)
                        + if ar == 0 { 0 } else { 1 + est_small_cost(ar, &has) };
                    consider(c, PlantedRecipe::DivOffset { d: x, q, diff: ar, sub: r < 0 });
                }
            }
        }

        // Rational affine t = (x * m +- diff) / n for small n in 1..=16!
        for n in 1..=16u64 {
            let Some(nt) = t.checked_mul(n) else { break; };
            if nt > lim {
                break;
            }
            let (m, r) = signed_divrem(nt, x);
            if m == 0 || m > 64 || (n > 1 && gcd(m, n) > 1) {
                continue;
            }
            let Some(prod) = x.checked_mul(m) else { continue; };
            if prod > lim {
                continue;
            }
            let ar = r.unsigned_abs();
            if ar > 50_000 && bits(ar) + 8 >= bits(nt) {
                continue;
            }
            let c = (if m == 1 { 0 } else { 1 + est_small_cost(m, &has) })
                + (if ar == 0 { 0 } else { 1 + est_small_cost(ar, &has) })
                + (if n == 1 { 0 } else { 1 + est_small_cost(n, &has) });
            consider(
                c,
                PlantedRecipe::Affine {
                    base: x,
                    mul: m,
                    div: n,
                    diff: ar,
                    sub: nt < prod,
                },
            );
        }
    }

    // Check products of pairs of big existing values x * y * k +- diff!
    if big_vals.len() <= 96 {
        for i in 0..big_vals.len() {
            let x = big_vals[i];
            for j in i..big_vals.len() {
                let y = big_vals[j];
                let Some(xy) = x.checked_mul(y) else { continue; };
                if xy > lim || xy == 0 {
                    continue;
                }
                if xy <= t * 2 && t <= xy * 32 {
                    let (scale, r) = signed_divrem(t, xy);
                    let ar = r.unsigned_abs();
                    if (1..=32).contains(&scale) && !(r < 0 && t + ar > lim) {
                        if ar <= 20_000 || (xy > 10_000 && ar < xy / 500) {
                            let c = 1
                                + (if scale == 1 { 0 } else { 1 + est_small_cost(scale, &has) })
                                + (if ar == 0 { 0 } else { 1 + est_small_cost(ar, &has) });
                            consider(
                                c,
                                PlantedRecipe::ProdOffset {
                                    a: x,
                                    b: y,
                                    scale,
                                    diff: ar,
                                    sub: r < 0,
                                },
                            );
                        }
                    }
                }
            }
        }
    }

    best
}

fn emit_planted_recipe(dag: &mut Dag<'_>, t: u64, rec: &PlantedRecipe) -> Option<u64> {
    match *rec {
        PlantedRecipe::OneOp(e) => dag.push(e),
        PlantedRecipe::TwoOp(e1, e2) => {
            dag.push(e1)?;
            dag.push(e2)
        }
        PlantedRecipe::SquareOffset { s, diff, sub } => {
            build_small_in_dag(dag, s)?;
            let sq = dag.push(Expr(Op::Mul, s, s))?;
            if diff == 0 {
                return Some(sq);
            }
            build_small_in_dag(dag, diff)?;
            dag.push(Expr(if sub { Op::Sub } else { Op::Add }, sq, diff))
        }
        PlantedRecipe::DivOffset { d, q, diff, sub } => {
            build_small_in_dag(dag, q)?;
            let prod = dag.push(Expr(Op::Mul, q, d))?;
            if diff == 0 {
                return Some(prod);
            }
            build_small_in_dag(dag, diff)?;
            dag.push(Expr(if sub { Op::Sub } else { Op::Add }, prod, diff))
        }
        PlantedRecipe::Affine { base, mul, div, diff, sub } => {
            let mut cur = if mul == 1 {
                base
            } else {
                build_small_in_dag(dag, mul)?;
                dag.push(Expr(Op::Mul, base, mul))?
            };
            if diff > 0 {
                build_small_in_dag(dag, diff)?;
                cur = dag.push(Expr(if sub { Op::Sub } else { Op::Add }, cur, diff))?;
            }
            if div > 1 {
                build_small_in_dag(dag, div)?;
                cur = dag.push(Expr(Op::Div, cur, div))?;
            }
            (cur == t).then_some(cur)
        }
        PlantedRecipe::ProdOffset { a, b, scale, diff, sub } => {
            let mut cur = dag.push(Expr(Op::Mul, a, b))?;
            if scale > 1 {
                build_small_in_dag(dag, scale)?;
                cur = dag.push(Expr(Op::Mul, cur, scale))?;
            }
            if diff > 0 {
                build_small_in_dag(dag, diff)?;
                cur = dag.push(Expr(if sub { Op::Sub } else { Op::Add }, cur, diff))?;
            }
            (cur == t).then_some(cur)
        }
    }
}

/// Build a fast S1 map of 1-op values from current DAG values (capped to latest 96 values for speed).
fn build_dag_s1(vals: &[u64], limit: u64) -> FastU64Map<(u8, u32, u32)> {
    let start = vals.len().saturating_sub(96);
    let sub = &vals[start..];
    let m = sub.len();
    let mut map = FastU64Map::with_capacity(m * m * 2 + 32);
    for i in 0..m {
        let vi = sub[i];
        let gi = (start + i) as u32;
        for j in i..m {
            let vj = sub[j];
            let gj = (start + j) as u32;
            if let Some(v) = evaluate(Op::Add, vi, vj, limit) {
                map.insert_if_absent(v, (0, gi, gj));
            }
            if let Some(v) = evaluate(Op::Mul, vi, vj, limit) {
                map.insert_if_absent(v, (2, gi, gj));
            }
            if vi > vj {
                map.insert_if_absent(vi - vj, (1, gi, gj));
                if vi % vj == 0 {
                    map.insert_if_absent(vi / vj, (3, gi, gj));
                }
            } else if vj > vi {
                map.insert_if_absent(vj - vi, (1, gj, gi));
                if vj % vi == 0 {
                    map.insert_if_absent(vj / vi, (3, gj, gi));
                }
            }
        }
    }
    map
}

/// Weapon 3: Planted-DAG Archeology + Greedy Target Closure + Hybrid Phase-2 Split (for `mixed` puzzles!).
fn solve_planted_dag(p: &Puzzle, incumbent_len: usize, seed: u64) -> Option<Program> {
    if p.targets.is_empty() {
        return Some(vec![]);
    }
    let hidden_basis = mine_hidden_basis(p);

    let mut best_prog: Option<Program> = None;
    let mut best_len = incumbent_len;

    // Try 3 variants:
    //  v=0: With hidden basis + pure DAG closure
    //  v=1: With hidden basis + Hybrid Phase-2 Bank-MITM handoff for unexplained large targets!
    //  v=2: Without pre-seeding hidden basis (pure greedy target-to-target closure) + Hybrid Phase-2!
    for variant in 0..3 {
        if variant == 2 && hidden_basis.is_empty() {
            continue;
        }
        let mut dag = Dag::new(p);
        let _ = dag.one();

        // Helper: synthesize any integer `val` into `dag` using a fast live-DAG mini-bank (instead of dumb 18-op binary!)
        let build_smart = |dag: &mut Dag<'_>, target_v: u64| -> Option<u64> {
            if dag.has(target_v) {
                return Some(target_v);
            }
            if let Some(e) = direct_1op(dag, target_v) {
                return dag.push(e);
            }
            if target_v > 64 {
                let mut lvals: Vec<u64> = dag.values().collect();
                lvals.sort_unstable();
                lvals.dedup();
                if lvals.len() >= 4 {
                    // Pick up to 36 diverse small/med values currently in DAG as a free bank!
                    let mut bvals: Vec<u64> = lvals.iter().copied().take(20).collect();
                    for &v in lvals.iter().rev() {
                        if bvals.len() >= 36 {
                            break;
                        }
                        if !bvals.contains(&v) {
                            bvals.push(v);
                        }
                    }
                    let mb = Bank::from_vals(bvals.clone(), vec![], p.value_limit, target_v > 4096);
                    let cap = (bits(target_v) as usize / 4 + 2).clamp(3, 8);
                    if let Some(plan) = mb.solve_value(target_v, cap, 16) {
                        let s0 = bvals.len() as u8;
                        let s1_r = (bvals.len() + 1) as u8;
                        let mut tmp = Vec::with_capacity(plan.cost);
                        let r_out = mb.emit_plan(&plan, s0, s1_r, &mut tmp);
                        let mut r = [0u64; REGISTERS];
                        for (i, &v) in bvals.iter().enumerate() {
                            r[i] = v;
                        }
                        let mut ok_e = true;
                        for &Inst(op, a, b, c) in &tmp {
                            if let Some(v) = dag.push(Expr(op, r[a as usize], r[b as usize])) {
                                r[c as usize] = v;
                            } else {
                                ok_e = false;
                                break;
                            }
                        }
                        if ok_e && r[r_out as usize] == target_v {
                            return Some(target_v);
                        }
                    }
                }
            }
            build_small_in_dag(dag, target_v)
        };

        // Seed compact small helper backbone (1, 2, 3, 4, 5, 7, 8, 16, 64) when starting values are small
        for v in [2u64, 3, 5, 7, 11, 13, 64] {
            if v <= p.value_limit && !dag.has(v) {
                let _ = build_small_in_dag(&mut dag, v);
            }
        }

        // Seed hidden basis if variant 0 or 1
        if variant < 2 && !hidden_basis.is_empty() {
            let mut hb = hidden_basis.clone();
            hb.sort_unstable();
            for &h in &hb {
                let vals: Vec<u64> = dag.values().collect();
                let s1 = build_dag_s1(&vals, p.value_limit);
                if let Some((c, rec)) = best_planted_recipe(h, &dag, &vals, &s1) {
                    if c <= 4 {
                        let _ = emit_planted_recipe(&mut dag, h, &rec);
                        continue;
                    }
                }
                let _ = build_smart(&mut dag, h);
            }
        }

        let mut remaining: Vec<u64> = p.targets.iter().copied().filter(|&t| !dag.has(t)).collect();
        let mut deferred_indep: Vec<u64> = Vec::new();
        let hybrid = variant >= 1;

        while !remaining.is_empty() {
            // Close all 1-op reachable targets immediately!
            let mut progressed = true;
            while progressed {
                progressed = false;
                let mut next_rem = Vec::with_capacity(remaining.len());
                for &t in &remaining {
                    if dag.has(t) {
                        continue;
                    }
                    if let Some(e) = direct_1op(&dag, t) {
                        if dag.push(e).is_some() {
                            progressed = true;
                            continue;
                        }
                    }
                    next_rem.push(t);
                }
                remaining = next_rem;
            }
            if remaining.is_empty() {
                break;
            }

            let vals: Vec<u64> = dag.values().collect();
            let s1 = build_dag_s1(&vals, p.value_limit);

            let mut best_choice: Option<(usize, usize, PlantedRecipe)> = None;
            for (idx, &t) in remaining.iter().enumerate() {
                if let Some((c, rec)) = best_planted_recipe(t, &dag, &vals, &s1) {
                    if best_choice.as_ref().is_none_or(|b| c < b.0 || (c == b.0 && t < remaining[b.1])) {
                        best_choice = Some((c, idx, rec));
                    }
                }
            }

            // Threshold for hybrid Phase-2 split: if NO remaining target has a cheap planted relation (best_c >= 7)
            // and >= 4 targets remain, hand ALL remaining targets to a fresh 46-reg 3-Band Pyramid Bank-MITM!
            if hybrid && remaining.len() >= 4 {
                let best_c = best_choice.as_ref().map_or(99, |b| b.0);
                let max_rem_bits = remaining.iter().map(|&x| bits(x)).max().unwrap_or(0);
                if max_rem_bits >= 35 && best_c >= 7 {
                    deferred_indep = remaining;
                    break;
                }
            }

            if let Some((c, idx, rec)) = best_choice {
                let t = remaining[idx];
                let fallback_est = (bits(t) as usize / 4) + 2;
                if c <= fallback_est {
                    if emit_planted_recipe(&mut dag, t, &rec).is_some() {
                        remaining.swap_remove(idx);
                        continue;
                    }
                }
            }

            // Otherwise synthesize the smallest remaining target smartly!
            remaining.sort_unstable();
            let t = remaining.remove(0);
            if build_smart(&mut dag, t).is_none() {
                break;
            }
        }

        if deferred_indep.is_empty() {
            if let Some(prog) = dag.schedule() {
                if prog.len() < best_len && verify(p, &prog).is_ok() {
                    best_len = prog.len();
                    best_prog = Some(prog);
                }
            }
        } else {
            // HYBRID PHASE 1 + PHASE 2!!
            // Schedule Phase 1 covering only the already-solved targets!
            let solved_targets: Vec<u64> = p.targets.iter().copied().filter(|&t| dag.has(t)).collect();
            if solved_targets.is_empty() {
                continue;
            }
            let p1 = Puzzle {
                id: p.id.clone(),
                starting_values: p.starting_values.clone(),
                targets: solved_targets,
                value_limit: p.value_limit,
                family: None,
            };
            let mut dag1 = Dag::new(&p1);
            for (_, e) in dag.expressions() {
                let _ = dag1.push(e);
            }
            let Some(prog1) = dag1.schedule() else { continue; };

            // Simulate Phase 1 to know the EXACT live values sitting in the 48 registers!
            let mut regs = [0u64; REGISTERS];
            regs[..p.starting_values.len()].copy_from_slice(&p.starting_values);
            let mut ok_sim = true;
            for &Inst(op, a, b, c) in &prog1 {
                if let Some(v) = evaluate(op, regs[a as usize], regs[b as usize], p.value_limit) {
                    regs[c as usize] = v;
                } else {
                    ok_sim = false;
                    break;
                }
            }
            if !ok_sim {
                continue;
            }

            // Keep small useful values (<= 2000) ALREADY sitting in registers as FREE starting values for Phase 2!
            // Compact them into slots 0..m? No — keep their EXACT register indices OR better:
            // Build Phase 2 starting from the deduplicated non-zero register values <= 10000 (mapping register indices cleanly!).
            let mut keep_slots: Vec<(u8, u64)> = Vec::new();
            let mut seen_v: HashSet<u64> = HashSet::new();
            for r in 0..REGISTERS {
                let v = regs[r];
                if v > 0 && v <= 5000 && seen_v.insert(v) {
                    keep_slots.push((r as u8, v));
                }
            }
            if keep_slots.is_empty() {
                for r in 0..REGISTERS {
                    if regs[r] > 0 {
                        keep_slots.push((r as u8, regs[r]));
                        break;
                    }
                }
            }
            keep_slots.sort_by_key(|&(_, v)| v);
            keep_slots.truncate(16);

            // Build a Phase-2 sub-puzzle whose starting_values are the kept register values!
            let p2_starts: Vec<u64> = keep_slots.iter().map(|&(_, v)| v).collect();
            deferred_indep.sort_unstable();
            let p2 = Puzzle {
                id: p.id.clone(),
                starting_values: p2_starts,
                targets: deferred_indep.clone(),
                value_limit: p.value_limit,
                family: None,
            };
            let rem_budget = best_len.saturating_sub(prog1.len());
            if rem_budget <= p2.targets.len() {
                continue;
            }
            if let Some(prog2) = solve_bank_mitm(&p2, rem_budget, seed ^ 0xABCD1234, false) {
                // Remap registers of prog2: virtual reg `0..keep_slots.len()` -> `keep_slots[i].0`,
                // and virtual reg `keep_slots.len()..48` -> the remaining free physical registers!
                let mut used_phys = [false; REGISTERS];
                let mut v2p = [0u8; REGISTERS];
                for (vi, &(phys, _)) in keep_slots.iter().enumerate() {
                    v2p[vi] = phys;
                    used_phys[phys as usize] = true;
                }
                let mut next_vi = keep_slots.len();
                for phys in 0..REGISTERS {
                    if !used_phys[phys] && next_vi < REGISTERS {
                        v2p[next_vi] = phys as u8;
                        next_vi += 1;
                    }
                }
                let mut combined = prog1.clone();
                for &Inst(op, a, b, c) in &prog2 {
                    combined.push(Inst(op, v2p[a as usize], v2p[b as usize], v2p[c as usize]));
                }
                if combined.len() < best_len && verify(p, &combined).is_ok() {
                    best_len = combined.len();
                    best_prog = Some(combined);
                }
            }
        }
    }

    best_prog
}

// ============================================================================
// WEAPON 4: SMOOTH-NEARBY FACTORIZATION + FREQUENT-PAIR FACTOR MERGING POOL
// ============================================================================

fn solve_smooth_factoring(p: &Puzzle, incumbent_len: usize) -> Option<Program> {
    if p.targets.is_empty() {
        return Some(vec![]);
    }
    // Check if at least 40% of targets have a smooth-nearby integer within +-24!
    struct SmoothRep {
        target: u64,
        delta: i64, // target + delta = product(factors)
        factors: Vec<u64>, // expanded multiset of prime factors
        score: usize,
    }

    let mut reps: Vec<SmoothRep> = Vec::with_capacity(p.targets.len());
    let mut smooth_hits = 0usize;

    for &t in &p.targets {
        let mut best_rep: Option<SmoothRep> = None;
        for d in -24i64..=24 {
            if d < 0 && t <= (-d) as u64 {
                continue;
            }
            let cand = if d >= 0 { t + d as u64 } else { t - (-d) as u64 };
            if cand < 2 || cand > p.value_limit {
                continue;
            }
            let (small_f, rem) = trial_factor_small(cand);
            let full_f = if rem == 1 {
                small_f
            } else if rem <= 10_000_000_000 {
                let mut ff = small_f;
                let rf = factor_full(rem);
                ff.extend(rf);
                ff
            } else {
                continue;
            };
            let mut expanded = Vec::new();
            let mut cost_est = if d == 0 { 0 } else { 1 + (bits(d.unsigned_abs()) as usize / 4) };
            for (pr, e) in full_f {
                if pr > 1_000_000 {
                    cost_est += (bits(pr) as usize / 4) + 2;
                } else if pr > 1000 {
                    cost_est += 4;
                } else if pr > 32 {
                    cost_est += 2;
                } else {
                    cost_est += 1;
                }
                for _ in 0..e {
                    expanded.push(pr);
                }
            }
            cost_est += expanded.len();
            if best_rep.as_ref().is_none_or(|b| cost_est < b.score) {
                best_rep = Some(SmoothRep {
                    target: t,
                    delta: d,
                    factors: expanded,
                    score: cost_est,
                });
            }
        }
        if let Some(r) = best_rep {
            if r.factors.iter().all(|&f| f <= 1_000_000) {
                smooth_hits += 1;
            }
            reps.push(r);
        } else {
            reps.push(SmoothRep {
                target: t,
                delta: 0,
                factors: vec![t],
                score: 999,
            });
        }
    }

    if smooth_hits * 5 < p.targets.len() * 2 {
        return None; // Not a smooth/multiplicative puzzle
    }

    // Global Frequent-Pair Factor Merging!
    let mut dag = Dag::new(p);
    let _ = dag.one();
    let mut multisets: Vec<Vec<u64>> = reps.iter().map(|r| r.factors.clone()).collect();

    // First build all distinct base primes (sorted ascending)
    let mut distinct_primes: Vec<u64> = multisets.iter().flatten().copied().collect();
    distinct_primes.sort_unstable();
    distinct_primes.dedup();
    for pr in distinct_primes {
        if build_small_in_dag(&mut dag, pr).is_none() {
            return None;
        }
    }

    // Iteratively merge the most frequent pair (a, b) with count >= 2!
    loop {
        let mut pair_counts: HashMap<(u64, u64), usize> = HashMap::new();
        for ms in &multisets {
            if ms.len() < 2 {
                continue;
            }
            let mut local_seen: HashSet<(u64, u64)> = HashSet::new();
            for i in 0..ms.len() {
                for j in (i + 1)..ms.len() {
                    let (a, b) = if ms[i] <= ms[j] { (ms[i], ms[j]) } else { (ms[j], ms[i]) };
                    if a.checked_mul(b).is_some_and(|v| v <= p.value_limit) && local_seen.insert((a, b)) {
                        *pair_counts.entry((a, b)).or_default() += 1;
                    }
                }
            }
        }
        let best_pair = pair_counts
            .into_iter()
            .filter(|&(_, c)| c >= 2)
            .max_by_key(|&((a, b), c)| (c, a * b));
        let Some(((a, b), _)) = best_pair else {
            break;
        };
        let Some(prod) = dag.push(Expr(Op::Mul, a, b)) else {
            break;
        };
        for ms in &mut multisets {
            loop {
                let pos_a = ms.iter().position(|&x| x == a);
                let Some(ia) = pos_a else { break; };
                let pos_b = ms.iter().enumerate().position(|(idx, &x)| idx != ia && x == b);
                let Some(ib) = pos_b else { break; };
                let (hi, lo) = if ia > ib { (ia, ib) } else { (ib, ia) };
                ms.remove(hi);
                ms.remove(lo);
                ms.push(prod);
            }
        }
    }

    // Finish multiplying each target's remaining factors and apply -delta!
    for (idx, ms) in multisets.iter().enumerate() {
        let rep = &reps[idx];
        if dag.has(rep.target) {
            continue;
        }
        if ms.is_empty() {
            return None;
        }
        let mut sorted = ms.clone();
        sorted.sort_unstable();
        let mut acc = sorted[0];
        for &f in &sorted[1..] {
            acc = dag.push(Expr(Op::Mul, acc, f))?;
        }
        if rep.delta != 0 {
            let ad = rep.delta.unsigned_abs();
            build_small_in_dag(&mut dag, ad)?;
            // target + delta = acc  =>  target = acc - delta (if delta > 0) or acc + |delta| (if delta < 0)
            let op = if rep.delta > 0 { Op::Sub } else { Op::Add };
            acc = dag.push(Expr(op, acc, ad))?;
        }
        if acc != rep.target {
            return None;
        }
    }

    let prog = dag.schedule()?;
    if prog.len() < incumbent_len && verify(p, &prog).is_ok() {
        Some(prog)
    } else {
        None
    }
}

// ============================================================================
// WEAPON 5: EXACT TINY-PUZZLE BFS + SSA PEEPHOLE & TARGET-CONE RIP-AND-REPAIR LNS
// ============================================================================

/// Exact shortest-chain BFS for tiny puzzles (certifies global optimum!).
fn solve_tiny_exact(p: &Puzzle, incumbent_len: usize) -> Option<Program> {
    if p.targets.len() > 5 || p.value_limit > 256 || incumbent_len <= p.lower_bound() {
        return None;
    }
    let max_depth = (incumbent_len - 1).min(7);
    let mut init: Vec<u64> = p.starting_values.clone();
    init.sort_unstable();
    init.dedup();

    let mut q: VecDeque<(Vec<u64>, Vec<Expr>)> = VecDeque::new();
    let mut visited: HashSet<Vec<u64>> = HashSet::new();
    visited.insert(init.clone());
    q.push_back((init, vec![]));

    let mut expanded = 0usize;
    while let Some((state, exprs)) = q.pop_front() {
        let missing = p.targets.iter().filter(|t| state.binary_search(t).is_err()).count();
        if missing == 0 {
            let mut dag = Dag::new(p);
            for e in exprs {
                dag.push(e)?;
            }
            let prog = dag.schedule()?;
            if prog.len() < incumbent_len && verify(p, &prog).is_ok() {
                return Some(prog);
            }
            return None;
        }
        if exprs.len() + missing > max_depth {
            continue;
        }
        expanded += 1;
        if expanded > 25_000 {
            break;
        }
        let m = state.len();
        for i in 0..m {
            let a = state[i];
            for j in i..m {
                let b = state[j];
                let cands = [
                    (Op::Add, a, b),
                    (Op::Mul, a, b),
                    (Op::Sub, b, a),
                    (Op::Div, b, a),
                    (Op::Div, a, b),
                ];
                for (op, x, y) in cands {
                    let Some(v) = evaluate(op, x, y, p.value_limit) else {
                        continue;
                    };
                    if state.binary_search(&v).is_ok() {
                        continue;
                    }
                    let mut ns = state.clone();
                    let pos = ns.binary_search(&v).unwrap_err();
                    ns.insert(pos, v);
                    if visited.insert(ns.clone()) {
                        let mut ne = exprs.clone();
                        ne.push(Expr(op, x, y));
                        q.push_back((ns, ne));
                    }
                }
            }
        }
    }
    None
}

/// Supercharged Multi-Round SSA Peephole + Target-Cone Rip-and-Repair LNS with Live-DAG Bank-MITM!
fn lns_compact(p: &Puzzle, incumbent: &[Inst], seed: u64, rounds: usize) -> Program {
    let mut best = incumbent.to_vec();
    let lb = p.lower_bound();
    if best.len() <= lb {
        return best;
    }

    // Pass 0: Immediate DAG lift + Sethi-Ullman / Min-Live-Set re-scheduling (prunes dead code & CSEs!)
    if let Some(dag) = Dag::lift(p, &best) {
        if let Some(sched) = dag.schedule() {
            if sched.len() < best.len() && verify(p, &sched).is_ok() {
                best = sched;
            }
        }
    }

    let tset: HashSet<u64> = p.targets.iter().copied().collect();
    let mut rng = Rng(seed ^ 0xDEAD_BEEF_1234_5678);

    // Pass 1: Global Single-Node & Single-Use-Pair Algebraic Peephole Shortcut!
    for _pass in 0..2 {
        let Some(dag) = Dag::lift(p, &best) else { break; };
        let exprs = dag.expressions();
        if exprs.is_empty() {
            break;
        }
        // Count how many times each computed value is used
        let mut use_cnt: HashMap<u64, usize> = HashMap::new();
        for &(_, Expr(_, a, b)) in &exprs {
            *use_cnt.entry(a).or_default() += 1;
            *use_cnt.entry(b).or_default() += 1;
        }
        // Check if any non-target single-use node `u` feeding `v` can be bypassed by a direct 1-op for `v`!
        let mut improved = false;
        for idx in 0..exprs.len() {
            let (v, Expr(_, a, b)) = exprs[idx];
            let a_single = !tset.contains(&a) && use_cnt.get(&a).copied().unwrap_or(0) == 1 && !p.starting_values.contains(&a);
            let b_single = !tset.contains(&b) && use_cnt.get(&b).copied().unwrap_or(0) == 1 && !p.starting_values.contains(&b);
            if !a_single && !b_single {
                continue;
            }
            // Build prefix DAG up to `idx` excluding `a` (if a_single) or `b` (if b_single)
            let drop_val = if a_single { a } else { b };
            let mut nd = Dag::new(p);
            let mut ok = true;
            for &(val, e) in &exprs[..idx] {
                if val == drop_val {
                    continue;
                }
                if nd.push(e).is_none() {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            if let Some(shortcut) = direct_1op(&nd, v) {
                if nd.push(shortcut).is_some() {
                    for &(_, e) in &exprs[idx + 1..] {
                        if nd.push(e).is_none() {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        if let Some(prog) = nd.schedule() {
                            if prog.len() < best.len() && verify(p, &prog).is_ok() {
                                best = prog;
                                improved = true;
                                break;
                            }
                        }
                    }
                }
            }
        }
        if !improved {
            break;
        }
    }

    // Pass 2: Adaptive-Memory Hill-or-Jump Target-Cone Rip-and-Repair LNS!
    let mut current = best.clone();
    let mut rip_freq = vec![0usize; p.targets.len()];
    let mut stall_rounds = 0usize;

    for round in 0..rounds {
        if best.len() <= lb {
            break;
        }
        let Some(dag) = Dag::lift(p, &current) else {
            current = best.clone();
            continue;
        };
        if dag.expressions().len() <= lb {
            break;
        }

        let jump_mode = stall_rounds >= 10 && round + 4 < rounds;
        let pair_mode = (round % 3 == 2 || jump_mode) && p.targets.len() >= 4;

        let pick_target = |rip_freq: &[usize], rng: &mut Rng, exclude: usize| -> usize {
            let mut cand_best = 0usize;
            let mut best_sc = usize::MAX;
            for _ in 0..6 {
                let idx = rng.gen_range(p.targets.len());
                if idx == exclude {
                    continue;
                }
                let sc = rip_freq[idx] * 4 + rng.gen_range(3);
                if sc < best_sc {
                    best_sc = sc;
                    cand_best = idx;
                }
            }
            cand_best
        };

        let mut ripped_indices: Vec<usize> = Vec::with_capacity(2);
        let t1 = if round < p.targets.len() {
            round
        } else {
            pick_target(&rip_freq, &mut rng, usize::MAX)
        };
        if p.starting_values.contains(&p.targets[t1]) {
            continue;
        }
        ripped_indices.push(t1);
        rip_freq[t1] += 1;

        if pair_mode {
            let t2 = if t1 + 1 < p.targets.len() && rng.gen_range(2) == 0 {
                t1 + 1
            } else {
                pick_target(&rip_freq, &mut rng, t1)
            };
            if t2 != t1 && !p.starting_values.contains(&p.targets[t2]) {
                ripped_indices.push(t2);
                rip_freq[t2] += 1;
            }
        }

        let mut keep_other = vec![false; dag.len()];
        let mut stack = Vec::new();
        for (j, &ot) in p.targets.iter().enumerate() {
            if ripped_indices.contains(&j) {
                continue;
            }
            if let Some(&root) = dag.ids.get(&ot) {
                if !keep_other[root] {
                    keep_other[root] = true;
                    stack.push(root);
                }
            }
        }
        while let Some(u) = stack.pop() {
            if let Some((_, a, b)) = dag.nodes[u].deps {
                if !keep_other[a] {
                    keep_other[a] = true;
                    stack.push(a);
                }
                if !keep_other[b] {
                    keep_other[b] = true;
                    stack.push(b);
                }
            }
        }

        let mut cone_size = 0usize;
        for i in 0..dag.len() {
            if dag.nodes[i].deps.is_some() && !keep_other[i] {
                cone_size += 1;
            }
        }
        if cone_size <= ripped_indices.len() {
            continue;
        }

        let mut base_dag = Dag::new(p);
        let mut ok_base = true;
        for i in 0..dag.len() {
            if keep_other[i] {
                if let Some((op, a, b)) = dag.nodes[i].deps {
                    if base_dag.push(Expr(op, dag.nodes[a].val, dag.nodes[b].val)).is_none() {
                        ok_base = false;
                        break;
                    }
                }
            }
        }
        if !ok_base {
            continue;
        }

        let mut cand_dag = base_dag.clone();
        let mut repaired_all = true;
        let max_total_repair = if jump_mode { cone_size + 1 } else { cone_size - 1 };
        let mut used_budget = 0usize;

        let mut ripped_vals: Vec<u64> = ripped_indices.iter().map(|&idx| p.targets[idx]).collect();
        ripped_vals.sort_unstable();

        for (ri_pos, &rt) in ripped_vals.iter().enumerate() {
            if cand_dag.has(rt) {
                continue;
            }
            let rem_targets = ripped_vals.len() - ri_pos;
            let avail = max_total_repair.saturating_sub(used_budget + rem_targets - 1);
            if avail == 0 {
                repaired_all = false;
                break;
            }
            let live_vals: Vec<u64> = cand_dag.values().collect();
            let s1 = build_dag_s1(&live_vals, p.value_limit);

            let mut best_local: Option<(usize, Dag<'_>)> = None;
            if let Some((est_c, rec)) = best_planted_recipe(rt, &cand_dag, &live_vals, &s1) {
                if est_c <= avail + 1 {
                    let mut d_try = cand_dag.clone();
                    let before_n = d_try.len();
                    if emit_planted_recipe(&mut d_try, rt, &rec) == Some(rt) {
                        let added = d_try.len() - before_n;
                        if added <= avail {
                            best_local = Some((added, d_try));
                        }
                    }
                }
            }

            if best_local.as_ref().is_none_or(|x| x.0 > 1) && live_vals.len() >= 4 && avail >= 2 {
                let mut sorted_lv = live_vals.clone();
                sorted_lv.sort_unstable();
                sorted_lv.dedup();
                let mut bank_vals: Vec<u64> = sorted_lv.iter().copied().take(16).collect();
                let mut scored_lv: Vec<(u64, u64)> = sorted_lv
                    .iter()
                    .copied()
                    .filter(|v| !bank_vals.contains(v))
                    .map(|v| {
                        let sc = if rt % v == 0 {
                            0
                        } else if v <= 20_000 {
                            1000 + v
                        } else {
                            100_000 + (bits(rt.abs_diff(v)) as u64) * 100
                        };
                        (sc, v)
                    })
                    .collect();
                scored_lv.sort_unstable_by_key(|x| x.0);
                for (_, v) in scored_lv.into_iter().take(44usize.saturating_sub(bank_vals.len())) {
                    bank_vals.push(v);
                }
                let target_cap = best_local.as_ref().map_or(avail, |x| x.0 - 1).min(avail);
                if target_cap >= 1 {
                    let mini_bank = Bank::from_vals(bank_vals.clone(), vec![], p.value_limit, target_cap >= 4);
                    if let Some(plan) = mini_bank.solve_value(rt, target_cap, 18) {
                        if plan.cost <= target_cap {
                            let s0 = bank_vals.len() as u8;
                            let s1_r = (bank_vals.len() + 1) as u8;
                            let mut tmp_insts = Vec::with_capacity(plan.cost);
                            let r_out = mini_bank.emit_plan(&plan, s0, s1_r, &mut tmp_insts);
                            let mut r = [0u64; REGISTERS];
                            for (i, &v) in bank_vals.iter().enumerate() {
                                r[i] = v;
                            }
                            let mut d_try = cand_dag.clone();
                            let before_n = d_try.len();
                            let mut ok_emit = true;
                            for &Inst(op, a, b, c) in &tmp_insts {
                                if let Some(v) = d_try.push(Expr(op, r[a as usize], r[b as usize])) {
                                    r[c as usize] = v;
                                } else {
                                    ok_emit = false;
                                    break;
                                }
                            }
                            if ok_emit && r[r_out as usize] == rt {
                                let added = d_try.len() - before_n;
                                if best_local.as_ref().is_none_or(|x| added < x.0) {
                                    best_local = Some((added, d_try));
                                }
                            }
                        }
                    }
                }
            }

            if let Some((added, next_d)) = best_local {
                used_budget += added;
                cand_dag = next_d;
            } else {
                repaired_all = false;
                break;
            }
        }

        if repaired_all {
            if let Some(prog) = cand_dag.schedule() {
                if verify(p, &prog).is_ok() {
                    if prog.len() < best.len() {
                        best = prog.clone();
                        current = prog;
                        stall_rounds = 0;
                        continue;
                    } else if prog.len() < current.len() {
                        current = prog;
                        stall_rounds = 0;
                        continue;
                    } else if jump_mode && prog.len() <= best.len() + 2 {
                        current = prog;
                        stall_rounds = 0;
                        continue;
                    }
                }
            }
        }
        stall_rounds += 1;
        if stall_rounds > 16 {
            current = best.clone();
            stall_rounds = 0;
        }
    }

    best
}

/// WEAPON 6: Tail-Rip Phase-2 Re-Synthesizer (CRUSHES `mixed` puzzles in `planted_dag_wide`!)
/// Takes the incumbent program, identifies cheap planted-DAG targets vs expensive independent tail targets,
/// keeps Phase 1 for the cheap targets, FREES all dead Phase-1 registers (coverage survives overwrites!),
/// and re-synthesizes the expensive tail targets with a full 46-reg 3-Band Pyramid Bank-MITM!
fn tail_rip_phase2(p: &Puzzle, incumbent: &[Inst], seed: u64, intensive: bool) -> Option<Program> {
    if p.targets.len() < 10 {
        return None;
    }
    let dag = Dag::lift(p, incumbent)?;
    let n = p.targets.len();

    // Compute private dependency cone size of each target
    let mut cone_sizes = vec![0usize; n];
    for i in 0..n {
        if p.starting_values.contains(&p.targets[i]) {
            continue;
        }
        let mut keep_other = vec![false; dag.len()];
        let mut stack = Vec::new();
        for j in 0..n {
            if j == i { continue; }
            if let Some(&root) = dag.ids.get(&p.targets[j]) {
                if !keep_other[root] {
                    keep_other[root] = true;
                    stack.push(root);
                }
            }
        }
        while let Some(u) = stack.pop() {
            if let Some((_, a, b)) = dag.nodes[u].deps {
                if !keep_other[a] { keep_other[a] = true; stack.push(a); }
                if !keep_other[b] { keep_other[b] = true; stack.push(b); }
            }
        }
        let mut cs = 0usize;
        for u in 0..dag.len() {
            if dag.nodes[u].deps.is_some() && !keep_other[u] {
                cs += 1;
            }
        }
        cone_sizes[i] = cs;
    }

    let mut best_prog: Option<Program> = None;
    let mut best_len = incumbent.len();

    // Try thresholds separating planted-DAG prefix from expensive independent tail!
    for thresh in [6usize, 7, 8] {
        let mut cheap_targets = Vec::new();
        let mut exp_targets = Vec::new();
        for i in 0..n {
            if cone_sizes[i] >= thresh && bits(p.targets[i]) >= 34 {
                exp_targets.push(p.targets[i]);
            } else {
                cheap_targets.push(p.targets[i]);
            }
        }
        if cheap_targets.is_empty() || exp_targets.len() < 6 {
            continue;
        }
        // Build Phase-1 DAG covering ONLY cheap_targets
        let p1 = Puzzle {
            id: p.id.clone(),
            starting_values: p.starting_values.clone(),
            targets: cheap_targets,
            value_limit: p.value_limit,
            family: None,
        };
        let mut dag1 = Dag::new(&p1);
        for (_, e) in dag.expressions() {
            let _ = dag1.push(e);
        }
        let Some(prog1) = dag1.schedule() else { continue; };
        let saved_by_drop = best_len.saturating_sub(prog1.len());
        if saved_by_drop < exp_targets.len() * 6 + 20 {
            continue; // Not enough fat in the expensive tail to pay for a Phase-2 bank!
        }

        // Simulate prog1 to harvest FREE small constants already sitting in registers!
        let mut regs = [0u64; REGISTERS];
        regs[..p.starting_values.len()].copy_from_slice(&p.starting_values);
        let mut ok_sim = true;
        for &Inst(op, a, b, c) in &prog1 {
            if let Some(v) = evaluate(op, regs[a as usize], regs[b as usize], p.value_limit) {
                regs[c as usize] = v;
            } else {
                ok_sim = false;
                break;
            }
        }
        if !ok_sim {
            continue;
        }
        let mut keep_slots: Vec<(u8, u64)> = Vec::new();
        let mut seen_v: HashSet<u64> = HashSet::new();
        for r in 0..REGISTERS {
            let v = regs[r];
            if v > 0 && v <= 5000 && seen_v.insert(v) {
                keep_slots.push((r as u8, v));
            }
        }
        if keep_slots.is_empty() {
            for r in 0..REGISTERS {
                if regs[r] > 0 {
                    keep_slots.push((r as u8, regs[r]));
                    break;
                }
            }
        }
        keep_slots.sort_by_key(|&(_, v)| v);
        keep_slots.truncate(14);

        let p2_starts: Vec<u64> = keep_slots.iter().map(|&(_, v)| v).collect();
        exp_targets.sort_unstable();
        let p2 = Puzzle {
            id: p.id.clone(),
            starting_values: p2_starts,
            targets: exp_targets,
            value_limit: p.value_limit,
            family: None,
        };
        let rem_budget = best_len.saturating_sub(prog1.len());
        if let Some(prog2) = solve_bank_mitm(&p2, rem_budget, seed ^ (thresh as u64 * 0x9E37), intensive) {
            let mut used_phys = [false; REGISTERS];
            let mut v2p = [0u8; REGISTERS];
            for (vi, &(phys, _)) in keep_slots.iter().enumerate() {
                v2p[vi] = phys;
                used_phys[phys as usize] = true;
            }
            let mut next_vi = keep_slots.len();
            for phys in 0..REGISTERS {
                if !used_phys[phys] && next_vi < REGISTERS {
                    v2p[next_vi] = phys as u8;
                    next_vi += 1;
                }
            }
            let mut combined = prog1;
            for &Inst(op, a, b, c) in &prog2 {
                combined.push(Inst(op, v2p[a as usize], v2p[b as usize], v2p[c as usize]));
            }
            if combined.len() < best_len && verify(p, &combined).is_ok() {
                best_len = combined.len();
                best_prog = Some(combined);
            }
        }
    }
    best_prog
}

// ============================================================================
// PUZZLE FAMILY CLASSIFIER & PORTFOLIO ORCHESTRATOR
// ============================================================================

fn classify_puzzle(p: &Puzzle) -> &'static str {
    let mb = p.max_bits();
    let min_b = p.targets.iter().copied().min().map_or(0, bits);
    let spread = mb.saturating_sub(min_b);
    if mb <= 15 {
        "tiny_<=15b"
    } else if spread >= 15 {
        "planted_dag_wide"
    } else if spread >= 6 {
        "planted_dag_mid"
    } else if mb >= 53 {
        "indep_60b"
    } else if mb >= 43 {
        "indep_50b"
    } else if mb >= 33 {
        "indep_40b"
    } else {
        "med_narrow_<=32b"
    }
}

struct PuzzleOutcome {
    id: String,
    program: Program,
    winner: String,
    baseline_len: usize,
    final_len: usize,
    bits: u32,
    family: &'static str,
}

fn solve_puzzle(p: &Puzzle, warm: Program, warm_src: &str, intensive: bool) -> PuzzleOutcome {
    let base_len = warm.len();
    let mut best = warm;
    let mut winner = warm_src.to_string();
    let lb = p.lower_bound();
    let fam = classify_puzzle(p);
    let p_seed: u64 = p
        .id
        .bytes()
        .fold(0x1234_5678_9ABC_DEF0u64, |acc, b| acc.wrapping_mul(131).wrapping_add(b as u64));

    if best.len() > lb {
        // 1. Exact BFS for tiny puzzles
        if p.value_limit <= 256 && p.targets.len() <= 5 {
            if let Some(prog) = solve_tiny_exact(p, best.len()) {
                if prog.len() < best.len() && verify(p, &prog).is_ok() {
                    best = prog;
                    winner = "tiny_exact_bfs".to_string();
                }
            }
        }

        // 2. Planted-DAG Archeology + Target-Pinned Closure + Hybrid Phase-2 (crushes 742 DAG puzzles!)
        if best.len() > lb && (fam.starts_with("planted_dag") || fam == "med_narrow_<=32b") {
            if let Some(prog) = solve_planted_dag(p, best.len(), p_seed) {
                if prog.len() < best.len() && verify(p, &prog).is_ok() {
                    best = prog;
                    winner = "planted_dag_archeology".to_string();
                }
            }
        }

        // 3. Smooth-Nearby Factorization + Frequent-Pair Merging (crushes multiplicative puzzles!)
        if best.len() > lb && (fam.starts_with("planted_dag") || fam == "med_narrow_<=32b") {
            if let Some(prog) = solve_smooth_factoring(p, best.len()) {
                if prog.len() < best.len() && verify(p, &prog).is_ok() {
                    best = prog;
                    winner = "smooth_pair_merge".to_string();
                }
            }
        }

        // 4. Shared Mixed-Radix Balanced-Digit Prefix-Trie + Reciprocal Scaling
        if best.len() > lb {
            if let Some(prog) = solve_mixed_radix_trie(p, best.len()) {
                if prog.len() < best.len() && verify(p, &prog).is_ok() {
                    best = prog;
                    winner = "mixed_radix_trie".to_string();
                }
            }
        }

        // 5. Multi-Scale + 3-Band Pyramid Bank-MITM (with MulVAddSubS2 + MulS1AddSubS2!)
        if best.len() > lb {
            let run_intense = intensive && (fam.starts_with("indep_") || best.len() > p.targets.len() * 7);
            if let Some(prog) = solve_bank_mitm(p, best.len(), p_seed ^ 0x7777_8888, run_intense) {
                if prog.len() < best.len() && verify(p, &prog).is_ok() {
                    best = prog;
                    winner = "pyramid_bank_mitm".to_string();
                }
            }
        }

        // 6. Tail-Rip Phase-2 Re-Synthesizer (specifically targets `mixed` puzzles in `planted_dag_wide`!)
        if best.len() > lb && (fam == "planted_dag_wide" || fam == "planted_dag_mid") {
            if let Some(prog) = tail_rip_phase2(p, &best, p_seed ^ 0x3333_9999, intensive) {
                if prog.len() < best.len() && verify(p, &prog).is_ok() {
                    best = prog;
                    winner = "tail_rip_phase2_pyramid".to_string();
                }
            }
        }

        // 7. Multi-Round Adaptive-Memory Hill-or-Jump Target-Cone LNS on the winning program!
        if best.len() > lb {
            let lns_rounds = if intensive {
                (p.targets.len() * 2).max(24)
            } else {
                p.targets.len().max(16)
            };
            let compacted = lns_compact(p, &best, p_seed ^ 0x5555_AAAA, lns_rounds);
            if compacted.len() < best.len() && verify(p, &compacted).is_ok() {
                best = compacted;
                winner = format!("{winner}+lns_cone");
            }
        }
    }

    PuzzleOutcome {
        id: p.id.clone(),
        final_len: best.len(),
        program: best,
        winner,
        baseline_len: base_len,
        bits: p.max_bits(),
        family: fam,
    }
}

fn main() -> Result<()> {
    let t0 = Instant::now();
    let args: Vec<String> = std::env::args().collect();

    let mut input_path = PathBuf::from(r"D:\tri-model-blitz\03-santa-2026-elf-calc\data\official\puzzles.csv");
    let mut output_path = PathBuf::from(r"D:\tri-model-blitz\03-santa-2026-elf-calc\official_arena\neon_radix_cpsat\submission_neon_radix.csv");
    let mut receipt_path = PathBuf::from(r"D:\tri-model-blitz\03-santa-2026-elf-calc\official_arena\neon_radix_cpsat\results_neon_radix.json");
    let mut threads: usize = 8;
    let mut intensive = false;
    let mut diagnose = false;
    let mut filter_ids: Option<HashSet<String>> = None;
    let mut warm_paths: Vec<(String, PathBuf)> = vec![
        (
            "warm_fused_v1".into(),
            PathBuf::from(r"D:\tri-model-blitz\03-santa-2026-elf-calc\results\official\sub_official_fused_v1.csv"),
        ),
        (
            "warm_neon_g2".into(),
            PathBuf::from(r"D:\tri-model-blitz\03-santa-2026-elf-calc\results\official\sub_neon_g2_official.csv"),
        ),
        (
            "warm_p1_184315".into(),
            PathBuf::from(r"D:\tri-model-blitz\03-santa-2026-elf-calc\competitors\neon_gen2_mitm_lll\submission_official_1000_p1_184315.csv"),
        ),
        (
            "warm_p2_170626".into(),
            PathBuf::from(r"D:\tri-model-blitz\03-santa-2026-elf-calc\competitors\neon_gen2_mitm_lll\submission_official_1000_p2_170626.csv"),
        ),
    ];

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--input" => { i += 1; input_path = PathBuf::from(&args[i]); }
            "--output" => { i += 1; output_path = PathBuf::from(&args[i]); }
            "--receipt" => { i += 1; receipt_path = PathBuf::from(&args[i]); }
            "--threads" => { i += 1; threads = args[i].parse()?; }
            "--intensive" => { intensive = true; }
            "--diagnose" => { diagnose = true; }
            "--ids" => {
                i += 1;
                filter_ids = Some(args[i].split(',').map(|s| s.trim().to_string()).collect());
            }
            "--warm" => { i += 1; warm_paths.push((format!("warm_cli_{i}"), PathBuf::from(&args[i]))); }
            _ => {}
        }
        i += 1;
    }

    // Resume from own previous output if it exists!
    if output_path.exists() {
        warm_paths.push(("warm_prev_self".into(), output_path.clone()));
    }

    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build_global()
        .ok();

    println!("=== Santa 2026 Island B: neon_radix_cpsat ===");
    println!("Input:   {}", input_path.display());
    println!("Output:  {}", output_path.display());
    println!("Threads: {} | Intensive: {}", threads, intensive);

    let puzzles = read_puzzles(&input_path)?;
    let total_targets: usize = puzzles.iter().map(|p| p.targets.len()).sum();
    let total_lb: usize = puzzles.iter().map(|p| p.lower_bound()).sum();
    println!(
        "Loaded {} puzzles ({} targets, lower bound {}).",
        puzzles.len(),
        total_targets,
        total_lb
    );

    // Fuse all available warm-start submissions!
    let mut warm_best: HashMap<String, (Program, String)> = HashMap::new();
    for (name, path) in &warm_paths {
        if !path.exists() {
            println!("  [skip missing warm-start] {}", path.display());
            continue;
        }
        match read_submission(path, &puzzles) {
            Ok((sub, sc)) => {
                println!("  [verified warm-start] {:16} = {:7} ops ({})", name, sc, path.display());
                for (id, prog) in sub {
                    let take = warm_best
                        .get(&id)
                        .is_none_or(|(old, _)| prog.len() < old.len());
                    if take {
                        warm_best.insert(id, (prog, name.clone()));
                    }
                }
            }
            Err(e) => {
                println!("  [warn warm-start failed] {}: {e}", path.display());
            }
        }
    }

    let warm_total: usize = puzzles
        .iter()
        .map(|p| warm_best.get(&p.id).map_or(MAX_OPS, |(pr, _)| pr.len()))
        .sum();
    println!("Fused warm-start baseline: {} ops", warm_total);

    if diagnose {
        let mut rows: Vec<(usize, &Puzzle, Vec<usize>)> = Vec::new();
        for p in &puzzles {
            let Some((prog, _)) = warm_best.get(&p.id) else { continue; };
            let mut cones = vec![0usize; p.targets.len()];
            if let Some(dag) = Dag::lift(p, prog) {
                for i in 0..p.targets.len() {
                    if p.starting_values.contains(&p.targets[i]) { continue; }
                    let mut keep = vec![false; dag.len()];
                    let mut st = Vec::new();
                    for j in 0..p.targets.len() {
                        if j == i { continue; }
                        if let Some(&root) = dag.ids.get(&p.targets[j]) {
                            if !keep[root] { keep[root] = true; st.push(root); }
                        }
                    }
                    while let Some(u) = st.pop() {
                        if let Some((_, a, b)) = dag.nodes[u].deps {
                            if !keep[a] { keep[a] = true; st.push(a); }
                            if !keep[b] { keep[b] = true; st.push(b); }
                        }
                    }
                    cones[i] = (0..dag.len()).filter(|&u| dag.nodes[u].deps.is_some() && !keep[u]).count();
                }
            }
            rows.push((prog.len(), p, cones));
        }
        println!("\n=== SCORED 0001..0012 ===");
        for (len, p, cones) in rows.iter().take(12) {
            let min_b = p.targets.iter().copied().min().map_or(0, bits);
            let sum_c: usize = cones.iter().sum();
            println!("  {} [{:16}] len={:3} ({:.2}/t) bits={:2}..{:2} shared={:3} cones={:?}",
                p.id, classify_puzzle(p), len, *len as f64 / p.targets.len() as f64,
                min_b, p.max_bits(), len.saturating_sub(sum_c), cones);
        }
        println!("\n=== TOP 20 WORST planted_dag_wide ===");
        let mut wide: Vec<_> = rows.iter().filter(|(_, p, _)| classify_puzzle(p) == "planted_dag_wide").collect();
        wide.sort_by(|a, b| b.0.cmp(&a.0));
        for (len, p, cones) in wide.iter().take(20) {
            let min_b = p.targets.iter().copied().min().map_or(0, bits);
            let sum_c: usize = cones.iter().sum();
            let big_c = cones.iter().filter(|&&c| c >= 6).count();
            println!("  {} len={:3} ({:.2}/t) n={:2} bits={:2}..{:2} shared={:3} big6+={:2} cones={:?}",
                p.id, len, *len as f64 / p.targets.len() as f64, p.targets.len(),
                min_b, p.max_bits(), len.saturating_sub(sum_c), big_c, cones);
        }
        println!("\n=== HISTOGRAM OF planted_dag_wide OPS/TARGET ===");
        let mut b_cnt = [0usize; 6];
        let mut b_ops = [0usize; 6];
        for (len, p, _) in &wide {
            let r = *len as f64 / p.targets.len() as f64;
            let k = if r < 3.0 { 0 } else if r < 4.5 { 1 } else if r < 6.0 { 2 } else if r < 7.5 { 3 } else if r < 9.0 { 4 } else { 5 };
            b_cnt[k] += 1;
            b_ops[k] += *len;
        }
        let labels = ["<3.0", "3.0-4.5", "4.5-6.0", "6.0-7.5", "7.5-9.0", "9.0+"];
        for k in 0..6 {
            println!("  ops/tgt {:8}: {:3} puzzles, {:6} ops", labels[k], b_cnt[k], b_ops[k]);
        }
        println!("\n=== TOP 10 WORST indep_60b / indep_50b ===");
        let mut ind: Vec<_> = rows.iter().filter(|(_, p, _)| classify_puzzle(p) == "indep_60b").collect();
        ind.sort_by(|a, b| b.0.cmp(&a.0));
        for (len, p, cones) in ind.iter().take(10) {
            let sum_c: usize = cones.iter().sum();
            println!("  {} len={:3} ({:.2}/t) shared={:3} cones={:?}",
                p.id, len, *len as f64 / p.targets.len() as f64, len.saturating_sub(sum_c), cones);
        }
        return Ok(());
    }

    let done = AtomicUsize::new(0);
    let saved_total = AtomicUsize::new(0);
    let target_puzzles: Vec<&Puzzle> = if let Some(ref fset) = filter_ids {
        puzzles.iter().filter(|p| fset.contains(&p.id)).collect()
    } else {
        puzzles.iter().collect()
    };
    let n_puzzles = target_puzzles.len();

    let outcomes: Vec<PuzzleOutcome> = target_puzzles
        .par_iter()
        .map(|p| {
            let (w_prog, w_src) = warm_best
                .get(&p.id)
                .cloned()
                .unwrap_or_else(|| (vec![], "none".to_string()));
            let out = solve_puzzle(p, w_prog, &w_src, intensive);
            let d = done.fetch_add(1, Ordering::Relaxed) + 1;
            let sv = out.baseline_len.saturating_sub(out.final_len);
            let tot_sv = saved_total.fetch_add(sv, Ordering::Relaxed) + sv;
            if filter_ids.is_some() {
                println!(
                    "  {} [{:16}] {} -> {} ({:+}) winner={}",
                    out.id,
                    out.family,
                    out.baseline_len,
                    out.final_len,
                    out.final_len as i64 - out.baseline_len as i64,
                    out.winner
                );
                let _ = std::io::stdout().flush();
            } else if d % 25 == 0 || d == n_puzzles {
                println!(
                    "  [{:4}/{:4}] elapsed={:6.1}s | net saved so far: -{} ops (est total: {})",
                    d,
                    n_puzzles,
                    t0.elapsed().as_secs_f64(),
                    tot_sv,
                    warm_total.saturating_sub(tot_sv)
                );
                let _ = std::io::stdout().flush();
            }
            out
        })
        .collect();

    if filter_ids.is_some() {
        let tot_b: usize = outcomes.iter().map(|o| o.baseline_len).sum();
        let tot_f: usize = outcomes.iter().map(|o| o.final_len).sum();
        println!(
            "\n=== FILTERED BENCHMARK ({} puzzles, {:.1}s) ===\n  {} -> {} ({:+})",
            outcomes.len(),
            t0.elapsed().as_secs_f64(),
            tot_b,
            tot_f,
            tot_f as i64 - tot_b as i64
        );
        return Ok(());
    }

    let mut sub = Submission::new();
    let mut improved_cnt = 0usize;
    let mut winner_counts: BTreeMap<String, usize> = BTreeMap::new();
    let mut bit_stats: BTreeMap<String, (usize, usize, usize, usize)> = BTreeMap::new(); // (puz, tgts, base, final)
    let mut fam_stats: BTreeMap<String, (usize, usize, usize, usize)> = BTreeMap::new();

    for (p, o) in puzzles.iter().zip(outcomes.into_iter()) {
        if o.final_len < o.baseline_len {
            improved_cnt += 1;
        }
        *winner_counts.entry(o.winner.clone()).or_default() += 1;

        let bkey = match o.bits {
            0..=15 => "01-15",
            16..=20 => "16-20",
            21..=30 => "21-30",
            31..=40 => "31-40",
            41..=50 => "41-50",
            51..=55 => "51-55",
            _ => "56-60",
        }
        .to_string();
        let e = bit_stats.entry(bkey).or_default();
        e.0 += 1;
        e.1 += p.targets.len();
        e.2 += o.baseline_len;
        e.3 += o.final_len;

        let fe = fam_stats.entry(o.family.to_string()).or_default();
        fe.0 += 1;
        fe.1 += p.targets.len();
        fe.2 += o.baseline_len;
        fe.3 += o.final_len;

        sub.insert(o.id, o.program);
    }

    let verified_score = write_submission(&output_path, &puzzles, &sub)?;
    let sha = file_sha256(&output_path)?;
    let input_sha = file_sha256(&input_path)?;

    println!("\n=== FINAL SUMMARY ===");
    println!(
        "Verified Score: {} ops (baseline {}, delta {:+}) | Improved {}/{} puzzles | Time: {:.1}s",
        verified_score,
        warm_total,
        verified_score as i64 - warm_total as i64,
        improved_cnt,
        puzzles.len(),
        t0.elapsed().as_secs_f64()
    );
    println!("Submission SHA-256: {}", sha);

    println!("\nBit-width breakdown:");
    for (k, (np, nt, bo, fo)) in &bit_stats {
        println!(
            "  bits {}: {:4} puz, {:5} tgts | {:7} -> {:7} ({:+6}) | {:.2} ops/tgt",
            k, np, nt, bo, fo, *fo as i64 - *bo as i64, *fo as f64 / (*nt).max(1) as f64
        );
    }
    println!("\nFamily breakdown:");
    for (k, (np, nt, bo, fo)) in &fam_stats {
        println!(
            "  {:18}: {:4} puz, {:5} tgts | {:7} -> {:7} ({:+6}) | {:.2} ops/tgt",
            k, np, nt, bo, fo, *fo as i64 - *bo as i64, *fo as f64 / (*nt).max(1) as f64
        );
    }
    println!("\nWinning algorithms:");
    for (w, cnt) in &winner_counts {
        println!("  {:32}: {:4}", w, cnt);
    }

    // Write machine-readable JSON receipt
    let receipt = serde_json::json!({
        "solver": "neon_radix_cpsat",
        "verified_score": verified_score,
        "warm_start_score": warm_total,
        "delta_vs_warm": verified_score as i64 - warm_total as i64,
        "improved_puzzles": improved_cnt,
        "total_puzzles": puzzles.len(),
        "total_targets": total_targets,
        "theoretical_lower_bound": total_lb,
        "avg_ops_per_target": verified_score as f64 / total_targets as f64,
        "elapsed_seconds": t0.elapsed().as_secs_f64(),
        "input_sha256": input_sha,
        "submission_sha256": sha,
        "submission_path": output_path.display().to_string(),
        "bit_width_breakdown": bit_stats.iter().map(|(k, &(np, nt, bo, fo))| {
            (k.clone(), serde_json::json!({"puzzles": np, "targets": nt, "baseline_ops": bo, "final_ops": fo, "delta": fo as i64 - bo as i64}))
        }).collect::<BTreeMap<_, _>>(),
        "family_breakdown": fam_stats.iter().map(|(k, &(np, nt, bo, fo))| {
            (k.clone(), serde_json::json!({"puzzles": np, "targets": nt, "baseline_ops": bo, "final_ops": fo, "delta": fo as i64 - bo as i64}))
        }).collect::<BTreeMap<_, _>>(),
        "winning_algorithms": winner_counts,
    });
    std::fs::write(&receipt_path, serde_json::to_string_pretty(&receipt)?)?;
    println!("Receipt written: {}", receipt_path.display());

    let _ = Path::new(&output_path);
    Ok(())
}
