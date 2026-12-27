//! Ruin-and-recreate LNS over value-level programs with exact-search repair.
use crate::driver::regalloc;
use crate::search::*;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

pub fn to_values(start: &[u64], prog: &[[u8; 4]], lim: u64) -> Option<Vec<Ins>> {
    let mut reg = [0u64; 48];
    reg[..start.len()].copy_from_slice(start);
    let mut out = Vec::with_capacity(prog.len());
    for &[op, i, j, k] in prog {
        let a = reg[i as usize];
        let b = reg[j as usize];
        let r = apply(op, a, b, lim)?;
        reg[k as usize] = r;
        out.push(Ins { op, a, b, r });
    }
    Some(out)
}

/// Remove instructions that are not needed: unused results that are not the first
/// producer of a still-required target. `forced` values are provided externally
/// (they must not be removed if produced). Returns alive mask, or None if invalid.
pub fn prune(start: &[u64], tset: &HashSet<u64>, ins: &[Ins], alive: &mut [bool]) -> bool {
    let n = ins.len();
    loop {
        let mut latest: HashMap<u64, usize> = HashMap::with_capacity(n * 2);
        let mut used = vec![false; n];
        let sset: HashSet<u64> = start.iter().copied().collect();
        let mut first_prod: HashMap<u64, usize> = HashMap::new();
        for j in 0..n {
            if !alive[j] {
                continue;
            }
            for v in [ins[j].a, ins[j].b] {
                if let Some(&k) = latest.get(&v) {
                    used[k] = true;
                } else if !sset.contains(&v) {
                    return false;
                }
            }
            latest.insert(ins[j].r, j);
            if tset.contains(&ins[j].r) && !sset.contains(&ins[j].r) {
                first_prod.entry(ins[j].r).or_insert(j);
            }
        }
        let mut changed = false;
        for k in 0..n {
            if alive[k] && !used[k] {
                let needed = tset.contains(&ins[k].r) && first_prod.get(&ins[k].r) == Some(&k);
                if !needed {
                    alive[k] = false;
                    changed = true;
                }
            }
        }
        if !changed {
            return true;
        }
    }
}

fn bits(v: u64) -> u32 {
    64 - v.leading_zeros()
}

/// Relevance of big value v for building t (lower is better).
fn relevance(t: u64, v: u64) -> u32 {
    if v == 0 {
        return 999;
    }
    let mut best = 999u32;
    if v <= t {
        let q = t / v;
        for qq in [q, q + 1] {
            if qq == 0 || qq > (1 << 20) {
                continue;
            }
            let p = (qq as u128) * (v as u128);
            let r = if p >= t as u128 { p - t as u128 } else { t as u128 - p };
            let sc = bits(qq) + if r == 0 { 0 } else { 128 - (r as u128).leading_zeros() };
            best = best.min(sc);
        }
    } else {
        let d = v - t;
        best = best.min(bits(d) + 1);
        let q = v / t;
        if q >= 2 && q < (1 << 20) && v % t == 0 {
            best = best.min(bits(q));
        }
    }
    best
}

pub struct Lns<'a> {
    pub start: &'a [u64],
    pub targets: &'a [u64],
    pub tset: HashSet<u64>,
    pub lim: u64,
    pub fwd: Fwd,
    pub rng: u64,
    pub cap: usize,
    pub small_cap: usize,
    pub moves: u64,
    pub accepted: u64,
    pub beam_w: usize,
    pub worse_pct: u64,
}

impl<'a> Lns<'a> {
    pub fn new(start: &'a [u64], targets: &'a [u64], lim: u64, seed: u64) -> Self {
        Lns {
            start,
            targets,
            tset: targets.iter().copied().collect(),
            lim,
            fwd: Fwd::new(),
            rng: seed.wrapping_mul(0x9E3779B97F4A7C15) | 1,
            cap: 52,
            small_cap: 30,
            moves: 0,
            accepted: 0,
            beam_w: 48,
            worse_pct: 0,
        }
    }
    fn rand(&mut self) -> u64 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 7;
        self.rng ^= self.rng << 17;
        self.rng
    }

    /// Select a search pool among available values for building goals.
    fn select_pool(&mut self, avail: &[u64], goals: &[u64]) -> Vec<u64> {
        let mut small: Vec<u64> = avail.iter().copied().filter(|&v| v < (1 << 22)).collect();
        small.sort_unstable();
        small.dedup();
        let mut big: Vec<(u32, u64)> = avail
            .iter()
            .copied()
            .filter(|&v| v >= (1 << 22))
            .map(|v| (goals.iter().map(|&g| relevance(g, v)).min().unwrap_or(999), v))
            .collect();
        big.sort_unstable();
        big.dedup_by_key(|x| x.1);
        let mut pool: Vec<u64> = vec![];
        // keep starting values and smallest constants first
        for &v in &small {
            if pool.len() >= self.small_cap {
                break;
            }
            pool.push(v);
        }
        for &(_, v) in &big {
            if pool.len() >= self.cap {
                break;
            }
            pool.push(v);
        }
        // if room remains, add more small ones
        for &v in small.iter().skip(self.small_cap) {
            if pool.len() >= self.cap {
                break;
            }
            pool.push(v);
        }
        pool
    }

    /// Greedy exact repair of goals from pool. Returns instructions or None.
    fn repair(&mut self, pool0: &[u64], goals: &[u64], budget_len: usize) -> Option<Vec<Ins>> {
        let mut pool = pool0.to_vec();
        let mut remaining: Vec<u64> = goals.iter().copied().filter(|g| !pool.contains(g)).collect();
        let mut out: Vec<Ins> = vec![];
        while !remaining.is_empty() {
            if out.len() >= budget_len {
                return None;
            }
            self.fwd.build(&pool, self.lim, false);
            let mut chosen: Option<(u64, Vec<Ins>)> = None;
            for c in 0..=3 {
                let mut cands: Vec<(u64, Vec<Ins>)> = vec![];
                for &g in &remaining {
                    if let Some(pl) = self.fwd.search_at(g, c, false) {
                        cands.push((g, pl));
                    }
                }
                if !cands.is_empty() {
                    let minlen = cands.iter().map(|c| c.1.len()).min().unwrap();
                    cands.retain(|c| c.1.len() == minlen);
                    let i = (self.rand() % cands.len() as u64) as usize;
                    chosen = Some(cands.swap_remove(i));
                    break;
                }
            }
            if chosen.is_none() {
                // deep on one goal (the smallest)
                let g = *remaining.iter().min().unwrap();
                for c in 4..=5 {
                    if out.len() + c as usize > budget_len {
                        break;
                    }
                    if let Some(pl) = self.fwd.search_at(g, c, false) {
                        chosen = Some((g, pl));
                        break;
                    }
                }
                if chosen.is_none() && self.beam_w > 0 {
                    if let Some(pl) = self.fwd.beam_far(g, &pool, self.beam_w, true, 6.0) {
                        if out.len() + pl.len() <= budget_len {
                            chosen = Some((g, pl));
                        }
                    }
                }
            }
            let (_, plan) = chosen?;
            for ins in plan {
                if pool.contains(&ins.r) {
                    continue;
                }
                pool.push(ins.r);
                out.push(ins);
                remaining.retain(|&x| x != ins.r);
            }
        }
        Some(out)
    }

    /// One LNS move. Returns new program if accepted (len <= current).
    pub fn step(&mut self, ins: &[Ins]) -> Option<Vec<Ins>> {
        self.moves += 1;
        let n = ins.len();
        if n == 0 {
            return None;
        }
        let sset: HashSet<u64> = self.start.iter().copied().collect();
        // choose destroy set
        let mode = self.rand() % 10;
        let mut d: Vec<u64> = vec![];
        // users count per value (by latest def semantics approximated by value)
        let mut use_cnt: HashMap<u64, usize> = HashMap::new();
        for x in ins {
            *use_cnt.entry(x.a).or_insert(0) += 1;
            *use_cnt.entry(x.b).or_insert(0) += 1;
        }
        let leaf_targets: Vec<u64> = ins
            .iter()
            .map(|x| x.r)
            .filter(|r| self.tset.contains(r) && !sset.contains(r) && !use_cnt.contains_key(r))
            .collect();
        let mode = if mode == 9 && !leaf_targets.is_empty() { 100 + self.rand() % 2 } else { mode };
        if mode == 100 {
            // hub group: leaf targets most related to a random big value
            let bigs: Vec<u64> = ins.iter().map(|x| x.r).filter(|&v| v >= (1 << 24)).collect();
            if bigs.is_empty() {
                return None;
            }
            let hub = bigs[(self.rand() % bigs.len() as u64) as usize];
            let mut sc: Vec<(u32, u64)> = leaf_targets.iter().map(|&t| (relevance(t, hub), t)).collect();
            sc.sort_unstable();
            sc.dedup_by_key(|x| x.1);
            let w = 2 + (self.rand() % 4) as usize;
            for &(r, t) in sc.iter().take(w) {
                if r < 40 {
                    d.push(t);
                }
            }
            if d.is_empty() {
                return None;
            }
        } else if mode == 101 {
            // big random ruin
            let mut lt = leaf_targets.clone();
            lt.sort_unstable();
            lt.dedup();
            let w = (5 + (self.rand() % 4) as usize).min(lt.len());
            for _ in 0..w * 2 {
                if d.len() >= w {
                    break;
                }
                let v = lt[(self.rand() % lt.len() as u64) as usize];
                if !d.contains(&v) {
                    d.push(v);
                }
            }
        } else if mode < 5 {
            // single value (any non-start result), rebuilt before its first user
            let k = (self.rand() % n as u64) as usize;
            d.push(ins[k].r);
        } else if mode < 8 && !leaf_targets.is_empty() {
            let mut lt = leaf_targets.clone();
            lt.sort_unstable();
            lt.dedup();
            let i = (self.rand() % lt.len() as u64) as usize;
            let w = 2 + (self.rand() % 3) as usize;
            for j in i..(i + w).min(lt.len()) {
                d.push(lt[j]);
            }
        } else if !leaf_targets.is_empty() {
            let mut lt = leaf_targets.clone();
            lt.sort_unstable();
            lt.dedup();
            let w = 2 + (self.rand() % 3) as usize;
            for _ in 0..w {
                let v = lt[(self.rand() % lt.len() as u64) as usize];
                if !d.contains(&v) {
                    d.push(v);
                }
            }
        } else {
            return None;
        }
        if d.iter().any(|v| sset.contains(v)) {
            return None;
        }
        // remove all producers of d values
        let mut alive = vec![true; n];
        for k in 0..n {
            if d.contains(&ins[k].r) {
                alive[k] = false;
            }
        }
        // first user position of each d value among the (pruned) remainder
        // Values in d that are used: treat as externally provided at their first user.
        // To prune correctly, temporarily treat d values as start values.
        let mut ext_start: Vec<u64> = self.start.to_vec();
        ext_start.extend_from_slice(&d);
        let mut tset2 = self.tset.clone();
        for v in &d {
            tset2.remove(v);
        }
        if !prune(&ext_start, &tset2, ins, &mut alive) {
            return None;
        }
        let removed = alive.iter().filter(|&&a| !a).count();
        // insertion position: before first alive user of any d value
        let mut pos = n;
        for k in 0..n {
            if alive[k] && (d.contains(&ins[k].a) || d.contains(&ins[k].b)) {
                pos = k;
                break;
            }
        }
        // available values before pos
        let mut avail: Vec<u64> = self.start.to_vec();
        for k in 0..pos {
            if alive[k] {
                avail.push(ins[k].r);
            }
        }
        avail.sort_unstable();
        avail.dedup();
        let pool = self.select_pool(&avail, &d);
        let roll = self.rand() % 100;
        let budget = if roll < self.worse_pct {
            removed + 1
        } else if roll < 34 {
            removed
        } else {
            removed.saturating_sub(1)
        };
        if budget == 0 {
            return None;
        }
        let plan = self.repair(&pool, &d, budget)?;
        if plan.len() > budget {
            return None;
        }
        // splice
        let mut out: Vec<Ins> = Vec::with_capacity(n - removed + plan.len());
        for k in 0..pos {
            if alive[k] {
                out.push(ins[k]);
            }
        }
        out.extend_from_slice(&plan);
        for k in pos..n {
            if alive[k] {
                out.push(ins[k]);
            }
        }
        // validate: coverage + regalloc
        regalloc(self.start, &out)?;
        let mut cov: HashSet<u64> = self.start.iter().copied().collect();
        for x in &out {
            cov.insert(x.r);
        }
        if !self.targets.iter().all(|t| cov.contains(t)) {
            return None;
        }
        self.accepted += 1;
        Some(out)
    }
}

pub fn run_lns(start: &[u64], targets: &[u64], lim: u64, init: Vec<Ins>, secs: f64, seed: u64, max_moves: u64) -> Vec<Ins> {
    let mut l = Lns::new(start, targets, lim, seed);
    let mut cur = init;
    let mut best = cur.clone();
    let t0 = Instant::now();
    let mut since = 0u64;
    while t0.elapsed().as_secs_f64() < secs && l.moves < max_moves {
        // anneal: after a long stall allow occasional +1 moves; reset to best if drifted
        l.worse_pct = if since > 400 { 4 } else { 0 };
        if cur.len() > best.len() + 3 {
            cur = best.clone();
        }
        if let Some(nx) = l.step(&cur) {
            cur = nx;
            if cur.len() < best.len() {
                best = cur.clone();
                since = 0;
            } else {
                since += 1;
            }
        } else {
            since += 1;
        }
    }
    best
}

/// Graft: remove hint-covered targets from a donor program and rebuild them with
/// the hint-guided greedy appended at the end. Returns new value-level program.
pub fn graft(
    start: &[u64],
    targets: &[u64],
    lim: u64,
    base: &[Ins],
    covered: &[u64],
    hints: &[u64],
    prm: &crate::driver::Params,
    pool_cap: usize,
) -> Option<Vec<Ins>> {
    let tset: HashSet<u64> = targets.iter().copied().collect();
    let sset: HashSet<u64> = start.iter().copied().collect();
    let n = base.len();
    let mut d: Vec<u64> = covered.iter().copied().filter(|v| tset.contains(v) && !sset.contains(v)).collect();
    // drop targets used as operands by other instructions (stepping stones)
    loop {
        let mut alive = vec![true; n];
        for k in 0..n {
            if d.contains(&base[k].r) {
                alive[k] = false;
            }
        }
        let mut tset2 = tset.clone();
        for v in &d {
            tset2.remove(v);
        }
        if prune(start, &tset2, base, &mut alive) {
            let rem: Vec<Ins> = (0..n).filter(|&k| alive[k]).map(|k| base[k]).collect();
            let removed = n - rem.len();
            if removed == 0 || d.is_empty() {
                return None;
            }
            // available values
            let mut avail: Vec<u64> = start.to_vec();
            avail.extend(rem.iter().map(|x| x.r));
            avail.sort_unstable();
            avail.dedup();
            let mut small: Vec<u64> = avail.iter().copied().filter(|&v| v < (1 << 22)).collect();
            small.sort_unstable();
            let mut big: Vec<(u32, u64)> = avail
                .iter()
                .copied()
                .filter(|&v| v >= (1 << 22))
                .map(|v| (d.iter().map(|&g| relevance(g, v)).min().unwrap_or(999), v))
                .collect();
            big.sort_unstable();
            let mut pool: Vec<u64> = vec![];
            for &v in small.iter().take(pool_cap * 3 / 4) {
                pool.push(v);
            }
            for &(_, v) in &big {
                if pool.len() >= pool_cap {
                    break;
                }
                pool.push(v);
            }
            let dbg = std::env::var("OPUS_DEBUG").is_ok();
            let plan = match crate::driver::solve_from(&pool, &d, lim, hints, prm, &[]) {
                Some(p) => p,
                None => {
                    if dbg { eprintln!("graft: solve_from failed d={} pool={}", d.len(), pool.len()); }
                    return None;
                }
            };
            let mut out = rem;
            out.extend_from_slice(&plan);
            if regalloc(start, &out).is_none() {
                if dbg { eprintln!("graft: regalloc failed removed={} plan={}", removed, plan.len()); }
                return None;
            }
            let mut cov: HashSet<u64> = start.iter().copied().collect();
            for x in &out {
                cov.insert(x.r);
            }
            if !targets.iter().all(|t| cov.contains(t)) {
                return None;
            }
            return Some(out);
        }
        // find a d value used by an alive instruction and drop it
        let mut alive = vec![true; n];
        for k in 0..n {
            if d.contains(&base[k].r) {
                alive[k] = false;
            }
        }
        let mut drop_v: Option<u64> = None;
        for k in 0..n {
            if alive[k] && (d.contains(&base[k].a) || d.contains(&base[k].b)) {
                drop_v = Some(if d.contains(&base[k].a) { base[k].a } else { base[k].b });
                break;
            }
        }
        match drop_v {
            Some(v) => d.retain(|&x| x != v),
            None => return None,
        }
        if d.is_empty() {
            return None;
        }
    }
}
