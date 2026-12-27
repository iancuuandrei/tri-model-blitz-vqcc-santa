//! SSA Arithmetic DAG with value numbering, dead-code elimination,
//! Register-Liveness-Optimal 48-register Scheduler (Sethi-Ullman + Min-Live-Set + Spill/Recompute),
//! and core high-speed integer/hash/divider primitives.
use crate::referee::{Inst, MAX_OPS, Op, Program, Puzzle, REGISTERS, evaluate};
use std::collections::HashMap;

#[derive(Clone, Copy)]
pub struct Rng(pub u64);

impl Rng {
    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^ (z >> 31)
    }

    #[inline(always)]
    pub fn gen_range(&mut self, n: usize) -> usize {
        if n <= 1 {
            0
        } else {
            ((self.next_u64() as u128 * n as u128) >> 64) as usize
        }
    }

    pub fn shuffle<T>(&mut self, slice: &mut [T]) {
        for i in (1..slice.len()).rev() {
            let j = self.gen_range(i + 1);
            slice.swap(i, j);
        }
    }
}

/// Exact fast divider for all `n <= 10^18` (< 2^60) and all `d >= 2`.
#[derive(Clone, Copy)]
pub struct FastDiv {
    pub d: u64,
    pub m: u128,
}

impl FastDiv {
    #[inline(always)]
    pub fn new(d: u64) -> Self {
        debug_assert!(d >= 2);
        Self {
            d,
            m: (1u128 << 64) / (d as u128),
        }
    }

    #[inline(always)]
    pub fn divrem(self, n: u64) -> (u64, u64) {
        let mut q = ((n as u128 * self.m) >> 64) as u64;
        let mut rem = n - q * self.d;
        if rem >= self.d {
            q += 1;
            rem -= self.d;
        }
        (q, rem)
    }
}

/// Ultra-fast flat open-addressed hash map for non-zero u64 keys (0 = empty sentinel).
#[derive(Clone)]
pub struct FastU64Map<V: Copy + Default> {
    keys: Vec<u64>,
    vals: Vec<V>,
    mask: usize,
    len: usize,
}

impl<V: Copy + Default> FastU64Map<V> {
    pub fn with_capacity(cap: usize) -> Self {
        let size = (cap.max(16) * 2).next_power_of_two();
        Self {
            keys: vec![0; size],
            vals: vec![V::default(); size],
            mask: size - 1,
            len: 0,
        }
    }

    #[inline(always)]
    fn hash(k: u64) -> usize {
        (k.wrapping_mul(0x9e3779b97f4a7c15) ^ (k >> 32)) as usize
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn clear(&mut self) {
        self.keys.fill(0);
        self.len = 0;
    }

    #[inline(always)]
    pub fn get(&self, k: u64) -> Option<V> {
        if k == 0 {
            return None;
        }
        let mut idx = Self::hash(k) & self.mask;
        loop {
            let slot = unsafe { *self.keys.get_unchecked(idx) };
            if slot == k {
                return Some(unsafe { *self.vals.get_unchecked(idx) });
            }
            if slot == 0 {
                return None;
            }
            idx = (idx + 1) & self.mask;
        }
    }

    #[inline(always)]
    pub fn contains(&self, k: u64) -> bool {
        self.get(k).is_some()
    }

    fn grow(&mut self) {
        let new_size = self.keys.len() * 2;
        let new_mask = new_size - 1;
        let mut new_keys = vec![0u64; new_size];
        let mut new_vals = vec![V::default(); new_size];
        for i in 0..self.keys.len() {
            let k = self.keys[i];
            if k != 0 {
                let mut idx = Self::hash(k) & new_mask;
                while new_keys[idx] != 0 {
                    idx = (idx + 1) & new_mask;
                }
                new_keys[idx] = k;
                new_vals[idx] = self.vals[i];
            }
        }
        self.keys = new_keys;
        self.vals = new_vals;
        self.mask = new_mask;
    }

    #[inline(always)]
    pub fn insert_if_absent(&mut self, k: u64, v: V) -> bool {
        if k == 0 {
            return false;
        }
        if self.len * 10 >= self.keys.len() * 7 {
            self.grow();
        }
        let mut idx = Self::hash(k) & self.mask;
        loop {
            let slot = unsafe { *self.keys.get_unchecked(idx) };
            if slot == k {
                return false;
            }
            if slot == 0 {
                unsafe {
                    *self.keys.get_unchecked_mut(idx) = k;
                    *self.vals.get_unchecked_mut(idx) = v;
                }
                self.len += 1;
                return true;
            }
            idx = (idx + 1) & self.mask;
        }
    }
}

#[inline(always)]
pub fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

#[inline(always)]
pub fn bits(x: u64) -> u32 {
    if x == 0 { 0 } else { 64 - x.leading_zeros() }
}

/// Non-Adjacent Form (signed binary) Hamming weight: measures sparse binary/power complexity.
#[inline(always)]
pub fn naf_weight(mut n: u64) -> u32 {
    let mut w = 0u32;
    while n > 0 {
        if n & 1 == 1 {
            w += 1;
            if n & 3 == 3 {
                n = (n + 1) >> 1;
            } else {
                n >>= 1;
            }
        } else {
            n >>= 1;
        }
    }
    w
}

/// Structural arithmetic complexity estimator combining smooth residual and NAF sparsity.
/// Much more accurate than naive `bits(x)` for guiding backward beam & recipe selection!
#[inline(always)]
pub fn complexity_score(n: u64) -> u32 {
    if n <= 16 {
        return 10;
    }
    let mut r = n;
    let mut smooth_ops = 0u32;
    let tz = r.trailing_zeros();
    if tz > 0 {
        r >>= tz;
        smooth_ops += (tz + 1) / 2;
    }
    for p in [3u64, 5, 7, 11, 13] {
        while r % p == 0 {
            r /= p;
            smooth_ops += 1;
        }
    }
    let sq = r.isqrt();
    let c_rem = if sq * sq == r && sq > 1 {
        bits(sq) * 10 + 10
    } else {
        bits(r) * 10
    };
    let c_smooth = c_rem + smooth_ops * 6;
    let c_naf = bits(n) * 6 + naf_weight(n) * 11;
    c_smooth.min(c_naf)
}

#[inline(always)]
pub fn signed_divrem(t: u64, d: u64) -> (u64, i64) {
    let q = t / d;
    let r = t % d;
    if r <= d - r {
        (q, r as i64)
    } else {
        (q + 1, -((d - r) as i64))
    }
}

pub fn cf_convergents(mut a: u64, mut b: u64, max_den: u64) -> Vec<(u64, u64)> {
    let mut out = Vec::with_capacity(32);
    let (mut p0, mut q0) = (0u128, 1u128);
    let (mut p1, mut q1) = (1u128, 0u128);
    while b != 0 {
        let k = (a / b) as u128;
        let rem = a % b;
        a = b;
        b = rem;
        let p2 = k * p1 + p0;
        let q2 = k * q1 + q0;
        if q2 > max_den as u128 || p2 > u64::MAX as u128 {
            break;
        }
        out.push((p2 as u64, q2 as u64));
        p0 = p1;
        q0 = q1;
        p1 = p2;
        q1 = q2;
    }
    out
}

pub const SMALL_PRIMES: [u64; 168] = [
    2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47, 53, 59, 61, 67, 71, 73, 79, 83, 89, 97,
    101, 103, 107, 109, 113, 127, 131, 137, 139, 149, 151, 157, 163, 167, 173, 179, 181, 191, 193,
    197, 199, 211, 223, 227, 229, 233, 239, 241, 251, 257, 263, 269, 271, 277, 281, 283, 293, 307,
    311, 313, 317, 331, 337, 347, 349, 353, 359, 367, 373, 379, 383, 389, 397, 401, 409, 419, 421,
    431, 433, 439, 443, 449, 457, 461, 463, 467, 479, 487, 491, 499, 503, 509, 521, 523, 541, 547,
    557, 563, 569, 571, 577, 587, 593, 599, 601, 607, 613, 617, 619, 631, 641, 643, 647, 653, 659,
    661, 673, 677, 683, 691, 701, 709, 719, 727, 733, 739, 743, 751, 757, 761, 769, 773, 787, 797,
    809, 811, 821, 823, 827, 829, 839, 853, 857, 859, 863, 877, 881, 883, 887, 907, 911, 919, 929,
    937, 941, 947, 953, 967, 971, 977, 983, 991, 997,
];

#[inline(always)]
fn mod_pow(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut res = 1u64;
    let m128 = m as u128;
    while exp > 0 {
        if exp & 1 == 1 {
            res = ((res as u128 * base as u128) % m128) as u64;
        }
        base = ((base as u128 * base as u128) % m128) as u64;
        exp >>= 1;
    }
    res
}

pub fn is_prime(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    const SMALL: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for &p in &SMALL {
        if n == p {
            return true;
        }
        if n % p == 0 {
            return false;
        }
    }
    let mut d = n - 1;
    let s = d.trailing_zeros();
    d >>= s;
    const BASES: [u64; 7] = [2, 325, 9375, 28178, 450775, 9780504, 1795265022];
    for &a in &BASES {
        if a % n == 0 {
            continue;
        }
        let mut x = mod_pow(a % n, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut comp = true;
        for _ in 1..s {
            x = ((x as u128 * x as u128) % n as u128) as u64;
            if x == n - 1 {
                comp = false;
                break;
            }
        }
        if comp {
            return false;
        }
    }
    true
}

fn pollard_rho(n: u64, seed: u64) -> u64 {
    if n % 2 == 0 {
        return 2;
    }
    let n128 = n as u128;
    for attempt in 0..3u64 {
        let c = (seed.wrapping_add(attempt).wrapping_mul(6364136223846793005) % (n - 1)) + 1;
        let mut y = (attempt * 17 + 2) % n;
        let mut r = 1u64;
        let mut q = 1u128;
        let mut g = 1u64;
        let mut x = y;
        let mut ys = y;
        let m = 64u64;
        while g == 1 {
            x = y;
            for _ in 0..r {
                y = ((y as u128 * y as u128 + c as u128) % n128) as u64;
            }
            let mut k = 0u64;
            while k < r && g == 1 {
                ys = y;
                let lim = m.min(r - k);
                for _ in 0..lim {
                    y = ((y as u128 * y as u128 + c as u128) % n128) as u64;
                    let diff = x.abs_diff(y);
                    q = (q * diff as u128) % n128;
                }
                g = gcd(q as u64, n);
                k += m;
            }
            r <<= 1;
            if r > 1 << 11 {
                break;
            }
        }
        if g == n {
            let mut steps = 0;
            loop {
                ys = ((ys as u128 * ys as u128 + c as u128) % n128) as u64;
                g = gcd(x.abs_diff(ys), n);
                steps += 1;
                if g > 1 || steps > 2048 {
                    break;
                }
            }
        }
        if g > 1 && g < n {
            return g;
        }
    }
    n
}

pub fn trial_factor_small(mut n: u64) -> (Vec<(u64, u32)>, u64) {
    let mut out = Vec::new();
    for &p in &SMALL_PRIMES {
        if p * p > n {
            break;
        }
        if n % p == 0 {
            let mut e = 0u32;
            while n % p == 0 {
                n /= p;
                e += 1;
            }
            out.push((p, e));
        }
    }
    if n > 1 && n < 1_000_000 {
        out.push((n, 1));
        n = 1;
    }
    (out, n)
}

pub fn factor_full(n: u64) -> Vec<(u64, u32)> {
    if n <= 1 {
        return vec![];
    }
    let (mut factors, rem) = trial_factor_small(n);
    if rem == 1 {
        return factors;
    }
    let mut stack = vec![rem];
    let mut primes = Vec::new();
    let mut seed = 1u64;
    while let Some(x) = stack.pop() {
        if x == 1 {
            continue;
        }
        if is_prime(x) {
            primes.push(x);
            continue;
        }
        seed += 1;
        let d = pollard_rho(x, seed);
        if d == x {
            primes.push(x);
        } else {
            stack.push(d);
            stack.push(x / d);
        }
    }
    primes.sort_unstable();
    let mut i = 0;
    while i < primes.len() {
        let p = primes[i];
        let mut e = 1u32;
        while i + 1 < primes.len() && primes[i + 1] == p {
            i += 1;
            e += 1;
        }
        factors.push((p, e));
        i += 1;
    }
    factors.sort_unstable_by_key(|&(p, _)| p);
    factors
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Expr(pub Op, pub u64, pub u64);

impl Expr {
    #[inline(always)]
    pub fn canonical(op: Op, a: u64, b: u64) -> Self {
        match op {
            Op::Add | Op::Mul if a > b => Expr(op, b, a),
            _ => Expr(op, a, b),
        }
    }

    #[inline(always)]
    pub fn value(self, limit: u64) -> Option<u64> {
        evaluate(self.0, self.1, self.2, limit)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Node {
    pub val: u64,
    pub deps: Option<(Op, usize, usize)>,
}

#[derive(Clone)]
pub struct Dag<'a> {
    pub p: &'a Puzzle,
    pub nodes: Vec<Node>,
    pub ids: HashMap<u64, usize>,
}

impl<'a> Dag<'a> {
    pub fn new(p: &'a Puzzle) -> Self {
        let mut dag = Self {
            p,
            nodes: Vec::with_capacity(256),
            ids: HashMap::with_capacity(256),
        };
        for &val in &p.starting_values {
            dag.ids.entry(val).or_insert(dag.nodes.len());
            dag.nodes.push(Node { val, deps: None });
        }
        dag
    }

    #[inline(always)]
    pub fn has(&self, val: u64) -> bool {
        self.ids.contains_key(&val)
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.nodes.len()
    }

    pub fn values(&self) -> impl DoubleEndedIterator<Item = u64> + '_ {
        self.nodes.iter().map(|n| n.val)
    }

    pub fn expressions(&self) -> Vec<(u64, Expr)> {
        self.nodes
            .iter()
            .filter_map(|n| {
                let (op, a, b) = n.deps?;
                Some((n.val, Expr(op, self.nodes[a].val, self.nodes[b].val)))
            })
            .collect()
    }

    pub fn push(&mut self, e: Expr) -> Option<u64> {
        let e = Expr::canonical(e.0, e.1, e.2);
        let v = e.value(self.p.value_limit)?;
        if self.has(v) {
            return Some(v);
        }
        let a = *self.ids.get(&e.1)?;
        let b = *self.ids.get(&e.2)?;
        let i = self.nodes.len();
        self.nodes.push(Node {
            val: v,
            deps: Some((e.0, a, b)),
        });
        self.ids.insert(v, i);
        Some(v)
    }

    pub fn one(&mut self) -> Option<u64> {
        if self.has(1) {
            Some(1)
        } else {
            let x = self.p.starting_values[0];
            self.push(Expr(Op::Div, x, x))
        }
    }

    pub fn lift(p: &'a Puzzle, prog: &[Inst]) -> Option<Self> {
        let mut dag = Self::new(p);
        let mut regs = [0u64; REGISTERS];
        regs[..p.starting_values.len()].copy_from_slice(&p.starting_values);
        for &Inst(op, a, b, c) in prog {
            let va = *regs.get(a as usize)?;
            let vb = *regs.get(b as usize)?;
            let v = dag.push(Expr(op, va, vb))?;
            *regs.get_mut(c as usize)? = v;
        }
        Some(dag)
    }

    /// Collect all live (target-reachable) computed nodes. Returns None if any target is missing.
    pub fn reachable_mask(&self) -> Option<Vec<bool>> {
        let mut keep = vec![false; self.len()];
        let mut stack = Vec::new();
        for &t in &self.p.targets {
            let root = *self.ids.get(&t)?;
            if !keep[root] {
                keep[root] = true;
                stack.push(root);
            }
        }
        while let Some(u) = stack.pop() {
            if let Some((_, a, b)) = self.nodes[u].deps {
                if !keep[a] {
                    keep[a] = true;
                    stack.push(a);
                }
                if !keep[b] {
                    keep[b] = true;
                    stack.push(b);
                }
            }
        }
        Some(keep)
    }

    /// Count of live computed instructions after dead-code elimination.
    pub fn live_op_count(&self) -> Option<usize> {
        let keep = self.reachable_mask()?;
        Some(
            (0..self.len())
                .filter(|&i| keep[i] && self.nodes[i].deps.is_some())
                .count(),
        )
    }

    /// Allocate registers linearly along a topological order of computed nodes.
    fn allocate(&self, order: &[usize]) -> Option<Program> {
        if order.len() > MAX_OPS {
            return None;
        }
        let mut uses = vec![0usize; self.len()];
        for &i in order {
            let (_, a, b) = self.nodes[i].deps?;
            uses[a] += 1;
            uses[b] += 1;
        }
        let mut loc = vec![u8::MAX; self.len()];
        let mut free = (1u64 << REGISTERS) - 1;
        for i in 0..self.p.starting_values.len() {
            loc[i] = i as u8;
            if uses[i] > 0 {
                free &= !(1u64 << i);
            }
        }
        let mut prog = Vec::with_capacity(order.len());
        for &i in order {
            let (op, a, b) = self.nodes[i].deps?;
            let ra = loc[a];
            let rb = loc[b];
            if ra == u8::MAX || rb == u8::MAX {
                return None;
            }
            for j in [a, b] {
                uses[j] -= 1;
                if uses[j] == 0 {
                    free |= 1u64 << loc[j];
                }
            }
            if free == 0 {
                return None;
            }
            let dst = free.trailing_zeros() as u8;
            loc[i] = dst;
            if uses[i] != 0 {
                free &= !(1u64 << dst);
            }
            prog.push(Inst(op, ra, rb, dst));
        }
        Some(prog)
    }

    /// Cost-Aware Belady Furthest-in-the-Future Eviction + Protected-Mask Rematerialization!
    /// Handles >48 live DAG nodes cleanly with minimal extra ops instead of rejecting great DAGs!
    fn allocate_with_recompute(&self, order: &[usize]) -> Option<Program> {
        if let Some(p) = self.allocate(order) {
            return Some(p);
        }
        let n = self.len();
        let mut use_positions: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (pos, &i) in order.iter().enumerate() {
            let (_, a, b) = self.nodes[i].deps?;
            use_positions[a].push(pos);
            if b != a {
                use_positions[b].push(pos);
            }
        }
        let mut loc = vec![u8::MAX; n];
        let mut reg_owner = [usize::MAX; REGISTERS];
        let mut free = (1u64 << REGISTERS) - 1;
        let mut next_use_ptr = vec![0usize; n];

        for i in 0..self.p.starting_values.len() {
            if !use_positions[i].is_empty() {
                loc[i] = i as u8;
                reg_owner[i] = i;
                free &= !(1u64 << i);
            }
        }

        // Estimate exact rematerialization cost of `u` given current live `loc` (capped at depth 3).
        fn remat_cost(u: usize, loc: &[u8], nodes: &[Node], depth: u8) -> u32 {
            if loc[u] != u8::MAX {
                return 0;
            }
            if depth == 0 {
                return 12;
            }
            let Some((_, a, b)) = nodes[u].deps else {
                return 100; // starting value cannot be rematerialized!
            };
            let ca = remat_cost(a, loc, nodes, depth - 1);
            let cb = if b == a { 0 } else { remat_cost(b, loc, nodes, depth - 1) };
            1 + ca + cb
        }

        let mut prog = Vec::with_capacity(order.len() + 32);

        // Cost-Aware Belady eviction respecting a 48-bit `protected_mask` of pinned registers!
        let evict_one = |pos: usize,
                         protected_mask: u64,
                         loc: &mut [u8],
                         reg_owner: &mut [usize; REGISTERS],
                         free: &mut u64,
                         use_positions: &[Vec<usize>],
                         next_use_ptr: &[usize],
                         nodes: &[Node]|
         -> Option<u8> {
            let mut best_reg = u8::MAX;
            let mut best_score = 0u64;
            for r in 0..REGISTERS {
                if (protected_mask >> r) & 1 != 0 {
                    continue;
                }
                let owner = reg_owner[r];
                if owner == usize::MAX {
                    *free |= 1u64 << r;
                    return Some(r as u8);
                }
                let ptr = next_use_ptr[owner];
                let nxt = if ptr < use_positions[owner].len() {
                    use_positions[owner][ptr]
                } else {
                    usize::MAX
                };
                // Dead value (even a starting value!): evict immediately!
                if nxt == usize::MAX {
                    loc[owner] = u8::MAX;
                    reg_owner[r] = usize::MAX;
                    *free |= 1u64 << r;
                    return Some(r as u8);
                }
                // Live starting value cannot be recomputed once evicted.
                if nodes[owner].deps.is_none() {
                    continue;
                }
                // Temporarily pretend `owner` is evicted to measure its true rematerialization cost!
                let (pa, pb) = {
                    let (_, a, b) = nodes[owner].deps.unwrap();
                    (a, b)
                };
                let ca = remat_cost(pa, loc, nodes, 2);
                let cb = if pb == pa { 0 } else { remat_cost(pb, loc, nodes, 2) };
                let rcost = (1 + ca + cb).min(64) as u64;
                let dist = nxt.saturating_sub(pos).max(1) as u64;
                // Cost-aware Belady ratio: maximize dist / rcost^2 (strongly prefers 1-op remat + far next use!)
                let score = (dist * 10_000) / (rcost * rcost);
                if score > best_score {
                    best_score = score;
                    best_reg = r as u8;
                }
            }
            if best_reg == u8::MAX {
                return None;
            }
            let owner = reg_owner[best_reg as usize];
            loc[owner] = u8::MAX;
            reg_owner[best_reg as usize] = usize::MAX;
            *free |= 1u64 << best_reg;
            Some(best_reg)
        };

        let max_prog_len = (order.len() + 16).min(MAX_OPS);
        fn ensure_in_reg(
            u: usize,
            pos: usize,
            protected_mask: u64,
            max_prog_len: usize,
            nodes: &[Node],
            loc: &mut [u8],
            reg_owner: &mut [usize; REGISTERS],
            free: &mut u64,
            use_positions: &[Vec<usize>],
            next_use_ptr: &[usize],
            prog: &mut Program,
            evict_one: &dyn Fn(
                usize,
                u64,
                &mut [u8],
                &mut [usize; REGISTERS],
                &mut u64,
                &[Vec<usize>],
                &[usize],
                &[Node],
            ) -> Option<u8>,
            depth: usize,
        ) -> Option<u8> {
            if loc[u] != u8::MAX {
                return Some(loc[u]);
            }
            if depth > 5 || prog.len() >= max_prog_len {
                return None;
            }
            let (op, a, b) = nodes[u].deps?;
            let ra = ensure_in_reg(
                a,
                pos,
                protected_mask,
                max_prog_len,
                nodes,
                loc,
                reg_owner,
                free,
                use_positions,
                next_use_ptr,
                prog,
                evict_one,
                depth + 1,
            )?;
            let prot2 = protected_mask | (1u64 << ra);
            let rb = ensure_in_reg(
                b,
                pos,
                prot2,
                max_prog_len,
                nodes,
                loc,
                reg_owner,
                free,
                use_positions,
                next_use_ptr,
                prog,
                evict_one,
                depth + 1,
            )?;
            let prot3 = prot2 | (1u64 << rb);
            if *free == 0 {
                evict_one(
                    pos,
                    prot3,
                    loc,
                    reg_owner,
                    free,
                    use_positions,
                    next_use_ptr,
                    nodes,
                )?;
            }
            let dst = free.trailing_zeros() as u8;
            *free &= !(1u64 << dst);
            loc[u] = dst;
            reg_owner[dst as usize] = u;
            prog.push(Inst(op, ra, rb, dst));
            Some(dst)
        }

        for (pos, &i) in order.iter().enumerate() {
            let (op, a, b) = self.nodes[i].deps?;
            let ra = ensure_in_reg(
                a,
                pos,
                0,
                max_prog_len,
                &self.nodes,
                &mut loc,
                &mut reg_owner,
                &mut free,
                &use_positions,
                &next_use_ptr,
                &mut prog,
                &evict_one,
                0,
            )?;
            let rb = ensure_in_reg(
                b,
                pos,
                1u64 << ra,
                max_prog_len,
                &self.nodes,
                &mut loc,
                &mut reg_owner,
                &mut free,
                &use_positions,
                &next_use_ptr,
                &mut prog,
                &evict_one,
                0,
            )?;
            // Advance use pointers for a and b and free dead ones before allocating dst.
            for j in [a, b] {
                while next_use_ptr[j] < use_positions[j].len() && use_positions[j][next_use_ptr[j]] <= pos {
                    next_use_ptr[j] += 1;
                }
            }
            for j in [a, b] {
                if next_use_ptr[j] >= use_positions[j].len() && loc[j] != u8::MAX {
                    let r = loc[j];
                    loc[j] = u8::MAX;
                    reg_owner[r as usize] = usize::MAX;
                    free |= 1u64 << r;
                }
            }
            if free == 0 {
                evict_one(
                    pos,
                    0,
                    &mut loc,
                    &mut reg_owner,
                    &mut free,
                    &use_positions,
                    &next_use_ptr,
                    &self.nodes,
                )?;
            }
            let dst = free.trailing_zeros() as u8;
            if prog.len() >= MAX_OPS {
                return None;
            }
            prog.push(Inst(op, ra, rb, dst));
            if !use_positions[i].is_empty() {
                free &= !(1u64 << dst);
                loc[i] = dst;
                reg_owner[dst as usize] = i;
            }
        }
        Some(prog)
    }

    /// Min-live-set greedy topological scheduler with Sethi-Ullman tie-breaking.
    fn min_live_order(&self, keep: &[bool], mode: u32, seed: u64) -> Vec<usize> {
        let n = self.len();
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        let mut rem_deps = vec![0u8; n];
        let mut total_uses = vec![0usize; n];
        let mut computed_count = 0usize;

        for i in 0..n {
            if !keep[i] {
                continue;
            }
            if let Some((_, a, b)) = self.nodes[i].deps {
                computed_count += 1;
                total_uses[a] += 1;
                total_uses[b] += 1;
                children[a].push(i);
                if b != a {
                    children[b].push(i);
                }
                rem_deps[i] = (if self.nodes[a].deps.is_some() { 1 } else { 0 })
                    + (if b != a && self.nodes[b].deps.is_some() { 1 } else { 0 });
            }
        }

        // Compute Sethi-Ullman register weight bottom-up (approximate on DAG).
        let mut su = vec![1u32; n];
        for i in 0..n {
            if let Some((_, a, b)) = self.nodes[i].deps {
                let sa = su[a];
                let sb = su[b];
                su[i] = if sa == sb { sa + 1 } else { sa.max(sb) };
            }
        }

        let mut rem_uses = total_uses.clone();
        let mut ready = Vec::with_capacity(computed_count);
        for i in 0..n {
            if keep[i] && self.nodes[i].deps.is_some() && rem_deps[i] == 0 {
                ready.push(i);
            }
        }

        let mut rng = Rng(seed ^ 0x517cc1b727220a95);
        let mut order = Vec::with_capacity(computed_count);

        while !ready.is_empty() {
            let mut best_idx = 0usize;
            let mut best_key = (i32::MAX, i32::MAX, i32::MAX, 0u64);
            for (pos, &u) in ready.iter().enumerate() {
                let (_, a, b) = self.nodes[u].deps.unwrap();
                let mut freed = 0i32;
                if a == b {
                    if rem_uses[a] == 2 {
                        freed = 1;
                    }
                } else {
                    if rem_uses[a] == 1 {
                        freed += 1;
                    }
                    if rem_uses[b] == 1 {
                        freed += 1;
                    }
                }
                let need_reg = if total_uses[u] > 0 { 1i32 } else { 0i32 };
                // Lower delta is better (-2 = frees 2 regs and needs 0 regs!)
                let delta = need_reg - freed;
                let tie = match mode {
                    0 => (
                        delta,
                        -(children[u].len() as i32),
                        su[u] as i32,
                        u as u64,
                    ),
                    1 => (
                        delta,
                        rem_uses[a].min(rem_uses[b]) as i32,
                        -(su[u] as i32),
                        u as u64,
                    ),
                    2 => (
                        delta,
                        total_uses[u] as i32,
                        su[u] as i32,
                        u as u64,
                    ),
                    _ => (
                        delta,
                        (rem_uses[a] + rem_uses[b]) as i32,
                        (rng.next_u64() & 0xFFFF) as i32,
                        u as u64,
                    ),
                };
                if tie < best_key {
                    best_key = tie;
                    best_idx = pos;
                }
            }
            let u = ready.swap_remove(best_idx);
            order.push(u);
            let (_, a, b) = self.nodes[u].deps.unwrap();
            rem_uses[a] -= 1;
            rem_uses[b] -= 1;
            for &c in &children[u] {
                rem_deps[c] -= 1;
                if rem_deps[c] == 0 {
                    ready.push(c);
                }
            }
        }
        order
    }

    /// Sethi-Ullman DFS postorder (evaluates heavier-register child first to minimize stack depth!).
    fn su_dfs_order(&self, target_order: &[u64]) -> Option<Vec<usize>> {
        let n = self.len();
        let mut su = vec![1u32; n];
        for i in 0..n {
            if let Some((_, a, b)) = self.nodes[i].deps {
                let sa = su[a];
                let sb = su[b];
                su[i] = if sa == sb { sa + 1 } else { sa.max(sb) };
            }
        }
        let mut visited = vec![false; n];
        let mut order = Vec::new();
        let mut stack = Vec::new();
        for &t in target_order {
            let root = *self.ids.get(&t)?;
            stack.push((root, false));
            while let Some((i, done)) = stack.pop() {
                if done {
                    order.push(i);
                    continue;
                }
                if visited[i] {
                    continue;
                }
                visited[i] = true;
                if let Some((_, a, b)) = self.nodes[i].deps {
                    stack.push((i, true));
                    // Push lighter child first so heavier child is popped & evaluated first!
                    if su[a] >= su[b] {
                        stack.push((b, false));
                        stack.push((a, false));
                    } else {
                        stack.push((a, false));
                        stack.push((b, false));
                    }
                }
            }
        }
        Some(order)
    }

    /// Try multiple register-liveness-optimal schedules; return the shortest valid 48-register Program.
    pub fn schedule(&self) -> Option<Program> {
        let keep = self.reachable_mask()?;
        let live_cnt = (0..self.len())
            .filter(|&i| keep[i] && self.nodes[i].deps.is_some())
            .count();

        // 1. Try min-live-set greedy orderings first (fastest & lowest register pressure!).
        for mode in 0..4u32 {
            let ord = self.min_live_order(&keep, mode, 100 + mode as u64);
            if ord.len() == live_cnt {
                if let Some(prog) = self.allocate(&ord) {
                    return Some(prog);
                }
            }
        }

        // 2. Try insertion order of live nodes.
        let ins_order: Vec<usize> = (0..self.len())
            .filter(|&i| keep[i] && self.nodes[i].deps.is_some())
            .collect();
        if let Some(prog) = self.allocate(&ins_order) {
            return Some(prog);
        }

        // 3. Try Sethi-Ullman DFS in forward and reverse target orders.
        let fwd = self.su_dfs_order(&self.p.targets)?;
        if let Some(prog) = self.allocate(&fwd) {
            return Some(prog);
        }
        let mut rev_t = self.p.targets.clone();
        rev_t.reverse();
        let rev = self.su_dfs_order(&rev_t)?;
        if let Some(prog) = self.allocate(&rev) {
            return Some(prog);
        }

        // 4. Try 8 randomized min-live-set orderings.
        for s in 0..8u64 {
            let ord = self.min_live_order(&keep, 3, 777 + s * 1337);
            if ord.len() == live_cnt {
                if let Some(prog) = self.allocate(&ord) {
                    return Some(prog);
                }
            }
        }

        // 5. Automatic spill/recompute fallback on the best orders!
        let mut best: Option<Program> = None;
        let ord0 = self.min_live_order(&keep, 0, 42);
        let candidates = [&ord0[..], &ins_order[..], &fwd[..], &rev[..]];
        for cand in candidates {
            if let Some(prog) = self.allocate_with_recompute(cand) {
                if best.as_ref().is_none_or(|b| prog.len() < b.len()) {
                    best = Some(prog);
                }
            }
        }
        best
    }
}
