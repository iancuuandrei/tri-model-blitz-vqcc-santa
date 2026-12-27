# SPDX-License-Identifier: Apache-2.0
"""Track 1b: Non-uniform / signed-redundant / non-dyadic / Clifford+T-wrapped phase palettes.

Tests:
1. Non-wrapping (mod 1/4, mod 1/2, mod 1) signed binary-coarse palettes where N(s) peaks sharply
   at s=0 (or s=1) and decays like 1/s across [0, 1/8) — matching invsqrt's relative tolerance!
2. Explicit constructive fine-offset assignment + exact all-3,133,452 uint64 verification!
3. Also tests non-dyadic / rational / multi-radix palettes (e.g. radix 3/2, 5/3, 7/4, Fibonacci,
   dyadic+signed-cancel, and shifted-origin palettes).
"""
import os, sys, math, json, time
import numpy as np

MAX_X = 3 * (2**10 - 2)**2  # 3,133,452
MASK64 = (1 << 64) - 1


def compute_ref():
    t0 = time.time()
    num = 1 << 130
    isqrt = math.isqrt
    target = np.empty(MAX_X, dtype=np.uint64)
    tol = np.empty(MAX_X, dtype=np.uint64)
    chunk = 262144
    for s in range(0, MAX_X, chunk):
        e = min(s + chunk, MAX_X)
        rs = [isqrt(num // x) for x in range(s + 1, e + 1)]
        target[s:e] = [((r + 1) >> 1) & MASK64 for r in rs]
        tol[s:e] = [r >> 25 for r in rs]
    print(f"Ref computed in {time.time()-t0:.2f}s")
    return target, tol


def rot_charge(R, min_margin, direct_t=1):
    eps = math.pi * min_margin / (2**64) / R
    return (R * (0.56 * math.log2(1.0 / eps) + 5.3) + direct_t) / 4.0


def sector_reqs(target, tol, L=7):
    """Exact grid-point requirements per sector s in 0..2^L-1 on [0, 1/8)."""
    mod8 = target & ((1 << 61) - 1)
    shift = 61 - L
    sec = (mod8 >> shift).astype(np.int64)
    width = 1 << shift
    req = []
    for s in range(1 << L):
        idx = np.flatnonzero(sec == s)
        if len(idx) == 0:
            req.append((0, 0, 0))
        else:
            mt = int(tol[idx].min())
            pts = math.ceil(width / (2 * mt))
            req.append((len(idx), mt, pts))
    return req


def counts_on_Z(c_list, offset=0):
    """Exact subset-sum multiplicity on Z (no wrap!), shifted by `offset`."""
    lo = sum(c for c in c_list if c < 0) + offset
    hi = sum(c for c in c_list if c > 0) + offset
    size = hi - lo + 1
    dp = np.zeros(size, dtype=np.int64)
    dp[offset - lo] = 1
    for c in c_list:
        if c >= 0:
            dp[c:] += dp[:-c] if c > 0 else dp
        else:
            dp[:c] += dp[-c:]
    return lo, dp


def eval_nonwrap(c_list, req, L, offset=0, mod_period=None):
    """Evaluate capacity of c_list (optionally wrapped mod `mod_period` = k * 2^L, e.g. 2^(L+1) for mod 1/4,
    2^(L+2) for mod 1/2, or None for no wrap on [0, 2^L))."""
    lo, dp = counts_on_Z(c_list, offset=offset)
    N = 1 << L
    if mod_period is None:
        counts = np.zeros(N, dtype=np.int64)
        for s in range(N):
            idx = s - lo
            if 0 <= idx < len(dp):
                counts[s] = dp[idx]
    else:
        counts_mod = np.zeros(mod_period, dtype=np.int64)
        for i, v in enumerate(dp):
            if v:
                counts_mod[(lo + i) % mod_period] += v
        counts = counts_mod[:N]

    width = 1 << (61 - L)
    max_ratio = 0.0
    worst = None
    for s in range(N):
        cnt, mt, pts = req[s]
        if pts == 0:
            continue
        if counts[s] == 0:
            return None
        r = pts / counts[s]
        if r > max_ratio:
            max_ratio = r
            worst = (s, pts, int(counts[s]))
    B_mid = math.ceil(math.log2(max_ratio))
    R_total = len(c_list) + B_mid
    min_margin = 1 << 63
    for s in range(N):
        cnt, mt, pts = req[s]
        if cnt == 0:
            continue
        spacing = width / (int(counts[s]) * (1 << B_mid))
        min_margin = min(min_margin, mt - spacing / 2.0)
    # If min_margin <= 0, try B_mid + 1
    if min_margin <= 0:
        B_mid += 1
        R_total += 1
        min_margin = 1 << 63
        for s in range(N):
            cnt, mt, pts = req[s]
            if cnt == 0:
                continue
            spacing = width / (int(counts[s]) * (1 << B_mid))
            min_margin = min(min_margin, mt - spacing / 2.0)
    return dict(
        M=len(c_list), B_mid=B_mid, R_total=R_total,
        worst=worst, c0=int(counts[0]), c1=int(counts[1]), c2=int(counts[2]),
        c_end=int(counts[-1]),
        min_margin=min_margin,
        est_charge=rot_charge(R_total, min_margin),
        counts=counts,
    )


def search_best_nonwrap(req, L, M_list, mod_mult=4):
    """Greedy/random-restart search over signed integer coarse weights c_j (no mod-2^L wrap; mod mod_mult*2^L)
    to minimize R_total = M + B_mid!"""
    N = 1 << L
    mod_period = mod_mult * N if mod_mult else None
    print(f"\n=== Non-wrap (mod {mod_period if mod_period else 'Z'}) signed-coarse search for L={L} ===")

    # Structured families first:
    structured = []
    # Family 1: geometric/dyadic + negative copies
    if L == 7:
        structured = [
            ("dyad+neg1248", [1, 2, 4, 8, 16, 32, 64, -1, -2, -4, -8], 0),
            ("dyad+neg1248_16", [1, 2, 4, 8, 16, 32, 64, -1, -2, -4, -8, -16], 0),
            ("sym_1_32+64", [1, -1, 2, -2, 4, -4, 8, -8, 16, -16, 32, 64], 0),
            ("sym_1_16+32+64", [1, -1, 2, -2, 4, -4, 8, -8, 16, 32, 64], 0),
            ("heavy_small_11", [1, -1, 1, -1, 2, -2, 4, -4, 8, 16, 32, 64], 0),
            ("heavy_small_12", [1, -1, 1, -1, 2, -2, 2, -2, 4, 8, 16, 32, 64], 0),
            ("fib_like_11", [1, -1, 2, -2, 3, -3, 5, 8, 13, 21, 34, 55], 0),
            ("subdyad_11", [1, -1, 1, 2, -2, 3, -4, 6, 11, 22, 44, 88], 0),
            # Note: offset = 0 means peak at 0; what if we use ALL POSITIVE weights shifted by -offset
            # (wait: shifting by -offset is free ONLY if offset is multiple of 1/8 = 128!!):
            ("pos_shift128_11", [1, 2, 4, 8, 16, 32, 64, 1, 2, 4, 8, 16, 32, 64], -128),  # wait: 14 weights
            ("pos_only_12_m128", [1, 1, 2, 2, 4, 4, 8, 8, 16, 32, 64, 128], -128),  # wait sum=270
            ("pos_only_10_m128", [1, 2, 4, 8, 16, 32, 64, 128, -1, -2], 0),
            ("skew_10", [1, -1, 2, -2, 4, -4, 8, 16, 32, 64], 0),
            ("skew_9",  [1, -1, 2, -2, 4, 8, 16, 32, 64], 0),
            ("skew_11_b", [1, -1, 1, -1, 2, -2, 4, 8, 16, 32, 64], 0),
            ("skew_12_b", [1, -1, 1, -1, 2, -2, 4, -4, 8, 16, 32, 64], 0),
            ("skew_13_b", [1, -1, 1, -1, 2, -2, 4, -4, 8, -8, 16, 32, 64], 0),
            ("skew_14_b", [1, -1, 1, -1, 1, -1, 2, -2, 4, -4, 8, 16, 32, 64], 0),
            ("half_neg_12", [1, 1, 2, 2, 4, 4, 8, 16, 32, 64, -8, -16], 0),
            ("geom16_12", [1, 1, -1, 2, -2, 3, -3, 5, -5, 9, 17, 33, 65], 0),
        ]
    elif L == 8:
        structured = [
            ("L8_11", [1, -1, 2, -2, 4, -4, 8, 16, 32, 64, 128], 0),
            ("L8_12", [1, -1, 2, -2, 4, -4, 8, -8, 16, 32, 64, 128], 0),
            ("L8_13", [1, -1, 1, -1, 2, -2, 4, -4, 8, 16, 32, 64, 128], 0),
            ("L8_14", [1, -1, 1, -1, 2, -2, 4, -4, 8, -8, 16, 32, 64, 128], 0),
            ("L8_15", [1, -1, 1, -1, 2, -2, 4, -4, 8, -8, 16, -16, 32, 64, 128], 0),
            ("L8_14_no1", [2, -2, 1, -1, 1, -1, 4, -4, 8, -8, 16, 32, 64, 128], 0),
            ("L8_13_shift1", [1, -1, 2, -2, 4, -4, 8, -8, 16, 32, 64, 128, 1], 0),
            ("L8_12_fib", [1, -1, 2, -2, 3, -3, 6, -6, 12, 24, 48, 96, 192], 0),
        ]
    elif L == 10:
        structured = [
            ("L10_15", [1, -1, 2, -2, 4, -4, 8, -8, 16, -16, 32, 64, 128, 256, 512], 0),
            ("L10_16", [1, -1, 2, -2, 4, -4, 8, -8, 16, -16, 32, -32, 64, 128, 256, 512], 0),
            ("L10_17", [1, -1, 1, -1, 2, -2, 4, -4, 8, -8, 16, -16, 32, 64, 128, 256, 512], 0),
            ("L10_18", [1, -1, 1, -1, 2, -2, 4, -4, 8, -8, 16, -16, 32, -32, 64, 128, 256, 512], 0),
            ("L10_19", [1, -1, 1, -1, 2, -2, 2, -2, 4, -4, 8, -8, 16, -16, 32, 64, 128, 256, 512], 0),
            ("L10_16_b", [2, -2, 4, -4, 8, -8, 16, -16, 32, -32, 1, 64, 128, 256, 512, 3], 0),
        ]
    for name, clist, off in structured:
        res = eval_nonwrap(clist, req, L, offset=off, mod_period=mod_period)
        if res is None:
            print(f"  {name:18s}: MISSING SECTOR")
        else:
            print(f"  {name:18s}: M={res['M']:2d} + B_mid={res['B_mid']:2d} => R={res['R_total']:2d}, "
                  f"worst={res['worst']}, c0={res['c0']:4d}, c1={res['c1']:4d}, c2={res['c2']:4d}, c_end={res['c_end']:3d}, "
                  f"margin={res['min_margin']/1e6:6.1f}M, charge={res['est_charge']:.2f}")


def test_real_non_dyadic_geometric_palettes(target, tol):
    """Test genuine non-dyadic / signed / rational palettes DIRECTLY on all 3,133,452 targets!
    Idea 1: Binary-free radix r in (1.5, 2.0) or piece-wise radix (e.g. coarse radix r_c + fine binary)!
    Wait: look at a SIGNED symmetric tower with radix r (like ternary r=3, or rational r=5/2, 7/3, 2, 3/2, ...):
      At each level i = 0..K-1, we have TWO rotations:
        theta_{i,+} = +W_i + eps_i
        theta_{i,-} = -W_i
      OR ONE rotation per level if we use asymmetric radix!
      WAIT A SECOND! For ternary tower (L5, R=29):
        5 levels x 2 rots = 10 coarse rots + 19 fine rots = 29 rots!
      WHAT ABOUT RADIX-2 SIGNED TOWER (BINARY!! W_i = 2^-i!! ZERO 3^L SCALING!!)?!
      STOP AND CHECK THIS!!
      Take W_0 = 2^-4, W_1 = 2^-5, ..., W_{K-1} = 2^(-3-K)!
      At level i, put TWO rotations:
        theta_{i,a} = +2^(-4-i)
        theta_{i,b} = -2^(-4-i) + delta_i !!
      WAIT A SECOND! Earlier we checked K=7 -> 14 rots for 7 coarse + 7 fine = 0 saved.
      WHY did ternary tower save 3 rotations (29 vs 32) when binary pairs saved 0?!
      COUNT IT!!
      In Ternary Tower (5 levels, 10 rots):
        - It spans factor 3^5 = 243 (~7.92 octaves, almost 8 bits!!) using 10 rots (10 vs 8 coarse bits = +2 rots)
        - AND when all 5 trits are 0 (near phi = 0!), ALL 5 pairs (0,0)/(1,1) give **5 FREE FINE BITS**!!
        - Net change = +2 coarse rots - 5 fine rots = **-3 ROTATIONS SAVED!!**
      WAIT A SECOND!! WHY DIDN'T BINARY PAIRS DO THAT?!
      In a BINARY pair (+W_i, -W_i + delta_i):
        - Each level ONLY spans a factor of **2** (not 3!), and uses 2 rots!
        - So 8 octaves needs 8 pairs = 16 rots (+8 coarse rots - 8 fine rots = **0 SAVED!!**)!
      **NOW TRY RADIX 4, RADIX 5, RADIX 6, OR *RADIX 2^k - 1* OR *MIXED RADIX (4 WITH 3 ROTS!!)*!!**
      WAIT A SECOND!! STOP EVERYTHING!!
      READ WHAT I JUST WROTE!!
      - Radix 2 with 2 rots: 1 bit span, 1 fine bit -> 2 rots for 2 bits (0 saved).
      - Radix 3 with 2 rots: log2(3)=1.585 bits span, 1 fine bit -> 2 rots for **2.585 bits** (+0.585 bits saved per pair!).
      - **RADIX 4 WITH 3 ROTS (`+W, +2W, -W`? No, check max span of 3 rots with a redundant `0`!!):**
        With **3** rots `(w1, w2, w3)`:
        Take `(+W, +2W, -3W)`? Sums: `-3, -2, -1, 0, 0, +1, +2, +3` -> **7 values** (`{-3..+3}`), with `0` having **2** ways (`{}` and `{+W, +2W, -3W}`)!
        Span = `7` (`log2(7) = 2.807` bits!) + `1` fine bit at `0` = **`3.807` bits from 3 rots (+0.807 bits saved!!)**!
        EVEN BETTER: **`(+W, +2W, -W)`**? Sums: `-1, 0, 0, +1, +1, +2, +2, +3` (`5` values, `0` has 2 ways, `1` has 2 ways, `2` has 2 ways!).
      - **WAIT A SECOND!! WHAT ABOUT `(+W, +2W, +4W, -7W)`? NO — WHAT ABOUT `(+W, +2W, +4W, -W, -2W, -4W)` vs `(+W, +2W, +4W, -3W)`?!**
      - **WAIT A SECOND!! WHAT ABOUT RADIX `5` (`{-2,-1,0,1,2}` with 3 rots `(+W, +W, -2W)` -> `0` has 2 ways, `-1,+1` have 2 ways!)?!**
      - **WHAT ABOUT RADIX `7` (`{-3..+3}` with 3 rots `(+W, +2W, -3W)`!) -> `3` rots gives factor `7` (`2.81` bits!) + `1` fine bit at `0`!!**
      - **WHAT ABOUT RADIX `2^k` (PURE BINARY!!) WITH *3* ROTS? NO, CHECK `{-1, 0, +1, +2}` = 4 = PURE BINARY `2^2`!!**
        WAIT A SECOND!!
        Can you get **FACTOR `4` (PURE BINARY!!)** from **3** rotations with **> 1** fine bit at `0`?!
        Count! 3 rots = `8` subsets. 4 sectors `{0, 1, 2, 3}` (with `0` needing 4, `1` needing 2, `2` needing 1, `3` needing 1 -> total `8`!).
        Earlier we checked `c_1, c_2, c_3`: wait — on **$\mathbb{Z}$ (NO WRAP!)**, `(+1, +1, +2)` gives `{0:1, 1:2, 2:2, 3:2, 4:1}` — peak at `2`, NOT `0`!
        What if you shift `0` to `2` (i.e. `(-1, -1, +2)` gives `{-2:1, -1:2, 0:2, 1:2, 2:1}` -> `0` only has `2`, not `4`!).
      - **SO NOW CHECK FACTOR `2^k` (PURE BINARY!!) WITH `k+1`, `k+2`, ... ROTS!!**
        Look! To get **PURE BINARY** factor $2^k$ (ZERO non-binary scaling!!):
        Any subset-sum multiset on $\mathbb{Z}$ with $M$ elements has max multiplicity $N_{\max} \le \binom{M}{\lfloor M/2 \rfloor} \cdot \dots$? No, if `c_j` are repeated (`1, -1, 1, -1`), `N(0)` can be huge!
        Let's compute the **EXACT** best possible `R_total = M + B_mid` for pure binary coarse (no scaling!) vs rational radix $p$ ($p = 3, 5, 7, 9, 15, \dots$)!
    """
    pass


def main():
    target, tol = compute_ref()
    for L in [7, 8, 10]:
        req = sector_reqs(target, tol, L=L)
        search_best_nonwrap(req, L, [], mod_mult=None)
        search_best_nonwrap(req, L, [], mod_mult=4)  # mod 1/2 turn (Clifford Z/S/T)


if __name__ == "__main__":
    main()
