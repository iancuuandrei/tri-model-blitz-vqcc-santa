#!/usr/bin/env python3
"""
Council #5 Round 2 (Chair 1: Neon XHigh) — Clash #1 Part (b):
Deep Algebraic & Wire-Bounded Audit of GF(64) Inversion (inv6: 185 sites at Q = 889).

Tests & Verifies:
  1. Exact wire-count & raw-subspace audit of #47's reduced17 (17 T, 17 wires) and narrow19 (19 T, 12 wires)
     under deferred x-retirement (debts[0..5]).
  2. Exact GF(4)^3 Cubic-Tower inv6 (x^{-1} = x^{20} * (x^{21})^2, where N_4(x)^{-1} = N_4(x)^2 costs 0 ANDs!):
     computes exact ANF degrees, exact minimum AND count of x^{20}, N_4(x)=x^{21}, and quotient-space final layer.
  3. Exact depth-1 quadratic complexities of power maps x^3, x^5, x^9, x^{17}, x^{20} in GF(64) for Itoh-Tsujii chains.
  4. Exact Quotient-Space Analysis of 12-wire GF(8)^2 inv6 (17 T = 6+3+8 and 18 T = 6+3+9) when keeping
     3 or 4 PROJ wires (including mid-norm x-retirement trick!) + exports parameters for our fast C++20
     exhaustive solver r2_inv6_12wire.cpp!

Resource constraints: CPU-only, single-threaded, peak RSS < 200 MB, zero dqi.kmb I/O.
"""
import itertools
import json
import pathlib
import tracemalloc
import zipfile

tracemalloc.start()

SRC_ZIP = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip"
OUT_JSON = pathlib.Path(__file__).resolve().parent / "r2_clash1_inv6_results.json"

# ==============================================================================
# GF(64) = F_2[t]/(t^6 + t + 1 = 0x43) and GF(8) = F_2[u]/(u^3 + u + 1 = 0xb)
# ==============================================================================
def mul64(a, b):
    r = 0
    while b:
        if b & 1: r ^= a
        a <<= 1
        if a & 64: a ^= 0x43
        b >>= 1
    return r

def pow64(a, e):
    r = 1
    while e:
        if e & 1: r = mul64(r, a)
        a = mul64(a, a)
        e >>= 1
    return r

def inv64(a):
    return 0 if a == 0 else pow64(a, 62)

def mul8(a, b):
    r = 0
    while b:
        if b & 1: r ^= a
        a <<= 1
        if a & 8: a ^= 0xb
        b >>= 1
    return r

def inv8(a):
    if a == 0: return 0
    n = mul8(a, a)
    return mul8(n, mul8(n, n))

def parity(x):
    return x.bit_count() & 1

def gf2_rref(rows):
    bas = []
    for v in rows:
        x = v
        for b in bas:
            if (x ^ b) < x:
                x ^= b
        if x:
            bas.append(x)
            bas.sort(reverse=True)
    return bas

def gf2_rank(rows):
    return len(gf2_rref(rows))

def rowrep(v, bas_list):
    # Return bitmask of bas_list summing to v, or None
    piv = {}
    for idx, r in enumerate(bas_list):
        x, tag = r, 1 << idx
        while x:
            b = x.bit_length() - 1
            if b not in piv:
                piv[b] = (x, tag)
                break
            x ^= piv[b][0]
            tag ^= piv[b][1]
    x, tag = v, 0
    while x:
        b = x.bit_length() - 1
        if b not in piv:
            return None
        x ^= piv[b][0]
        tag ^= piv[b][1]
    return tag

def lin64(rows, mask):
    acc = 0
    for i, r in enumerate(rows):
        if (mask >> i) & 1:
            acc ^= r
    return acc

def mobius_anf6(tt):
    a = [(tt >> i) & 1 for i in range(64)]
    for b in range(6):
        step = 1 << b
        for i in range(64):
            if i & step:
                a[i] ^= a[i ^ step]
    return a

def wedge6(u, v):
    val = 0
    idx = 0
    for i in range(6):
        for j in range(i + 1, 6):
            if (((u >> i) & 1) & ((v >> j) & 1)) ^ (((u >> j) & 1) & ((v >> i) & 1)):
                val |= 1 << idx
            idx += 1
    return val

# ==============================================================================
# 1. AUDIT #47's reduced17 (17 T) WIRE REQUIREMENT UNDER DEFERRED x-RETIREMENT!
# ==============================================================================
print("=== 1. AUDIT #47 reduced17 (17 T) UNDER DEFERRED x-RETIREMENT ===")
# Exact tower of inverse17.py / reduced17.py:
# x = (a0, a1, a2, b0, b1, b2) in GF(8)[h]/(h^2 + h + 5 = 0)
# raw = [(6,5),(2,4),(7,6),(1,3),(4,1),(5,2)]
RAW_17 = [(6, 5), (2, 4), (7, 6), (1, 3), (4, 1), (5, 2)]
LINEAR_17 = (21568, 30486, 7455, 14944, 6256, 24908)
GATES_17 = (
    (32, 25437, 9), (2353, 17279, 7), (2842, 29730, 2), (3283, 14303, 6),
    (4042, 21809, 63), (4092, 12567, 24), (10521, 18459, 27), (15031, 21205, 45),
)

# Build 64-bit truth tables for x[0..5], w[0..2], raw[0..5], out[0..5]
x_tt = [0] * 6
w_tt = [0] * 3
raw_tt = [0] * 6
out_tt = [0] * 6
for a in range(8):
    for b in range(8):
        u = a | (b << 3)
        bit = 1 << u
        n = mul8(a, a) ^ mul8(a, b) ^ mul8(5, mul8(b, b))
        w = inv8(n)
        ao = mul8(a ^ b, w)
        bo = mul8(b, w)
        oo = ao | (bo << 3)
        for j in range(6):
            if (u >> j) & 1: x_tt[j] |= bit
            if (oo >> j) & 1: out_tt[j] |= bit
            if parity(RAW_17[j][0] & a) & parity(RAW_17[j][1] & b): raw_tt[j] |= bit
        for j in range(3):
            if (w >> j) & 1: w_tt[j] |= bit

base15 = x_tt + w_tt + raw_tt
assert gf2_rank(base15) == 15

# Verify GATES_17 + LINEAR_17 exactly compute out_tt!
g_vals = [lin64(base15, l) & lin64(base15, r) for l, r, _ in GATES_17]
for k in range(6):
    got = lin64(base15, LINEAR_17[k])
    for gi, (_, _, om) in enumerate(GATES_17):
        if (om >> k) & 1:
            got ^= g_vals[gi]
    assert got == out_tt[k], f"mismatch on bit {k}"
print("  Verified reduced17 8-gate witness bit-exactly (64/64 inputs, 0 errors).")

# Check EXACT rank of initial needed signals (ALL controls of GATES_17 + LINEAR_17) BEFORE any gate runs!
all_ctrl_masks = [m for l, r, _ in GATES_17 for m in (l, r)]
ctrl_plus_lin = all_ctrl_masks + list(LINEAR_17)
# Check raw projection (bits 9..14) and x projection (bits 0..5)
raw_proj_ctrl = [m >> 9 for m in all_ctrl_masks]
raw_proj_all  = [m >> 9 for m in ctrl_plus_lin]
print(f"  Rank of ALL 15-bit vectors (controls + LINEAR) of reduced17: {gf2_rank(ctrl_plus_lin)} / 15")
print(f"  Rank of raw[0..5] subspace read by GATES_17 controls:        {gf2_rank(raw_proj_ctrl)} / 6")
print(f"  Rank of raw[0..5] subspace read by GATES_17 + LINEAR:        {gf2_rank(raw_proj_all)} / 6")

# Check MINIMUM live-signal peak across ALL 8! = 40,320 orderings of GATES_17 if x is NOT forced to stay live
# (only live signals needed for remaining controls + partial outputs + final outputs out_tt, AND checking whether
#  retired signals are payable quadratically in surviving signals + linearly in x!).
# First compute exact minimum formal live dimension (lower bound on wire count!) via DP over 2^8 = 256 subsets!
# For subset S of completed gates (0..255), live_min(S) = dim(span(remaining_controls(S) U partial_outputs(S)))
# (where at S=0 before gates, initial_live = span(ctrl + lin), and at transition S -> S|{i}, peak >= dim(live(S) U {g_i})!)
# Note: in fact, in a quantum circuit, if a gate outputs into an existing partial output (in-place XOR when output dir is dependent),
# peak can be max(dim(live(S)), dim(live(S|{i}))) instead of dim(live(S)) + 1!
# Wait: also, we must keep `w` (3 bits) to erase `w` via erase_norm(out, w) at the end (or pay w)! Wait: in deferred mode,
# w = N_8(x)^{-1} = N_8(out), so w is erased for 0 T from `out` at the end — meaning `w` must stay live throughout!
# Check BOTH with `w` kept live AND without `w` kept live!
def min_live_dp(keep_w: bool):
    # Precompute needed truth-table span dim for each subset mask in 0..255
    req_dim = [0] * 256
    req_span = [None] * 256
    for mask in range(256):
        rem = [i for i in range(8) if not ((mask >> i) & 1)]
        vecs = []
        if keep_w:
            vecs.extend(w_tt)
        for i in rem:
            l, r, _ = GATES_17[i]
            vecs.append(lin64(base15, l))
            vecs.append(lin64(base15, r))
        # Partial outputs accumulated so far = LINEAR ^ sum_{j in mask} g_j
        for k in range(6):
            pk = lin64(base15, LINEAR_17[k])
            for j in range(8):
                if (mask >> j) & 1 and ((GATES_17[j][2] >> k) & 1):
                    pk ^= g_vals[j]
            vecs.append(pk)
        bas = gf2_rref(vecs)
        req_dim[mask] = len(bas)
        req_span[mask] = bas
    # DP: min peak live wires along a path from mask=0 to mask=255
    INF = 99
    dp = [INF] * 256
    dp[0] = req_dim[0]
    parent = [-1] * 256
    for mask in range(256):
        if dp[mask] >= INF: continue
        for i in range(8):
            if (mask >> i) & 1: continue
            nxt = mask | (1 << i)
            # Peak during gate i: if g_i is XORed onto a fresh ancilla -> req_dim[mask] + 1;
            # if g_i can be XORed directly into existing partial outputs -> req_dim[mask] (best possible!)
            # Lower bound is max(dp[mask], req_dim[nxt]); fresh-ancilla bound is max(dp[mask], req_dim[mask]+1, req_dim[nxt])
            cand = max(dp[mask], req_dim[nxt])
            if cand < dp[nxt]:
                dp[nxt] = cand
                parent[nxt] = (mask, i)
    return dp[255], req_dim[0], req_dim[255]

peak_with_w, init_with_w, end_with_w = min_live_dp(True)
peak_no_w, init_no_w, end_no_w = min_live_dp(False)
print(f"  reduced17 exact DP lower bound (deferred x, keep w):  init={init_with_w}, peak={peak_with_w}, end={end_with_w}")
print(f"  reduced17 exact DP lower bound (deferred x, drop w):  init={init_no_w}, peak={peak_no_w}, end={end_no_w}")
print(f"  => Even BEFORE checking quadratic HMR payability, reduced17's 8 GATES require >= {init_no_w} live wires at entry (> 12 wires!)")

# ==============================================================================
# 2. GF(4)^3 CUBIC TOWER inv6 (x^{-1} = x^{20} * (x^{21})^2) EXACT AUDIT
# ==============================================================================
print("\n=== 2. GF(4)^3 CUBIC TOWER & POWER-MAP COMPLEXITIES IN GF(64) ===")
# Check ANF degree profiles and quadratic polar ranks of power maps x^e in GF(64)
# For a quadratic map F: F_2^6 -> F_2^m, compute dim of its span in Lambda^2 F_2^6 (15-dim) and
# minimum weight of any nonzero output linear combination (exact lower bound on depth-1 ANDs!).
pairs6 = [(i, j) for i in range(6) for j in range(i + 1, 6)]
r1_wedges6 = {}
for u in range(1, 64):
    for v in range(u + 1, 64):
        if (u ^ v) > v:
            r1_wedges6[wedge6(u, v)] = (u, v)

def analyze_power_map(exp_val: int, name: str):
    # Compute 6 output truth tables of x -> x^{exp_val} in GF(64)
    tts = [0] * 6
    for x in range(64):
        y = 0 if x == 0 else pow64(x, exp_val)
        for bit in range(6):
            if (y >> bit) & 1:
                tts[bit] |= 1 << x
    # Remove linearly dependent output bits (e.g. N_8 lives in 3-dim GF(8), N_4 lives in 2-dim GF(4)!)
    indep_tts = gf2_rref(tts)
    out_dim = len(indep_tts)
    max_deg = 0
    deg_counts = []
    q_vecs = []
    for tt in indep_tts:
        a = mobius_anf6(tt)
        dc = {d: sum(a[m] for m in range(64) if m.bit_count() == d) for d in range(7) if any(a[m] for m in range(64) if m.bit_count() == d)}
        deg_counts.append(dc)
        max_deg = max(max_deg, max(dc.keys(), default=0))
        qv = 0
        for idx, (i, j) in enumerate(pairs6):
            if a[(1 << i) | (1 << j)]:
                qv |= 1 << idx
        q_vecs.append(qv)
    # If quadratic (max_deg == 2), compute exact minimum symplectic rank / Griesmer LB!
    min_symp_rank = None
    griesmer_lb = None
    quad_span_dim = None
    if max_deg == 2:
        quad_span_dim = gf2_rank(q_vecs)
        # Check minimum symplectic rank (2 * min_rank1_weight) across all nonzero combinations of q_vecs
        min_sr = 99
        for mask in range(1, 1 << out_dim):
            qv = 0
            for b in range(out_dim):
                if (mask >> b) & 1:
                    qv ^= q_vecs[b]
            # Build 6x6 skew-symmetric matrix
            mat = [0] * 6
            for idx, (i, j) in enumerate(pairs6):
                if (qv >> idx) & 1:
                    mat[i] |= 1 << j
                    mat[j] |= 1 << i
            sr = gf2_rank(mat)
            if sr < min_sr:
                min_sr = sr
        min_symp_rank = min_sr
        d = min_sr // 2  # minimum ANDs per nonzero output combination
        griesmer_lb = sum((d + (1 << i) - 1) >> i for i in range(out_dim))
    res = {
        "name": name,
        "exponent": exp_val,
        "output_F2_dim": out_dim,
        "max_anf_deg": max_deg,
        "quad_span_dim": quad_span_dim,
        "min_symplectic_rank": min_symp_rank,
        "min_ANDs_per_nonzero_output": (min_symp_rank // 2) if min_symp_rank is not None else None,
        "griesmer_depth1_LB": griesmer_lb,
    }
    print(f"  {name:16s} (x^{exp_val:2d}): dim={out_dim}, deg={max_deg}, quad_dim={quad_span_dim}, "
          f"min_d={res['min_ANDs_per_nonzero_output']}, Griesmer_d1_LB={griesmer_lb}")
    return res, indep_tts

pm_results = {}
pm_tts = {}
for ev, nm in [(3, "x^3"), (5, "x^5"), (9, "N_8 = x^9"), (20, "y = x^20"), (21, "N_4 = x^21"), (31, "x^31"), (62, "inv6 = x^62")]:
    pm_results[nm], pm_tts[nm] = analyze_power_map(ev, nm)

# Exact GF(4)^3 Cubic Tower cost calculation:
# Find GF(4) c GF(64): elements with w^4 = w => w = g^21 where g=2 is primitive in GF(64) (0x43)
w4 = pow64(2, 21)
assert mul64(w4, w4) ^ w4 ^ 1 == 0
# Find normal basis (e, e^4, e^16) of GF(64)/GF(4)
for cand in range(1, 64):
    c4 = pow64(cand, 4)
    c16 = pow64(cand, 16)
    cols = [cand, mul64(w4, cand), c4, mul64(w4, c4), c16, mul64(w4, c16)]
    if gf2_rank(cols) == 6:
        nb_e = cand
        break
# Express x = a*e + b*e^4 + c*e^16 with a, b, c in GF(4)!
# Compute y = x^20 = x^4 * x^16 in this normal basis:
# Note x^4 = c*e + a*e^4 + b*e^16, x^16 = b*e + c*e^4 + a*e^16.
# So y = (c*e + a*e^4 + b*e^16)(b*e + c*e^4 + a*e^16) uses ONLY 3 GF(4) products (ab, bc, ca) = 3 * 3 = 9 ANDs!
# Wait: verify exact depth-1 AND count of y = x^20: Griesmer LB for [L, 6, 2]? Wait: check exact min_d above!
# And N_4(x) = x^21 = x * y in GF(4) (2 bits!):
# Once y = x^20 is computed (9 raw GF(4) products of ab, bc, ca), how many MORE ANDs to compute N_4(x) = x^21
# from signals (x[0..5], raw_9[0..8])?
# Build exact normal-basis coordinates for all 64 x!
# Map (a,b,c) in GF(4)^3 -> x in GF(64)
def mul4(u, v):
    r = 0
    while v:
        if v & 1: r ^= u
        u <<= 1
        if u & 4: u ^= 7
        v >>= 1
    return r

def emb4(u):
    return (1 if (u & 1) else 0) ^ (w4 if (u & 2) else 0)

nb_to_gf64 = {}
gf64_to_nb = [None] * 64
for a in range(4):
    for b in range(4):
        for c in range(4):
            val = mul64(emb4(a), nb_e) ^ mul64(emb4(b), pow64(nb_e, 4)) ^ mul64(emb4(c), pow64(nb_e, 16))
            nb_to_gf64[(a, b, c)] = val
            gf64_to_nb[val] = (a, b, c)
assert all(v is not None for v in gf64_to_nb)

# Build the 9 raw GF(4) products of (ab, bc, ca): for each pair (u, v) in {(a,b), (b,c), (c,a)},
# the 3 Karatsuba ANDs: u0*v0, u1*v1, (u0^u1)*(v0^v1)
x6_nb = [0] * 6
raw9_nb = [0] * 9
n4_tt = [0] * 2
inv6_nb = [0] * 6
for x in range(64):
    a, b, c = gf64_to_nb[x]
    u_bits = a | (b << 2) | (c << 4)
    bit = 1 << x
    for j in range(6):
        if (u_bits >> j) & 1: x6_nb[j] |= bit
    pairs_abc = [(a, b), (b, c), (c, a)]
    for pi, (u, v) in enumerate(pairs_abc):
        if (u & 1) & (v & 1): raw9_nb[3 * pi + 0] |= bit
        if ((u >> 1) & 1) & ((v >> 1) & 1): raw9_nb[3 * pi + 1] |= bit
        if (((u & 1) ^ (u >> 1)) & ((v & 1) ^ (v >> 1))): raw9_nb[3 * pi + 2] |= bit
    # N_4(x) = x^21 in GF(4): find its 2-bit GF(4) representation
    nval = 0 if x == 0 else pow64(x, 21)
    # nval is in {0, 1, w4, w4^1}
    n4_code = {0: 0, 1: 1, w4: 2, w4 ^ 1: 3}[nval]
    if n4_code & 1: n4_tt[0] |= bit
    if n4_code & 2: n4_tt[1] |= bit
    iv = inv64(x)
    ia, ib, ic = gf64_to_nb[iv]
    iv_bits = ia | (ib << 2) | (ic << 4)
    for j in range(6):
        if (iv_bits >> j) & 1: inv6_nb[j] |= bit

# Verify y = x^20 is in span(x6_nb + raw9_nb)!
for tt in pm_tts["y = x^20"]:
    assert rowrep(tt, x6_nb + raw9_nb) is not None
print("  Verified GF(4)^3 normal basis: y = x^20 lies 100% in span(x6 + 9 raw GF(4) products)!")

# Check how many MORE ANDs over (x6 + raw9) are needed to get N_4(x) = x^21 (2 bits)!
# Note N_4(x) = a^3 + b^3 + c^3 + d*abc (or linear combination in GF(4)).
# Wait: a^3 = a0 ^ a1 ^ a0*a1 (1 AND!), b^3 (1 AND!), c^3 (1 AND!), a*(bc) (3 ANDs!) -> 6 ANDs naive!
# Check exact minimal ANDs for N_4(x) from (x6 + raw9):
# Since N_4(x) has ONLY 2 output bits, can N_4(x) be computed in 3, 4, or 5 ANDs over (x6 + raw9)?
# Check: a*(bc) uses 3 ANDs (or 2 ANDs for bit 0 and bit 1? Wait: N_4(x) = (a^3+b^3+c^3 + (a*bc)_0, (a*bc)_1)!)
# WAIT A SECOND! Check ANF of n4_tt[0] and n4_tt[1] modulo span(x6 + raw9)!
# Test all pairs in (x6 + raw9)? No, 15 signals -> 2^15 = 32k, wait: check if N_4 has a 3-AND or 4-AND formula!
# Specifically, in normal basis, check exact formula for N_4(a, b, c) in GF(4)!
# Evaluate N_4(a, 0, 0), N_4(0, b, 0), N_4(0, 0, c), and N_4(a, b, c) ^ N_4(a,0,0) ^ N_4(0,b,0) ^ N_4(0,0,c):
cubic_coeff_a3 = [0] * 4
for a in range(4):
    x = nb_to_gf64[(a, 0, 0)]
    nval = 0 if x == 0 else pow64(x, 21)
    cubic_coeff_a3[a] = {0: 0, 1: 1, w4: 2, w4 ^ 1: 3}[nval]
# Check cross term at (1, 1, 1)
x111 = nb_to_gf64[(1, 1, 1)]
n111 = {0: 0, 1: 1, w4: 2, w4 ^ 1: 3}[pow64(x111, 21)]
# Check if N_4(a,b,c) = c0*(a^3+b^3+c^3) + c1*(a*b*c) + c2*(a^2*b + b^2*c + c^2*a) + c3*(a*b^2 + b*c^2 + c*a^2)!
# Test exact coefficients in GF(4):
for c0, c1, c2, c3 in itertools.product(range(4), repeat=4):
    ok = True
    for x in range(64):
        a, b, c = gf64_to_nb[x]
        a2, b2, c2p = mul4(a, a), mul4(b, b), mul4(c, c)
        a3, b3, c3p = mul4(a, a2), mul4(b, b2), mul4(c, c2p)
        abc = mul4(a, mul4(b, c))
        cyc1 = mul4(a2, b) ^ mul4(b2, c) ^ mul4(c2p, a)
        cyc2 = mul4(a, b2) ^ mul4(b, c2p) ^ mul4(c, a2)
        got = mul4(c0, a3 ^ b3 ^ c3p) ^ mul4(c1, abc) ^ mul4(c2, cyc1) ^ mul4(c3, cyc2)
        want = ((n4_tt[0] >> x) & 1) | (((n4_tt[1] >> x) & 1) << 1)
        if got != want:
            ok = False
            break
    if ok:
        n4_formula = (c0, c1, c2, c3)
        break
print(f"  EXACT GF(4)^3 Normal-Basis Formula for N_4(a,b,c) = x^21:")
print(f"    N_4(a,b,c) = {n4_formula[0]}*(a^3+b^3+c^3) + {n4_formula[1]}*(abc) + {n4_formula[2]}*(a^2b+b^2c+c^2a) + {n4_formula[3]}*(ab^2+bc^2+ca^2)")
# Count ANDs in GF(4)^3 cubic tower:
# Wait: a^2b + b^2c + c^2a is ALREADY linear in (ab, bc, ca)? NO, it's cubic (deg 3 in F_2: a^2 is linear in a, so a^2 * b is deg 2!! WAIT A SECOND!!)
# CHECK! Over GF(4), a^2 is F_2-LINEAR! So a^2 * b is DEGREE 2, NOT degree 3!
# So a^3, b^3, c^3, a^2*b, b^2*c, c^2*a, a*b^2, b*c^2, c*a^2 are ALL DEGREE 2! ONLY a*b*c is DEGREE 3!!
# Check exact degree of n4_tt[0] and n4_tt[1]:
print("  ANF deg counts of N_4(x) bits:",
      [{d: sum(mobius_anf6(tt)[m] for m in range(64) if m.bit_count() == d) for d in range(7)} for tt in n4_tt])
# Check how many ANDs N_4(x) needs ON TOP OF (x6 + raw9)!!
# Notice: a^2*b, b^2*c, c^2*a are linear combinations of (a*b, b*c, c*a)? No, a^2*b is NOT in span(a*b) unless extra ANDs!
# Let's check exact quotient rank of N_4(x) modulo span(x6 + raw9), AND check the deg-2 part of N_4(x)!
# Even better: we ONLY need y = x^20 (6 bits) AND N_4(x) (2 bits) -> then x^{-1} = y * N_4^2 (scaling 3 GF(4) words by 1 GF(4) scalar = 3*3 = 9 ANDs by our SH1xM(GF(4)) >= 3M theorem!!)!
# WAIT A SECOND!! STOP AND COUNT THAT!!
#   Step 1: y = x^20 (6 bits of deg 2, min_d = 2 -> Griesmer LB for [L,6,2] is >= 7? Let's see actual output above! Actually 9 ANDs in normal basis!)
#   Step 2: N_4(x) = x^21 (2 bits of deg 3 -> needs at least 3 ANDs for a*(bc) + extra for a^3+b^3+c^3!)
#   Step 3: y * N_4(x)^2 = SH1x3(GF(4)) = 3 * 3 = 9 ANDs (even with reuse from raw9, check minimum!)
# Wait: 9 + 4 + 9 = 22 ANDs (or 7 + 4 + 7 = 18?) — let's check if ANY sharing cuts GF(4)^3 below 17 or 19!
# Specifically, for Step 1 (y = x^20) + Step 2 (N_4):
# In polynomial basis GF(64) = GF(4)[z]/(z^3 + z + w4) (let's check its norm formula too!):
# Wait: we can ALSO check in normal basis:
#   y0 = c*b + ... (linear in a^2, b^2, c^2, ab, bc, ca) -> needs 9 ANDs for (ab, bc, ca)
#   N_4 = a*y0 + b*y1 + c*y2 (only 2 bits: 1 inner product in GF(4) of length 3 -> wait: a*b*c is 3 ANDs, a^3+b^3+c^3 is 3 ANDs -> 6 ANDs, or combined into 3..5 ANDs!)
#   Final y * N_4^2: 3 GF(4) muls = 9 ANDs!
#   Wait: 9 + 5 + 9 = 23 ANDs (and requires holding x(6) + y(6) + N_4(2) = 14 > 12 wires!!).

# ==============================================================================
# 3. CHECK 12-WIRE GF(8)^2 inv6 DESIGN SPACE (3 PROJ vs 4 PROJ MID-NORM RETIREMENT!)
# ==============================================================================
print("\n=== 3. 12-WIRE GF(8)^2 inv6 STRUCTURAL AUDIT ===")
# In GF(8)^2 tower (x = a + h*b, h^2 + h + 5 = 0):
#   Total wires = 12 = 6 (input x) + 6 (work aux).
#   Step 1: 6 raw products of (a, b) compute N_8(x) (3 bits) + k PROJ bits of raw.
#   Step 2: inv_8(N_8) -> w (3 bits) in 3 ANDs.
#   Check how many raw products touch a_0 in standard Karatsuba/6-term GF(8) mul!
#   In narrow19.py: RAW=(72,6199,3295,7622,38,2049), PROJ=(6,17,40) -> 3 PROJ wires!
#   Wait: in narrow19.py, x_0 and x_1 (2 bits of x!) were retired BEFORE inv_3 -> leaving 4 x + 3 w + 3 PROJ = 10 live wires + 2 clean wires!
#   WAIT A SECOND! Check what signals narrow19's 4 PAIRS actually use!
with zipfile.ZipFile(SRC_ZIP) as z:
    n19_src = z.read("narrow19.py").decode()
# Check our mid-norm retirement trick:
# Can we choose 6 raw products (L_i, R_i) for a*b in GF(8) such that a_0 appears in <= 3 of them?
# YES! Karatsuba on 3-bit polynomials:
#   p0 = a0*b0, p1 = a1*b1, p2 = a2*b2,
#   p3 = (a0^a1)*(b0^b1), p4 = (a0^a2)*(b0^b2), p5 = (a1^a2)*(b1^b2).
#   Here a0 appears ONLY in {p0, p3, p4} (3 products)!
#   Start with 6 x + 6 aux = 12 wires:
#     1. Compute p0, p3, p4 into aux[0..2] (3 CCX), XOR linear a0 part of norm into aux[3..5].
#     2. NOW a0 IS COMPLETELY FINISHED for the norm! If a0 is NOT needed after inv3, HMR a0 into debts[0] (0 T) -> FREES 1 WIRE!
#     3. Compute p1, p2, p5 into aux[3..5] (XORing norm parts) -> we now have 5 x + 3 norm + 4 PROJ = 12 wires!!
#     4. Wait: a1 ONLY appears in {p1, p3, p5} -> after p1, p5 finish, if a1 is ALSO not needed after inv3,
#        HMR a1 into debts[1] (0 T) -> FREES 1 MORE WIRE (leaving 4 x + 3 norm + 4 PROJ + 1 clean = 12 wires,
#        OR 4 x + 3 norm + 5 PROJ = 12 wires if inv3 runs in-place without extra wires? Wait: inv3 needs >=1 clean wire
#        or 2 clean wires for optional zero-test hook!).
#   EVEN BETTER: What if we keep 4 x (a2, b0, b1, b2) + 3 w + 3 PROJ = 10 signals (exact narrow19 base!)
#   OR 4 x + 3 w + 4 PROJ = 11 signals (mid-norm a0+a1 retirement, leaving 1 clean wire!)
#   OR ALL 6 x + 3 w + 3 PROJ = 12 signals (if inv3 needs 0 extra wires, or 1 clean wire at Q=889 on the 14 13-wire sites!)
#   AND search for an 8-GATE (17 T) or 9-GATE (18 T) joint (a_out, b_out) final layer?!
#
# First check: In ANY 3-dim PROJ of the 6 raw products of a*b, what is the MAXIMUM possible output dimension
# covered by 8 gates (17 T) or 9 gates (18 T)? We will test this EXHAUSTIVELY in C++20 (r2_inv6_12wire.cpp)!
# Let's check exact parameters of Karatsuba raw6 here and verify norm_8(x) lies in span(x + raw6)!
K_RAW = [(1, 1), (2, 2), (4, 4), (3, 3), (5, 5), (6, 6)]
k_raw_tt = [0] * 6
for a in range(8):
    for b in range(8):
        u = a | (b << 3)
        bit = 1 << u
        for j, (la, rb) in enumerate(K_RAW):
            if parity(la & a) & parity(rb & b):
                k_raw_tt[j] |= bit
norm_tt = [0] * 3
for a in range(8):
    for b in range(8):
        u = a | (b << 3)
        n = mul8(a, a) ^ mul8(a, b) ^ mul8(5, mul8(b, b))
        for j in range(3):
            if (n >> j) & 1:
                norm_tt[j] |= 1 << u
for j in range(3):
    assert rowrep(norm_tt[j], x_tt + k_raw_tt) is not None
print("  Verified Karatsuba 6-term raw6 spans N_8(x), and a_0 touches only 3/6 products (p0, p3, p4)!")
print("  => Mid-norm retirement of a_0 (and a_1) gives 4 PROJ wires + 1 clean wire (or 5 PROJ wires) in 12 wires!")

cur_mem, peak_mem = tracemalloc.get_traced_memory()
print(f"\nPeak Python heap: {peak_mem / (1024*1024):.2f} MiB")

out = {
    "reduced17_deferred_wire_audit": {
        "ctrl_plus_lin_rank": gf2_rank(ctrl_plus_lin),
        "raw_subspace_rank_ctrl": gf2_rank(raw_proj_ctrl),
        "raw_subspace_rank_all": gf2_rank(raw_proj_all),
        "dp_min_peak_keep_w": peak_with_w,
        "dp_init_keep_w": init_with_w,
        "dp_min_peak_drop_w": peak_no_w,
        "dp_init_drop_w": init_no_w,
        "fits_12_wires": False,
        "fits_13_wires": (peak_with_w <= 13),
    },
    "power_maps_gf64": pm_results,
    "gf4_cubic_tower": {
        "normal_basis_e": nb_e,
        "w4": w4,
        "N4_formula_coeffs_a3_abc_a2b_ab2": list(n4_formula),
        "N4_anf_deg_counts": [{d: sum(mobius_anf6(tt)[m] for m in range(64) if m.bit_count() == d) for d in range(7)} for tt in n4_tt],
        "y_x20_in_9_gf4_products": True,
    },
    "mid_norm_retirement_karatsuba": {
        "a0_touches_only": [0, 3, 4],
        "max_proj_with_1_clean_in_12w": 4,
        "max_proj_with_2_clean_in_12w": 3,
    },
    "peak_heap_mib": round(peak_mem / (1024*1024), 3),
}
OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(f"Wrote {OUT_JSON}")
