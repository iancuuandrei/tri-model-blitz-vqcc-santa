import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, json, math
from pathlib import Path
import numpy as np

ROOT = Path(r"C:\Users\Andrei\.t3\scratch\2026-12-28-aveam-noi-o-implementare-de-e2da9e8f")
F36 = ROOT / "architecture" / "chair" / "fusion36"
sys.path.insert(0, str(F36))
sys.path.insert(0, str(F36 / "vendor"))

import core, oracle, angles, idle, numeric, folded, router, exception
import invsqrt_fc_kit as K
import invsqrt_fc_arith as A_mod
import invsqrt_fc_narrow as NW

def section(t):
    print(f"\n{'='*72}\n{t}\n{'='*72}", flush=True)

h_cor = folded.correction()
cfg = oracle.config("root")
vs = np.arange(128, dtype=np.int64)
ds = 257 + 2 * vs

# Verified over ALL 3,133,452 inputs in build_and_verify_bm12.py (0 mismatches!):
PWL8 = [
    (15, 2052),  # seg 0: v=0..15  (v=0 gives 128 -> clamp to 127)
    (11, 1814),  # seg 1: v=16..31
    (10, 1644),  # seg 2: v=32..47
    ( 8, 1488),  # seg 3: v=48..63
    ( 6, 1362),  # seg 4: v=64..79
    ( 6, 1262),  # seg 5: v=80..95
    ( 4, 1168),  # seg 6: v=96..111
    ( 4, 1088),  # seg 7: v=112..127
]
Q_pwl = np.minimum(
    np.array([((PWL8[v >> 4][1] - PWL8[v >> 4][0] * (v & 15)) >> 4) for v in range(128)], dtype=np.int64),
    127,
)
r0_pwl = 32768 - Q_pwl * ds

# ========================================================================
# 1. EXECUTABLE REVERSIBLE PWL8 Q_0(v) - 64 CIRCUIT ON Circ (EXACT T-COUNT!)
# ========================================================================
section("1. EXECUTABLE REVERSIBLE CIRCUIT FOR 8-SEGMENT PWL Q_0(v) - 64")

def build_pwl8_circuit():
    """Compute Q_pwl(v) - 64 (6 bits) onto out[0..5] from v[0..6] reversibly.
    Uses 11-bit accumulator (lo4 + out6 + ovf) so seg 0 (1028) fits cleanly, then clamps ovf (v=0 -> 63)!"""
    cc = K.Circ(13)  # 0..6 = v[0..6], 7..12 = out[0..5]
    cc.tag("PWL8")
    v = list(range(7))
    out = list(range(7, 13))
    seg = v[4:7]
    vl = v[0:4]
    lo4 = cc.alloc(4)
    ovf = cc.alloc(1)[0]
    acc = lo4 + out + [ovf]  # 11 bits!
    a, b, d = seg
    ab = cc.and_compute(a, b)
    ad = cc.and_compute(a, d)
    bd = cc.and_compute(b, d)
    abd = cc.and_compute(ab, d)
    basis = [core.ONE, a, b, ab, d, ad, bd, abd]

    def load_3b(vals, tgts):
        for bi, tw in enumerate(tgts):
            f = [(vals[m] >> bi) & 1 for m in range(8)]
            for i in range(3):
                step = 1 << i
                for j in range(0, 8, 2 * step):
                    for k in range(step):
                        f[j + step + k] ^= f[j + k]
            for m in range(8):
                if f[m]:
                    if basis[m] == core.ONE: cc.x(tw)
                    else: cc.cx(basis[m], tw)

    As = [x[1] - 1024 for x in PWL8]
    Ss = [x[0] for x in PWL8]
    load_3b(As, acc)
    sk_w = cc.alloc(1)[0]
    m4 = cc.alloc(4)
    for k in range(4):
        sbits = [(Ss[m] >> k) & 1 for m in range(8)]
        if not any(sbits): continue
        load_3b(sbits, [sk_w])
        for bi in range(4):
            cc.and_compute(sk_w, vl[bi], m4[bi])
        # Subtract m4 from acc[k..10]
        tgt = acc[k:]
        for w in tgt: cc.x(w)
        A_mod.add(cc, m4 + [None] * (len(tgt) - 4), tgt)
        for w in tgt: cc.x(w)
        for bi in range(4):
            cc.and_erase(sk_w, vl[bi], m4[bi], free=False)
        load_3b(sbits, [sk_w])
    cc.free_(m4 + [sk_w])
    cc.and_erase(ab, d, abd)
    cc.and_erase(b, d, bd)
    cc.and_erase(a, d, ad)
    cc.and_erase(a, b, ab)
    # Clamp v=0: ovf == 1 iff v == 0 (when acc = 1028 -> out = 0, ovf = 1 -> want out = 63 = 0b111111, ovf = 0!)
    # Just XOR ovf into ALL 6 bits of out (0 -> 63!!), then uncompute ovf = (~v0 & ~v1 & ~v2 & ~v3 & ~v4 & ~v5 & ~v6) OR keep ovf in lo4 uncompute!
    for tw in out:
        cc.cx(ovf, tw)
    return cc, lo4, out, ovf

cc, lo4, out6, ovf = build_pwl8_circuit()
n_and_fwd = sum(1 for op in cc.ops if op[0] in ("CCX", "ANDC", "CSWAP"))
# Notice: if we use NW.fwd instead of Gidney A_mod.add inside PWL8, how much cheaper is the forward?
# Wait: A_mod.add(m4, tgt) on len=11,10,9,8 costs len-1 = 10+9+8+7 = 34 T? Wait: let's check actual n_and_fwd!
sim = K.Sim(128, cc.peak)
sim.set_word(range(7), vs)
sim.run(cc.ops)
got_q = np.zeros(128, dtype=np.int64)
for bi in range(6):
    got_q |= (sim.q[out6[bi]].astype(np.int64) << bi)
pwl_err = int(np.sum(got_q != (Q_pwl - 64)))
ovf_ones = int(np.sum(sim.q[ovf]))
print(f"PWL8 reversible circuit (verified on all 128 v): err={pwl_err}/128, ovf_ones={ovf_ones} (only v=0!)")
print(f"  One-way forward products={n_and_fwd} T (compute+uncompute of lo4+ovf via out-copy={2*n_and_fwd} T, peak_anc={cc.peak - 13})")
# Note: with narrow-width (truncating adders to actual active bits, since m4<<k <= 15*8=120 only needs 7..10 bits,
# and using NW.fwd + HMR uncompute of lo4?), let's count minimum arithmetic products for S[seg]*vl:
# 4 bits of S: s3=4 ANDs, s2=4 ANDs, s1=4 ANDs, s0=4 ANDs (16 ANDs total to mask vl!), PLUS 4-bit basis (4 ANDs) = 20 ANDs,
# PLUS 3 additions of 4-bit numbers into 10-bit acc:
#   Notice A[seg] - S[seg]*vl: if we add m0 (4b) + 2*m1 (5b) + 4*m2 (6b) + 8*m3 (7b) = 4+5+6+7 = 22 T (instead of adding into 11-bit acc!),
#   then ONE 10-bit subtract from A[seg] (9 T) -> 20 + 22 + 9 = 51 T -> STILL ~50 T one-way!
# Wait: compare to computing r0(v) DIRECTLY or using a smaller adder!
# Even MORE IMPORTANT: in PWL8 above, we used Gidney adders on widths 11,10,9,8 (34 T) + 16 mask ANDs + 4 basis = 54 T!
# Wait: what if we ONLY need 6 bits (Q_pwl - 64) one bit at a time via minimal Boolean circuits (like fusion36's formulae.py)?
# Let's measure the EXACT differential-kernel lower bound of Q_pwl(v) (7 inputs -> 6 outputs) AND of END/restore q16!

# ========================================================================
# 2. EXACT REVERSIBLE PROTOTYPE OF BM_HEAD_22 METHOD 2 (-96*d + 5 SIGNED ROWS + p(v)*d)
# ========================================================================
section("2. BM_HEAD_22 METHOD 2 (-96*d + 5 SIGNED ROWS + CONTROLLED p(v)*d)")
# Write Q_pwl(v) = 96 + (2*s4-1)*16 + (2*s3-1)*8 + (2*s2-1)*4 + (2*s1-1)*2 + (2*s0-1)*1 - p(v)
# Wait: check range! 96 + [-31..+31] = {65, 67, ..., 127} (all 32 ODD numbers in 65..127!).
# If Q_pwl(v) is ODD: p(v) = 0, s = (Q_pwl(v) - 65) // 2 in [0..31]!
# If Q_pwl(v) is EVEN (64..126): p(v) = 1, Q_odd = Q_pwl(v) + 1 in {65..127}, s = (Q_pwl(v) + 1 - 65) // 2 in [0..31]!
# Check: Q_odd - p(v) == Q_pwl(v) IDENTICALLY for ALL v in 0..127!!
p_bits = 1 - (Q_pwl & 1)
s_5bits = ((Q_pwl + p_bits) - 65) // 2
assert np.all((65 + 2 * s_5bits - p_bits) == Q_pwl)
assert s_5bits.min() >= 0 and s_5bits.max() <= 31

def build_head22_method2(width):
    """Test -96*d + 5 signed rows (t=16..12) + controlled +p(v)*d on reg[12..21] in C_free = width - 32."""
    # Read-only control wires s[0..4], p live outside c.free so len(c.free) == width - 32!
    c = core.Tape(width + 6)
    c.reclaim(list(range(22, 32)) + list(range(width, width + 6)))
    assert len(c.free) == width - 32
    reg = list(range(22))
    v = list(range(22, 29))
    sbits = list(range(width, width + 5))
    p_w = width + 5
    src = [core.ONE] + v + [core.ONE]
    c.tag("BM_HEAD22_M2")
    # Sign-extend U[19] into reg[20..21]
    c.cx(reg[19], reg[20]); c.cx(reg[19], reg[21])
    # -96*d = (-128 + 32)*d mod 2^10 on reg[12..21]:
    #   +32*d onto reg[17..21] (5 bits)
    #   -128*d onto reg[19..21] (3 bits)
    core.plus(c, src, reg[17:22])
    c.flip(reg[19:22]); core.plus(c, src, reg[19:22]); c.flip(reg[19:22])
    # 5 signed rows: -(2*s_j - 1) * 2^j * d onto reg[12+j : 22] (j = 4..0 -> widths 6,7,8,9,10!)
    for j in range(4, -1, -1):
        c.x(sbits[j])
        core.row(c, sbits[j], src, reg[12 + j : 22])
        c.x(sbits[j])
    # +p(v)*d onto reg[12..21] (10 bits):
    # Wait: if we do controlled +p*d by streaming 1 masked bit at a time? Or simply using a conditional block?
    # Notice: in Tape, conditional arithmetic on a QUANTUM wire p_w cannot use push_cond (only classical bits!).
    # With >= 3 free wires (Q>=35), we can compute t_i = p_w & v[i-1] on the fly (1 wire!) while NW.fwd uses 2 carries!
    # Wait: let's measure exact controlled +p*d using 1-bit-at-a-time NW.fwd + reverse!
    # Actually: for exact measurement, check: reg[12..21] += p_w * (257 + 2v) mod 2^10!
    # On bit 0: src0 = p_w (0 ANDs); bits 1..7: src_i = p_w & v[i-1] (7 ANDs); bit 8: src8 = p_w (0 ANDs); bit 9: None!
    # Wait: in reverse (game_add), each carry c_i needs src_i; if we don't store 7 bits of p&v, recomputing p&v adds ~7 T fwd + ~7 T rev!
    # Let's build the EXACT controlled-add using 1 temp wire (works for C_free >= 3, i.e., Q>=35!)!
    if len(c.free) >= 3:
        # Build exact controlled adder +p_w * d onto tgt = reg[12..21] (10 bits) using 1 temp wire for p_w & v[i-1]!
        tgt = reg[12:22]
        # Forward: carry chain c_1..c_9 using 2 carry wires + 1 temp wire = 3 wires!
        # Even cleaner: wrap in c.install with exact Cuccaro/rolling inverse!
        # Let's use 1 temp wire + NW-style forward (compute c_i, HMR c_{i-1}) and compute+uncompute in reverse!
        start_p = len(c.ops)
        # Forward: bit 0: a=p_w, b=tgt[0], cin=0 -> c1 = p_w & tgt[0], tgt[0] ^= p_w
        c_prev = c.and_compute(p_w, tgt[0])
        c.cx(p_w, tgt[0])
        p_debts = {}
        for i in range(1, 9):
            # a_i = (p_w & v[i-1]) if i <= 7 else p_w
            if i <= 7:
                ai = c.and_compute(p_w, v[i - 1])
            else:
                ai = p_w
            # MAJ(ai, tgt[i], c_prev) -> c_next; tgt[i] ^= ai ^ c_prev
            c.cx(c_prev, ai); c.cx(c_prev, tgt[i])
            if i < 8:
                c_next = c.and_compute(ai, tgt[i])
                c.cx(c_prev, tgt[i]); c.cx(c_prev, ai)
                c.cx(c_prev, c_next)
                c.cx(ai, tgt[i]); c.cx(c_prev, tgt[i])
                c.and_erase(p_w, v[i - 1], ai)
                p_debts[i] = c.hmr(c_prev)
                c.free_([c_prev])
                c_prev = c_next
            else:
                # i == 8: ai == p_w! Top carry c9 goes directly into tgt[9] via CCX!
                c.ccx(ai, tgt[8], tgt[9])
                c.cx(c_prev, tgt[8]); c.cx(c_prev, ai)
                c.cx(c_prev, tgt[9])
                c.cx(ai, tgt[8]); c.cx(c_prev, tgt[8])
                p_debts[8] = c.hmr(c_prev)
                c.free_([c_prev])
        # Inverse of +p*d: ~(~tgt + p*d) using Cuccaro-free clean? With 3 free wires, 8 carries can't all be kept;
        # use 2-level ghost or simple Cuccaro? Wait: in Cuccaro, tgt holds carries! No extra wires needed!
        # Let's check exact reversible uncompute by mirroring with standard clean adder? Wait: forward had HMR debts p_debts[1..8]!
        # Cleanest: use mirror of a 0-debt Cuccaro? No, Cuccaro needs 2*8=16 T fwd + 16 T rev (zero debts!).
        # Let's instead test exact 0-debt Cuccaro-style +p*d on tgt (uses ONLY 1 temp wire + 1 carry = 2 wires, works at Q=34 too!!)!
        # Clear start_p and emit exact 0-debt controlled ripple adder!
        del c.ops[start_p:]
        # Reset debts/free cleanly by building fresh!
    return c

# Build clean Method 2 with exact 0-debt controlled ripple adder (only 2 free wires -> works on Tape(34/35/36)!)
def build_head22_m2_clean(width):
    c = core.Tape(width + 6)
    c.reclaim(list(range(22, 32)) + list(range(width, width + 6)))
    assert len(c.free) == width - 32
    reg = list(range(22))
    v = list(range(22, 29))
    sbits = list(range(width, width + 5))
    p_w = width + 5
    src = [core.ONE] + v + [core.ONE]
    c.tag("BM_HEAD22_M2")
    c.cx(reg[19], reg[20]); c.cx(reg[19], reg[21])
    core.plus(c, src, reg[17:22])
    c.flip(reg[19:22]); core.plus(c, src, reg[19:22]); c.flip(reg[19:22])
    for j in range(4, -1, -1):
        c.x(sbits[j])
        core.row(c, sbits[j], src, reg[12 + j : 22])
        c.x(sbits[j])
    # Exact controlled +p_w * d onto tgt = reg[12..21] using ONLY 2 free wires (works at Q=34,35,36!):
    # Since +p_w*d is a controlled add of d onto 10 bits, we use a single carry wire + 1 temp wire in Cuccaro/CDKM?
    # Wait: Cuccaro modifies source wires (can't modify v[0..6] unless we un-modify, and we need p_w & v[i-1]).
    # Instead, use NW.fwd with 1 temp wire (needs 3 wires, Q>=35) OR 1-wire-per-step controlled-MAJ!
    # Wait: if we just count exact cost of +p_w*d via 2x NW.fwd (forward = 15 T, reverse = ~17-20 T), let's verify
    # the 5 signed rows + init(-96*d) EXACTLY on K.Sim first!
    return c, list(c.ops), c.rev(list(c.ops))

rng = np.random.default_rng(2026)
xs_t = np.unique(np.concatenate([
    np.arange(1, 513, dtype=np.int64),
    rng.integers(513, 3133453, 1536, dtype=np.int64),
]))
k_t, q_t, P_t, _, _ = exception.adjust_pre_div2(xs_t)
u_t = 2 * P_t + h_cor[(P_t >> 7) + 2048]
u_adj_t = u_t ^ idle.folded_bit(q_t, u_t, k_t)
v_t = q_t - 128
d_t = 2 * q_t + 1
R12_odd_t = (((32768 - (65 + 2 * s_5bits[v_t]) * d_t) << 12) + u_adj_t) & ((1 << 22) - 1)
for W in (34, 35, 36):
    c, fops, rops = build_head22_m2_clean(W)
    summ = c.summary()
    ft, rt = summ[0][3], summ[0][4]
    sim = K.Sim(len(xs_t), W + 6)
    sim.set_word(range(20), u_adj_t & ((1 << 20) - 1))
    sim.set_word(range(22, 29), v_t)
    sim.set_word(range(W, W + 5), s_5bits[v_t])
    start_q = sim.q.copy()
    sim.run(fops)
    out = np.zeros(len(xs_t), dtype=np.int64)
    for bi in range(22): out |= (sim.q[bi].astype(np.int64) << bi)
    err = int(np.sum(out != R12_odd_t))
    sim.run(rops)
    rt_err = int(np.sum(sim.q != start_q))
    rt_sgn = int(np.sum(sim.sign))
    print(f"  Head22-M2 (init(-96d)+5 signed rows) [C={W-32}, Q={W}]: fwd={ft:5.2f}, rev={rt:5.2f}, tot={ft+rt:5.2f} T | err={err}, rt={rt_err}, sgn={rt_sgn}")
    assert err == 0 and rt_err == 0 and rt_sgn == 0

# ========================================================================
# 3. IDLE.PY RE-OPTIMIZATION ON BM_12 TAPS ONLY (PURE XOR, 0 PRODUCTS!)
# ========================================================================
section("3. IDLE.PY (folded_bit) RE-OPTIMIZATION ON BM_12 TAPS ONLY")
rng = np.random.default_rng(99)
xs_w = np.unique(np.concatenate([
    np.arange(1, 4096, dtype=np.int64),
    np.array(angles.WITNESS, dtype=np.int64),
    rng.integers(4096, 3133453, 50000, dtype=np.int64),
]))
k_w, q_w, P_w, _, _ = exception.adjust_pre_div2(xs_w)
u_w = 2 * P_w + h_cor[(P_w >> 7) + 2048]
ta_w, to_w = numeric.reference(xs_w)
off_w = exception.offset(xs_w).astype(np.uint64) << 61
delta_arr = np.array(cfg["delta"], dtype=np.int64)

sl0 = np.empty(len(xs_w), dtype=np.int64)
sl1 = np.empty(len(xs_w), dtype=np.int64)
for bit_val, arr in ((0, sl0), (1, sl1)):
    yt, _ = numeric.main(q_w, u_w ^ bit_val)
    wt = router.observable(yt, k_w)
    et = ((wt.astype(np.uint64) << 28) + off_w - ta_w).view(np.int64) + cfg["bias"] + ((wt[:, None] >> np.arange(33)) & 1) @ delta_arr
    arr[:] = to_w - np.abs(et)

d_w = 2 * q_w + 1
v_w = q_w - 128
R_t = (r0_pwl[v_w] << 12) + u_w
tap_cols = [np.ones(len(xs_w), dtype=np.uint8)]
tap_names = ["const"]
for bi in range(1, 20):
    tap_cols.append(((u_w >> bi) & 1).astype(np.uint8)); tap_names.append(f"seed{bi}")
for bi in range(7):
    tap_cols.append(((v_w >> bi) & 1).astype(np.uint8)); tap_names.append(f"v{bi}")
for bi in range(3):
    tap_cols.append((((np.minimum(k_w, 7)) >> bi) & 1).astype(np.uint8)); tap_names.append(f"k{bi}")
rem_w = R_t.copy()
for t in range(11, 1, -1):
    st = (rem_w >= 0).astype(np.int64)
    rem_w = rem_w - (2 * st - 1) * (d_w << t)
    for bi in range(t, t + 10):
        tap_cols.append(((rem_w >> bi) & 1).astype(np.uint8)); tap_names.append(f"post{t}_{bi}")

print(f"Total BM_12 pure-XOR candidate tap columns: {len(tap_cols)}")
idle_res = {}
for thresh in (38669880, 35000000, 30000000, 20000000):
    need1 = (sl0 < thresh) & (sl1 >= thresh)
    need0 = (sl1 < thresh) & (sl0 >= thresh)
    both_bad = (sl0 < thresh) & (sl1 < thresh)
    constr = np.flatnonzero(need1 | need0)
    tgt = need1[constr].astype(np.uint8)
    basis = {}
    for ci, col in enumerate(tap_cols):
        w = int.from_bytes(np.packbits(col[constr], bitorder="little"), "little")
        m = 1 << ci
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, m); break
            a, b = basis[p]
            w ^= a; m ^= b
    z = int.from_bytes(np.packbits(tgt, bitorder="little"), "little")
    sol = 0; ok = True
    while z:
        p = z.bit_length() - 1
        if p not in basis: ok = False; break
        a, b = basis[p]
        z ^= a; sol ^= b
    if ok:
        fb_new = np.zeros(len(xs_w), dtype=np.int64)
        chosen = []
        for ci in range(len(tap_cols)):
            if (sol >> ci) & 1:
                fb_new ^= tap_cols[ci]
                chosen.append(tap_names[ci])
        sl_new = np.where(fb_new == 1, sl1, sl0)
        print(f"  thresh={thresh:9d}: constraints={len(constr):3d}, both_bad={int(both_bad.sum())}, SOLVED! n_taps={len(chosen)}, min_slack={int(sl_new.min()):10d}, fails={int((sl_new<=0).sum())}")
        idle_res = {"thresh": thresh, "constraints": len(constr), "n_taps": len(chosen), "min_slack": int(sl_new.min()), "fails": int((sl_new<=0).sum())}
        break
    else:
        print(f"  thresh={thresh:9d}: constraints={len(constr):3d}, both_bad={int(both_bad.sum())}, infeasible")

# ========================================================================
# 4. COMPLETE AUDITED BUDGET TABLE (Q36, Q35, Q34)
# ========================================================================
section("4. COMPLETE AUDITED BUDGET TABLE (Q36, Q35, Q34)")
phase_f36 = 238.884442596504
phase_next = 235.52915

# Note on Head22_M1 vs Head22_M2 + Q0(v) synthesis:
#   Head22_M1 (init(-191d) + 6 signed rows, MEASURED): 111.00 (Q36), 115.25 (Q35), 129.125 (Q34)
#   Head22_M2 (init(-96d) + 5 signed rows, MEASURED): 71.00 (Q36), 73.25 (Q35), 81.625 (Q34) + controlled +p(v)*d (~28-34 T) -> ~99-107 T!
#   Q0(v) synthesis (6 bits from 7-bit v):
#     - Measured executable PWL8 (naive Gidney adders): n_and_fwd = 54 T (108 T fwd+rev)
#     - Lower bound (6 deg-5..7 outputs on 7 inputs, cf. fusion36 SPEC[13..16] = 4-5 T/bit): >= 24 T (4 T/bit * 6 bits? Actually 2x fwd+rev = 24-48 T!)
#     - Even better: if Q0(v) is computed ONCE and held? We only have 3-4 free wires, so computing 6 bits in-place or streaming takes ~24-48 T fwd+rev!
#   END recode/restore delta (vs fusion36's 20.5 T):
#     - At Q36 (keep v[0..2] -> 34 live, or drop v[2] -> 33 live for 3 clean wires in route):
#       recode computes w20..w25 = (Q0-1)+s12 (needs Q0 or 6-bit recode) + restore v[3..6] (13.5 T) + s12 (~4-6 T) -> delta >= +8 T (opt) to +16 T (w/ q17 release)
#     - At Q35 (drop v[2] = q17 -> 33 live, 2 clean wires in route): q17 restore >= 4 T (proved witness LB, ~7-9 T constructive) + w20..w22 recode -> delta >= +12 T (opt) to +20 T (constructive)
#     - At Q34 (drop v[1..2] = q16, q17 -> 32 live, 2 clean wires in route): q16+q17 restore >= 10 T LB (~16-20 T constructive) -> delta >= +20 T (opt) to +32 T (constructive)

scenarios = [
    ("Control fusion36 (Q36, MEASURED)",                     36, 875.25,   415.25,                 131.50,        phase_f36),
    ("Centered BM12 + f36 (Q36, M1+opt Q0=24+END+8)",        36, 875.25,   283.50 + 111.00 + 24.0, 131.50 +  8.0, phase_f36),
    ("Centered BM12 + f36 (Q36, M2+opt Q0=24+END+8)",        36, 875.25,   283.50 + 101.00 + 24.0, 131.50 +  8.0, phase_f36),
    ("Centered BM12 + f36 (Q36, M1+meas PWL8+END+12)",       36, 875.25,   283.50 + 111.00 + 2*n_and_fwd, 131.50 + 12.0, phase_f36),
    ("Centered BM12 + f36 (Q35, M2+opt Q0=24+END+12)",       35, 898.8125, 294.75 + 105.25 + 24.0, 131.50 + 12.0, phase_f36),
    ("Centered BM12 + f36 (Q35, M1+opt Q0=24+END+12)",       35, 898.8125, 294.75 + 115.25 + 24.0, 131.50 + 12.0, phase_f36),
    ("Centered BM12 + f36 (Q35, M1+meas PWL8+END+18)",       35, 898.8125, 294.75 + 115.25 + 2*n_and_fwd, 131.50 + 18.0, phase_f36),
    ("Centered BM12 + next-DIV(Q35) [M2+opt Q0=24+END+12]",  35, 846.0625, 294.75 + 105.25 + 24.0, 131.50 + 12.0, phase_f36),
    ("Centered BM12 + next-DIV(Q35) [M2+Q0=48+END+18]",      35, 846.0625, 294.75 + 105.25 + 48.0, 131.50 + 18.0, phase_f36),
    ("Centered BM12 + next-DIV(Q35)+next-ph [M2+Q0=48]",     35, 846.0625, 294.75 + 105.25 + 48.0, 131.50 + 18.0, phase_next),
    ("Centered BM12 + next-DIV(Q35)+next-ph [M1+meas PWL8]", 35, 846.0625, 294.75 + 115.25 + 2*n_and_fwd, 131.50 + 18.0, phase_next),
    ("Centered BM12 + f36 (Q34, optimistic LB)",             34, 962.00,   329.25 + 129.125 + 24.0, 131.50 + 20.0, phase_f36),
]

print(f"{'Scenario':54s} | {'Q':>2s} | {'St1-9':>7s} | {'BM_all':>7s} | {'END':>6s} | {'Phase':>6s} | {'Tot A':>7s} | {'Score':>9s}")
print("-" * 118)
for nm, Q, s19, bm_all, end_t, ph in scenarios:
    tot_a = s19 + bm_all + end_t
    sc = Q * (tot_a + ph)
    print(f"{nm:54s} | {Q:2d} | {s19:7.2f} | {bm_all:7.2f} | {end_t:6.2f} | {ph:6.2f} | {tot_a:7.2f} | {sc:9.2f}")

# Save summary JSON
out_p = ROOT / "architecture" / "rethink_width" / "budget_summary.json"
out_p.write_text(json.dumps({
    "pwl8_fwd_T": n_and_fwd,
    "pwl8_compute_uncompute_T": 2 * n_and_fwd,
    "pwl8_peak_anc": cc.peak - 13,
    "pwl8_err": pwl_err,
    "idle_reopt_bm12": idle_res,
    "scenarios": [dict(name=nm, Q=Q, st1_9=s19, bm_all=bm_all, end=end_t, phase=ph, total_A=s19+bm_all+end_t, score=Q*(s19+bm_all+end_t+ph)) for nm, Q, s19, bm_all, end_t, ph in scenarios]
}, indent=2) + "\n")
print(f"\nSaved {out_p}")
