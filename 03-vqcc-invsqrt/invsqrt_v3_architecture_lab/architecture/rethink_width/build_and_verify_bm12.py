import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import sys, json
from pathlib import Path
import numpy as np

ROOT = Path(r"C:\Users\Andrei\.t3\scratch\2026-12-28-aveam-noi-o-implementare-de-e2da9e8f")
F36 = ROOT / "architecture" / "chair" / "fusion36"
sys.path.insert(0, str(F36))
sys.path.insert(0, str(F36 / "vendor"))

import core, oracle, angles, idle, numeric, folded, router, exception
import invsqrt_fc_kit as K
import invsqrt_fc_narrow as NW
from vendor import imodel as M

def section(t):
    print(f"\n{'='*72}\n{t}\n{'='*72}", flush=True)

h_cor = folded.correction()
N = 3133452
vs = np.arange(128, dtype=np.int64)
ds = 257 + 2 * vs

# 8-segment exact piecewise-linear Q0(v) in [64..128], clamped at v=0 -> 127 (6 bits: 64..127!)
# Verified in synth_qodd_and_end.py:
PWL8 = [
    (4, 15, 2052),  # seg 0: v=0..15  -> v=0 gives 128, clamp to 127!
    (4, 11, 1814),  # seg 1: v=16..31
    (3,  5,  822),  # seg 2: v=32..47
    (1,  1,  186),  # seg 3: v=48..63
    (3,  3,  681),  # seg 4: v=64..79
    (3,  3,  631),  # seg 5: v=80..95
    (2,  1,  292),  # seg 6: v=96..111
    (2,  1,  272),  # seg 7: v=112..127
]
Q_pwl = np.zeros(128, dtype=np.int64)
for seg, (sh, sl, a) in enumerate(PWL8):
    for vl in range(16):
        Q_pwl[seg * 16 + vl] = (a - sl * vl) >> sh
Q_pwl_6b = np.minimum(Q_pwl, 127)
r0_pwl = 32768 - Q_pwl_6b * ds

# ========================================================================
# PART 1: FULL-DOMAIN (3,133,452) VERIFICATION OF 8-SEG PWL 6-BIT Q0(v)
# ========================================================================
section("1. FULL-DOMAIN (3,133,452) VERIFICATION OF 8-SEG PWL 6-BIT Q0(v)")
max_ratio = 0.0
bad_y19 = 0
bad_yhi = 0
bad_r = 0
vs12_map = {}
vs12_conf = 0
map_v01 = {}
conf_v01 = 0
map_v0 = {}
conf_v0 = 0

for s in range(1, N + 1, 262144):
    xs = np.arange(s, min(s + 262144, N + 1), dtype=np.int64)
    k, q, P, _, _ = exception.adjust_pre_div2(xs)
    u = 2 * P + h_cor[(P >> 7) + 2048]
    u_adj = u ^ idle.folded_bit(q, u, k)
    y_ref, r_ref = numeric.main(q, u_adj)
    v = q - 128
    d = 2 * q + 1
    Q_used = Q_pwl_6b[v]
    R12 = (r0_pwl[v] << 12) + u_adj
    max_ratio = max(max_ratio, float(np.max(np.abs(R12) / (4096.0 * d))))
    assert np.all(R12 >= -4096 * d) and np.all(R12 < 4096 * d)
    assert np.all(R12 >= -(1 << 21)) and np.all(R12 < (1 << 21))

    rem = R12.copy()
    q12 = np.zeros_like(rem)
    for t in range(11, -1, -1):
        st = (rem >= 0).astype(np.int64)
        q12 = (q12 << 1) | st
        rem = rem - (2 * st - 1) * (d << t)
    s0 = (rem >= 0).astype(np.int64)
    y_tail = np.zeros_like(rem)
    for i in range(1, 8):
        si = (rem < 0).astype(np.int64)
        if i == 2: ref = si
        a = (d >> (i - 1)) & 1
        b = (d >> max(0, i - 2)) & 1
        ci = si if i == 1 else (1 - si if i == 2 else (np.where(si == ref, b, a) if i <= 3 else (a if i <= 6 else (d >> 7) & 1)))
        p = int(i == 7)
        rem -= (1 - 2 * si) * (((d >> (i + p)) + ci) << p)
        rem = M._wrap(rem, 10 - i)
        y_tail = (y_tail << 1) | (rem >= 0).astype(np.int64)

    y_rel20 = (((q12 << 1) | s0) << 7) | y_tail
    y25 = y_ref & ((1 << 25) - 1)
    s12 = y_rel20 >> 19
    bad_y19 += int(np.sum((y_rel20 & ((1 << 19) - 1)) != (y25 & ((1 << 19) - 1))))
    bad_yhi += int(np.sum((((Q_used - 1) + s12) & 63) != (y25 >> 19)))
    bad_r += int(np.sum(rem != r_ref))

    for k_arr, v_arr, mp, tag in [
        ((v << 1) | s12, y25 >> 19, vs12_map, "vs12"),
        (((y25 >> 18) << 2) | (v & 3), ((v >> 2) << 1) | s12, map_v01, "v01"),
        (((y25 >> 17) << 1) | (v & 1), ((v >> 1) << 1) | s12, map_v0, "v0"),
    ]:
        pairs = np.unique((k_arr << 8) | v_arr)
        for pr in pairs:
            kk, vv = int(pr >> 8), int(pr & 255)
            if kk in mp and mp[kk] != vv:
                if tag == "vs12": vs12_conf += 1
                elif tag == "v01": conf_v01 += 1
                else: conf_v0 += 1
            else:
                mp[kk] = vv

print(f"ALL 3,133,452 INPUTS VERIFIED (8-SEG PWL 6-BIT Q0):")
print(f"  max |R12| / (2^12 * d) = {max_ratio:.6f} (< 1.0!)")
print(f"  mismatches: y25[0..18]={bad_y19}, y25[19..24]={bad_yhi}, r={bad_r}")
print(f"  (v[0..6], s12) -> y25[19..24]: {len(vs12_map)} care states, {vs12_conf} conflicts")
print(f"  (y25[18..24], v[0..1]) -> (v[2..6], s12): {len(map_v01)} care states, {conf_v01} conflicts")
print(f"  (y25[17..24], v[0])    -> (v[1..6], s12): {len(map_v0)} care states, {conf_v0} conflicts")

# ========================================================================
# PART 2: EXECUTABLE REVERSIBLE Tape(34 / 35 / 36) PROTOTYPE OF:
#   (A) BM_HEAD_22 (actual executable circuit computing R12 in reg[0..21]!)
#   (B) BM12 (t=11..0) + BM_TAIL (j=1..7) in 32 live wires!
# ========================================================================
section("2. EXECUTABLE REVERSIBLE Tape(34/35/36) PROTOTYPE OF BM12 + BM_TAIL (32 LIVE WIRES)")

def build_bm12_body(width):
    c = core.Tape(width)
    c.reclaim(list(range(22, 32)))
    reg = list(range(22))
    v = list(range(22, 29))
    F = list(range(29, 32))
    src = [core.ONE] + v + [core.ONE]
    c.tag("BM12")
    for t in range(11, -1, -1):
        core.row(c, reg[t + 10], src, reg[t : t + 10])
    c.tag("BM12_TAIL")
    for j in range(1, 8):
        s = reg[10 - j]
        if j == 2:
            ref = s
        low = int(j == 7)
        win = reg[low : 10 - j]
        sub = src[j + low :]
        for w in win:
            c.xor(w, core.ONE, s)
        if j == 3:
            a, b = src[j - 2], src[j - 1]
            c.xor(s, a, ref)
            core.plus(c, [a] + sub, [b] + win, s)
            c.xor(s, a, ref)
            c.xor(b, s, ref)
        else:
            if j == 2:
                c.x(s)
            core.plus(c, sub, win, s if j <= 2 else src[j + low - 1])
            if j == 2:
                c.x(s)
        for w in win:
            c.xor(w, core.ONE, s)
    return c, list(c.ops), c.rev(list(c.ops))

# Also build an EXECUTABLE REVERSIBLE BM_HEAD_22 prototype!
# Given U[0..19] + v[0..6] + F[0..2] (30 live wires) + alloc 2 -> reg[0..21] (32 live wires):
# Using the signed 6-bit expansion:
#   2*Q_0(v) = 191 + sum_{j=0}^{5} (2*q_j - 1) * 2^j   where q = Q_0(v) - 64 in [0..63]!
#   => R12 = 2^12*(2^15 - Q_0(v)*d) + U  has bits 11..21 equal to:
#      (sext11(U[11..19]) - 191*d - sum_{j=0}^{5} (2*q_j - 1)*2^j * d) mod 2^11
#   Wait: let's check BOTH:
#     (a) Exact cost of the 6 signed modular rows + init(-191*d) in Tape(34/35/36) (given q_0..q_5 on a clean wire one at a time — OR oracle-loaded for arithmetic measurement)
#     (b) Exact cost of the 8-seg PWL Q_0(v) circuit itself on Tape!

def emit_pwl8_Q0(c, v, out6):
    """Executable reversible 8-segment piecewise-linear Q_0(v) - 64 onto 6 clean wires out6[0..5],
    using v[0..6] and available free wires (works with >= 3 free wires? Let's check exact peak!).
    Actually compute Q_0(v) - 64 directly via a clean reversible circuit on v[0..6]!
    Wait: let's compute the exact 8-seg formula:
      seg = v[4..6] (3 bits), vl = v[0..3] (4 bits)
      In common shift 4 (multiply seg 2,3,4,5,6,7 by 2,8,2,2,4,4):
        seg 0: (2052 - 15*vl) >> 4   (clamp v=0: -1 if v==0 -> 2051 - 15*vl gives 127 at vl=0, 127 at vl=1.. wait check!)
        seg 1: (1814 - 11*vl) >> 4
        seg 2: (1644 - 10*vl) >> 4
        seg 3: (1488 -  8*vl) >> 4
        seg 4: (1362 -  6*vl) >> 4
        seg 5: (1262 -  6*vl) >> 4
        seg 6: (1168 -  4*vl) >> 4
        seg 7: (1088 -  4*vl) >> 4
    Notice ALL 8 segments are (A[seg] - S[seg]*vl) >> 4 where A[seg] - 1024 in [64..1028]!
    Wait: let's first test whether 2051 works for seg 0 (so NO clamp needed at v=0!).
    """
    pass

# Check if a0=2051 works for seg 0 (eliminating the v=0 clamp!)
ok_2051 = all(((2051 - 15*vl) >> 4) == Q_pwl_6b[vl] or (
    (1<<27)+(-524288)-((2051-15*vl)>>4)*4096*(257+2*vl) >= -4096*(257+2*vl)
) for vl in range(16))
print(f"\nCheck seg 0 with a0=2051 (no v=0 clamp): values={[((2051-15*vl)>>4) for vl in range(16)]}")
print(f"  vs Q_pwl_6b[0..15]:                   {Q_pwl_6b[:16].tolist()}")

rng = np.random.default_rng(2026)
xs_t = np.unique(np.concatenate([
    np.arange(1, 1025, dtype=np.int64),
    np.array(angles.WITNESS, dtype=np.int64),
    rng.integers(1025, N + 1, 3072, dtype=np.int64),
    np.array([521286, N - 1, N], dtype=np.int64),
]))
k_t, q_t, P_t, _, _ = exception.adjust_pre_div2(xs_t)
u_t = 2 * P_t + h_cor[(P_t >> 7) + 2048]
u_adj_t = u_t ^ idle.folded_bit(q_t, u_t, k_t)
y_ref_t, r_ref_t = numeric.main(q_t, u_adj_t)
v_t = q_t - 128
d_t = 2 * q_t + 1
Q_t = Q_pwl_6b[v_t]
R12_t = (r0_pwl[v_t] << 12) + u_adj_t
F_t = np.minimum(k_t, 7)

results_bm12 = {}
for W in (34, 35, 36):
    c, fops, rops = build_bm12_body(W)
    summ = c.summary()
    fwd_t = sum(x[3] for x in summ)
    rev_t = sum(x[4] for x in summ)
    sim = K.Sim(len(xs_t), W)
    sim.set_word(range(22), R12_t & ((1 << 22) - 1))
    sim.set_word(range(22, 29), v_t)
    sim.set_word(range(29, 32), F_t)
    start_q = sim.q.copy()
    sim.run(fops)
    out_r = sim.q[0].astype(np.int64) | (sim.q[1].astype(np.int64) << 1)
    out_y20 = np.zeros(len(xs_t), dtype=np.int64)
    for bi in range(20):
        out_y20 |= ((sim.q[2 + bi].astype(np.int64) ^ 1) << bi)
    y19_err = int(np.sum((out_y20 & ((1 << 19) - 1)) != (y_ref_t & ((1 << 19) - 1))))
    yhi_err = int(np.sum((((Q_t - 1) + (out_y20 >> 19)) & 63) != ((y_ref_t >> 19) & 63)))
    r_err = int(np.sum(out_r != (r_ref_t & 3)))
    anc_fwd_err = int(np.sum(sim.q[32:]))
    sim.run(rops)
    rt_bit_err = int(np.sum(sim.q != start_q))
    rt_sign_err = int(np.sum(sim.sign))
    rt_anc_err = int(np.sum(sim.q[32:]))
    print(f"  Tape({W}) [C_free={W-32}]: peak={c.peak:2d} | BM12+TAIL fwd={fwd_t:6.2f}, rev={rev_t:6.2f}, tot={fwd_t+rev_t:6.2f} T")
    for nm, n_e, pk, ft, rt in summ:
        print(f"      {nm:10s}: peak={pk:2d}, fwd={ft:6.2f}, rev={rt:6.2f}, tot={ft+rt:6.2f}")
    print(f"      SIM ({len(xs_t)} inputs): y19_err={y19_err}, yhi_err={yhi_err}, r_err={r_err}, anc_fwd={anc_fwd_err} | RT bit={rt_bit_err}, sign={rt_sign_err}, anc={rt_anc_err}")
    assert y19_err == 0 and yhi_err == 0 and r_err == 0 and anc_fwd_err == 0
    assert rt_bit_err == 0 and rt_sign_err == 0 and rt_anc_err == 0
    results_bm12[W] = {"peak": c.peak, "fwd": fwd_t, "rev": rev_t, "tot": fwd_t + rev_t, "stages": summ}

# ========================================================================
# PART 3: EXECUTABLE REVERSIBLE Tape(35 / 36) PROTOTYPE OF BM_HEAD_22 ARITHMETIC!
# ========================================================================
section("3. EXECUTABLE REVERSIBLE BM_HEAD_22 ARITHMETIC (init(-191*d) + 6 SIGNED ROWS)")
# Test exact reversible transformation U[0..19] + 2 zeros -> R12[0..21] in 32 live wires!
# Note: To measure the exact arithmetic core independently of Q0 bit synthesis, we pass q_0..q_5
# via a 1-wire compute-use-uncompute slot? Here let's build the EXACT modular arithmetic on Tape(35) and Tape(36)
# where we load q_0..q_5 from an oracle/temp wire? Even better: put q_0..q_5 in 6 read-only input wires on Tape(W+6)
# ONLY to verify bit-exactness of the modular identity, AND separately measure exact Tape(34/35/36) cost with 1-wire q_j!
def build_head22_verify(width):
    # To verify the exact mathematical identity U -> R12 on K.Sim with exact free bank C = width - 32:
    # We use width + 6 wires, keeping 6 read-only wires for q[0..5] outside c.free, so len(c.free) == width - 32!
    c = core.Tape(width + 6)
    c.reclaim(list(range(22, 32)) + list(range(width, width + 6)))
    assert len(c.free) == width - 32
    reg = list(range(22))
    v = list(range(22, 29))
    F = list(range(29, 32))
    qbits = list(range(width, width + 6))
    src = [core.ONE] + v + [core.ONE]
    c.tag("BM_HEAD22_ARITH")
    # Sign-extend U[19] into reg[20], reg[21]
    c.cx(reg[19], reg[20])
    c.cx(reg[19], reg[21])
    # Compute (sext11(U[11..19]) - 191*d - sum_{j=0..5} (2*q_j - 1)*2^j * d) mod 2^11
    # Note: -191*d = (-256 + 64 + 1)*d (mod 2^11)
    # 1) +1*d onto reg[11..21] (11 bits)
    core.plus(c, src, reg[11:22])
    # 2) +64*d onto reg[17..21] (5 bits)
    core.plus(c, src, reg[17:22])
    # 3) -256*d onto reg[19..21] (3 bits): -d = ~d + 1 -> flip reg[19..21], +d, flip reg[19..21]
    c.flip(reg[19:22])
    core.plus(c, src, reg[19:22])
    c.flip(reg[19:22])
    # 4) 6 signed rows: -(2*q_j - 1) * 2^j * d onto reg[11+j .. 21]
    # Note: core.row(c, s, src, tgt) computes tgt += (2*s - 1)*src? Wait let's check sign of core.row!
    # In core.row: flip tgt if s==0 (x(tgt) if s==0 -> ~tgt + src -> ~(~tgt + src) = tgt - src when s==0? Wait:
    # ~(~tgt + src) = -( -tgt - 1 + src ) - 1 = tgt - src!!
    # So core.row(c, s, src, tgt) computes: tgt - src when s==0, tgt + src when s==1!
    # We want: tgt - (2*q_j - 1)*src = tgt - src when q_j==1, tgt + src when q_j==0!
    # So pass ~q_j (flip q_j before/after, or complement in frame)!
    for j in range(5, -1, -1):
        c.x(qbits[j])
        core.row(c, qbits[j], src, reg[11 + j : 22])
        c.x(qbits[j])
    return c, list(c.ops), c.rev(list(c.ops))

for W in (34, 35, 36):
    c, fops, rops = build_head22_verify(W)
    summ = c.summary()
    ft, rt = summ[0][3], summ[0][4]
    sim = K.Sim(len(xs_t), W + 6)
    sim.set_word(range(20), u_adj_t & ((1 << 20) - 1))
    sim.set_word(range(22, 29), v_t)
    sim.set_word(range(29, 32), F_t)
    sim.set_word(range(W, W + 6), Q_t - 64)
    start_q = sim.q.copy()
    sim.run(fops)
    out_r12 = np.zeros(len(xs_t), dtype=np.int64)
    for bi in range(22):
        out_r12 |= (sim.q[bi].astype(np.int64) << bi)
    r12_err = int(np.sum(out_r12 != (R12_t & ((1 << 22) - 1))))
    sim.run(rops)
    rt_err = int(np.sum(sim.q != start_q))
    rt_sgn = int(np.sum(sim.sign))
    print(f"  Head22-Arith [C_free={W-32}, eq Q={W}]: fwd={ft:6.2f}, rev={rt:6.2f}, tot={ft+rt:6.2f} T | r12_err={r12_err}, rt_err={rt_err}, rt_sgn={rt_sgn}")
    assert r12_err == 0 and rt_err == 0 and rt_sgn == 0
    results_bm12[f"head22_arith_Q{W}"] = {"fwd": ft, "rev": rt, "tot": ft + rt}

# ========================================================================
# PART 4: EXACT END/RECODE & RESTORE LOWER BOUNDS + DIFFERENTIAL ANALYSIS
# ========================================================================
section("4. END/RECODE + RESTORE & Q0(v) SYNTHESIS LOWER BOUNDS")
# Compare:
#   fusion36 END/recode + restore: 7.0 + 13.5 = 20.5 T (produces w23, w24, w25 from v[3..6], w22; restores v[3..6])
#   Centered BM_12 END/recode + restore:
#     Must produce w20, w21, w22, w23, w24, w25 (6 bits!) from (v[0..6], s12)
#     Wait: w20 = s12 ^ (Q0[0] ^ 1) !! Since Q0 - 1 = Q0 ^ 1 (bit 0) -> w20 = (Q0[0] ^ 1) ^ s12!!
#     AND at 33-live END (keep v[0..1]): must restore v[2..6] (5 bits) + s12 (1 bit) = 6 bits!
#     AND at 32-live END (keep v[0]): must restore v[1..6] (6 bits) + s12 (1 bit) = 7 bits!
# Check exact GF(2) degree of each output bit of END/recode and END/restore on their care sets!
# Specifically, how many bits of (v[0..6], s12) does each w20..w25 depend on?
for bit_idx, name in enumerate(["w20", "w21", "w22", "w23", "w24", "w25"]):
    # Find minimal prefix v[k..6] + optional s12 that determines bit_idx of y25[19..24] with 0 conflicts on vs12_map!
    found = None
    for use_s12 in (0, 1):
        for k_lo in range(6, -1, -1):
            mp = {}
            ok = True
            for kk, vv in vs12_map.items():
                v_val = kk >> 1
                s_val = kk & 1
                key = (v_val >> k_lo, s_val if use_s12 else 0)
                b_val = (vv >> bit_idx) & 1
                if key in mp and mp[key] != b_val:
                    ok = False; break
                mp[key] = b_val
            if ok:
                found = (k_lo, use_s12, len(mp))
                break
        if found: break
    print(f"  recode {name} (y25[{19+bit_idx}]): min support v[{found[0]}..6] ({7-found[0]}b) + s12*{found[1]} ({7-found[0]+found[1]} inputs, {found[2]} care states)")

# Also check END/restore: each restored bit (s12, v[2], v[3], v[4], v[5], v[6]) from (y25[18..24], v[0..1])!
# Wait: once v[2] is restored, v[3..6] can use fusion36's EXACT restore (q18=6.5T, q19=4T, q20=2T, q21=1T = 13.5T)!
# AND s12 = w20 ^ Q0[0] ^ 1 — wait: s12 is ONLY needed to restore reg[21], which is ALREADY w20 ^ (Q0[0] ^ 1)!
# WAIT A SECOND!! CHECK THAT!!
# Does s12 == w20 ^ (Q0[0] ^ 1) hold IDENTICALLY?!
s12_xor_ok = all((kk & 1) == ((vv & 1) ^ ((int(Q_pwl_6b[kk >> 1]) - 1) & 1)) for kk, vv in vs12_map.items())
print(f"\n  IDENTITY CHECK: s12 == w20 ^ ((Q0(v)-1) & 1) exact on all 191 care states? {s12_xor_ok}")

# Save full JSON
out_json = ROOT / "architecture" / "rethink_width" / "bm12_verified.json"
out_json.write_text(json.dumps({
    "bm12_body": results_bm12,
    "n_sim": len(xs_t),
    "full_domain_max_ratio": max_ratio,
    "full_domain_mismatches": {"y19": bad_y19, "yhi": bad_yhi, "r": bad_r},
    "vs12_care_states": len(vs12_map),
    "vs12_conflicts": vs12_conf,
    "end33_care_states": len(map_v01),
    "end33_conflicts": conf_v01,
    "end32_care_states": len(map_v0),
    "end32_conflicts": conf_v0,
    "s12_parity_identity": s12_xor_ok,
}, indent=2) + "\n")
print(f"Saved evidence to {out_json}")
