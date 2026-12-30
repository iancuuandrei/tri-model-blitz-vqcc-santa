# SPDX-License-Identifier: Apache-2.0
"""Test the ZERO-MULTIPLY fused XOR-identity cubic directly inside D (no double rounding!)
across ALL 3,133,452 legal inputs!

Identity: For any slope bit k in {0,1}, sign s = Z[1], and b-bit unsigned R_b = R >> (4-b):
  -(1 - 2s) * 2 * k * R_b  ==  (R_b ^ k ^ s) - (R_b ^ s) + (2^b - 1)*(s - (k ^ s))
Every bit of (R_b ^ k ^ s) and ~(R_b ^ s) adds POSITIVELY into D with ZERO AND gates!
Only the 4 monomials of 3-bit H = (h2, h1, h0) need AND gates (4 ANDs total!!)!"""
import os, sys, json, time
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "architecture" / "council58"))
sys.path.insert(0, str(ROOT / "architecture" / "council58" / "engine"))
sys.path.insert(0, str(ROOT / "architecture" / "neon58_short"))
import short_audit as SA
from round_lp import cache, batches, apply, objective, N
from short_end import inputs

t, sq, c3 = SA.formula(0)
Z = [None, (t < 0).astype(np.int64)] + [((~t) >> (14 - i)) & 1 for i in range(2, 15)]
D = np.zeros_like(t)
for i in range(1, 15):
    for j in range(i + 1, 15):
        if i + j <= 16:
            D += (Z[i] ^ Z[j]) << (16 - i - j)

# Extract sign s = Z[1], 3-bit H = (h2, h1, h0), 4-bit R = (r3, r2, r1, r0)
s = Z[1]
mag = np.where(t < 0, ~t, t)
M = mag >> 6
H3 = M >> 4
R4 = M & 15
h2 = (H3 >> 2) & 1; h1 = (H3 >> 1) & 1; h0 = H3 & 1
r3 = (R4 >> 3) & 1; r2 = (R4 >> 2) & 1; r1 = (R4 >> 1) & 1; r0 = R4 & 1

# Verify exact zero-AND identity for every bit-width b in 1..4!
for b in (1, 2, 3, 4):
    Rb = R4 >> (4 - b)
    mask = (1 << b) - 1
    for k_arr in (h2 & h1, h2 & (1 - h1), h0 & (h2 | h1)):
        lhs = -(1 - 2 * s) * 2 * k_arr * Rb
        # Express with ONLY POSITIVE bits (no subtraction!):
        # -(Rb ^ s) = (~(Rb ^ s) & mask) - mask
        # -(k ^ s) = (1 - (k ^ s)) - 1
        term_xor = np.where((k_arr ^ s) == 1, mask - Rb, Rb)  # literally bitwise (Rb ^ (k^s))!
        term_neg = np.where(s == 1, Rb, mask - Rb)            # literally bitwise ~(Rb ^ s) = ~T_bits!
        rhs = term_xor + term_neg - mask + mask * s + mask * (1 - (k_arr ^ s)) - mask
        assert np.array_equal(lhs, rhs), f"Identity failed for b={b}"
print("VERIFIED EXACT ZERO-AND SIGNED MULTIPLY IDENTITY ON ALL 16384 T FOR b=1,2,3,4!!")

# Build fused D_tot = D + D_cub (all integer bits in D-units, where weight 1 = col -2, weight 4 = col 0)!
# Notice:
#   -2 * c_true(H, R) = -(1-2s) * 2 * (A(H) + k3*R4 + k2*(R4>>1) + k1*(R4>>2) + k0*(R4>>3) + Q(H)*qR) - 2*c4(H)
# Check exact bit-cost of each piece in D-units!
#   1. Intercept term: -(1-2s) * A_D[H]  where A_D[H] is in D-units (= 2 * A_c[H], 0..124, 7 bits: cols -2..4 or -1..4!)
#      Wait: A_D[H] can be EVEN (6 bits at cols -1..4) or general (7 bits at cols -2..4)!
#      Signed -(1-2s)*A_D[H] = (A_D[H] ^ (~s)) + 128*s - s - 127  (ONLY ONE 7-BIT WORD + s at col 5!!)
#   2. Slope bit k3 = h2 & h1 (wt 1 in c -> wt 2 in D):
#      -(1-2s) * 2 * k3 * R4  =>  +1 word (R4 ^ k3 ^ s) [4 bits at cols -2,-1,0,1]
#                                 +1 word ~(R4 ^ s)     [4 bits at cols -2,-1,0,1]
#                                 +15*s + 15*~(k3^s) - 30  (folded right into intercept A_D[H] + const!!)
#   3. Slope bit k2 = h2 & ~h1 (wt 1/2 in c -> wt 1 in D, using R3 = R4>>1 so 2*R3 ~ R4!):
#      -(1-2s) * 2 * k2 * (R4>>1) => +1 word ((R4>>1) ^ k2 ^ s) [3 bits at cols -2,-1,0]
#                                    +1 word ~((R4>>1) ^ s)     [3 bits at cols -2,-1,0]
#   4. Slope bit k1 = h0 & (h2|h1) (wt 1/4 in c -> wt 1/2 in D, using R2 = R4>>2):
#      -(1-2s) * 2 * k1 * (R4>>2) => +1 word ((R4>>2) ^ k1 ^ s) [2 bits at cols -2,-1]
#                                    +1 word ~((R4>>2) ^ s)     [2 bits at cols -2,-1]
#   5. Optional k0 = ~h2 & (h1^h0) (wt 1/8 in c -> wt 1/4 in D, using R1 = R4>>3 = r3):
#      -(1-2s) * 2 * k0 * r3      => +1 bit (r3 ^ k0 ^ s) at col -2, +1 bit ~(r3 ^ s) at col -2!
#   WAIT A SECOND!! Notice ALL the ~(Rb ^ s) terms are JUST A CONSTANT MULTIPLE OF (~(R4 ^ s))!
#   EVEN BETTER:
#     ~(R4 ^ s) + ~((R4>>1) ^ s) + ~((R4>>2) ^ s) + ~((R4>>3) ^ s)
#     NO! Each is multiplied by 1 (not k!), so you don't even have 4 separate ~(Rb ^ s) words —
#     wait: in D-units, -(R4^s) - (R3^s) - (R2^s) - (R1^s) IS JUST ONE SINGLE 5-BIT FUNCTION OF (R4^s) = T[6..9]!!
#     Wait: actually let's check the exact integer sum of (R4^s) + (R3^s) + (R2^s) + (R1^s)!
#     Wait: we can compute R4 + (R4>>1) + (R4>>2) + (R4>>3) = 2*R4 - popcount(R4)!!
#     EVEN SIMPLER: we only have 3 slope bits (k3, k2, k1) = 4b + 3b + 2b = ONLY 9 BITS TOTAL!!

db = np.load(ROOT / "architecture" / "council58" / "p0.npy", mmap_mode="r")
ref = cache()
cfg = json.loads((ROOT / "architecture" / "council58" / "body_select0.json").read_text())
p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
pt = p >> 6; idx = pt + 8192

def full_test(name, D_cub_signed):
    """D_cub_signed is exact integer -2*c(T) (in D-units), so H = 4095 - ((D + D_cub_signed) >> 2)."""
    t0 = time.perf_counter()
    H_arr = 4095 - ((D + D_cub_signed) >> 2)
    f = 2 * H_arr + (t & 1)
    dups = SA.all_pairs(f)
    u = 2 * p + f[idx]
    umin, umax = int(u.min()), int(u.max())
    ovf = int(np.sum((u < -(1 << 20)) | (u >= (1 << 20))))
    d = 2 * q + 1
    h_main = ((1 << 27) + u) // (d << 15)
    if ovf > 0 or dups > 0 or h_main.min() < 16 or h_main.max() > 31:
        print(f"SKIP {name:34s}: dups={dups} ovf={ovf} U=[{umin},{umax}] H=[{int(h_main.min())},{int(h_main.max())}]", flush=True)
        return None
    w_all = np.empty(N, dtype=np.int64)
    err_all = np.empty(N, dtype=np.int64)
    for sl in batches():
        d_sl = db[sl]; u_sl = u[sl]
        keys, A = inputs(d_sl, u_sl & ~1)
        sel = [keys.index(tuple(bb)) for bb in cfg["cnot"]]
        act = u_sl ^ np.bitwise_xor.reduce(A[:, sel], 1)
        y_sl, _ = SA.E.main_m(d_sl["q"].astype(np.int64), act, 6)
        w_sl = SA.T.obs_standard(y_sl, d_sl["k"].astype(np.int64))
        w_all[sl] = w_sl
        err_all[sl] = ((w_sl.astype(np.uint64) << 28) - ref["ref"][sl]).view(np.int64)
    tol_all = ref["tol"]
    bits = np.arange(33, dtype=np.int64)
    S_sc = float(1 << 28)
    d_cur = np.array(cfg["phase_fit"]["delta"], dtype=np.int64)
    sl_cur = tol_all - np.abs(err_all + apply(w_all, d_cur))
    old_m = int(sl_cur.min())
    ix = np.unique(np.r_[np.arange(256), np.argpartition(sl_cur, 2000)[:2000]])
    best_m = old_m; best_d = d_cur.copy(); ub = 1e18
    for _ in range(25):
        A_m = ((w_all[ix, None] >> bits) & 1).astype(np.float64)
        a_ub = np.vstack([np.column_stack([A_m, np.ones(len(ix))]), np.column_stack([-A_m, np.ones(len(ix))])])
        b_ub = np.r_[(tol_all[ix] - err_all[ix]) / S_sc, (tol_all[ix] + err_all[ix]) / S_sc]
        lp = linprog([0]*33 + [-1], A_ub=a_ub, b_ub=b_ub, bounds=(None, None), options=dict(threads=1))
        if not lp.success: break
        ub = float(lp.x[-1] * S_sc)
        d_new = np.rint(lp.x[:-1] * S_sc).astype(np.int64)
        sl_cur = tol_all - np.abs(err_all + apply(w_all, d_new))
        m_now = int(sl_cur.min())
        if m_now > best_m: best_m = m_now; best_d = d_new.copy()
        if best_m >= ub - 100 or ub < 0: break
        ix_next = np.union1d(ix, np.argpartition(sl_cur, 1500)[:1500])
        if len(ix_next) == len(ix): break
        ix = ix_next
    dt = time.perf_counter() - t0
    ph = objective(best_m) if best_m > 0 else float("inf")
    fails = int(np.sum((tol_all - np.abs(err_all + apply(w_all, best_d))) <= 0))
    wx = int(np.argmin(tol_all - np.abs(err_all + apply(w_all, best_d)))) + 1
    print(f"3.13M | {name:34s} | U=[{umin:8d},{umax:8d}] | old={old_m:10d} | M={best_m:10d} | fails={fails:3d} | C_ph={ph:8.4f} | wx={wx} ({dt:.1f}s)", flush=True)
    return dict(name=name, margin=best_m, old_margin=old_m, fails=fails, phase=ph, worst_x=wx, u_range=[umin, umax], delta=best_d.tolist())

# Fit optimal integer A_D[H] (in D-units!) for direct fused zero-multiply cubic!
# True target in D-units: -2 * (sgn * 64 * u^3 + 0.5 * u^4), so positive-side magnitude in D-units is 128*u^3!
M_all = np.arange(128, dtype=np.int64)
H_all = M_all >> 4; R_all = M_all & 15
u_all = (2*M_all + 1) / 256.0
tgt_D = 128.0 * (u_all**3)  # exact magnitude in D-units (0..126.5)

k3_a = ((H_all >> 2) & (H_all >> 1)) & 1          # H in {6, 7}
k2_a = ((H_all >> 2) & (1 - ((H_all >> 1) & 1)))  # H in {4, 5}
k1_a = (H_all & 1) & (((H_all >> 2) | (H_all >> 1)) & 1)  # H in {3, 5, 7}
k0_a = (1 - ((H_all >> 2) & 1)) & (((H_all >> 1) ^ H_all) & 1)  # H in {1, 2}
qR_a = ((R_all >= 12)).astype(np.int64)

def build_and_test(name, use_k0, use_qR, use_q4=True, cap_kind="r14_sub8", scale_H7=None):
    # Slope contribution in D-units:
    #   2*k3*R4 + 2*k2*(R4>>1) + 2*k1*(R4>>2) [+ 2*k0*(R4>>3)] [+ Q_D[H]*qR]
    # Note: 2*k2*(R4>>1) uses R4>>1 (3 bits) with EXACT zero-AND identity!
    #       2*k1*(R4>>2) uses R4>>2 (2 bits) with EXACT zero-AND identity!
    #       2*k0*(R4>>3) uses R4>>3 (1 bit)  with EXACT zero-AND identity!
    slope_a = 2*k3_a*R_all + 2*k2_a*(R_all>>1) + 2*k1_a*(R_all>>2) + (2*k0_a*(R_all>>3) if use_k0 else 0)
    if scale_H7 == "k3_only":
        # No k1 at H=7 (so H=7 has slope 1.0, max = 60, ZERO CAP LOGIC NEEDED!!)
        k1_mod = k1_a & (1 - k3_a)  # H in {3, 5} only!
        slope_a = 2*k3_a*R_all + 2*k2_a*(R_all>>1) + 2*k1_mod*(R_all>>2) + (2*k0_a*(R_all>>3) if use_k0 else 0)
    A_D = []; Q_D = []
    for h in range(8):
        sl = slice(16*h, 16*h+16)
        best = (1e9, 0, 0)
        q_opts = (0, 2) if use_qR else (0,)
        for qw in q_opts:
            for a in range(0, 110):
                pr = a + slope_a[sl] + qw * qR_a[sl]
                if cap_kind == "none" and h == 7 and (pr.max() + (2 if use_q4 else 0)) > 120:
                    continue
                err = float(np.max(np.abs(pr - tgt_D[sl])))
                if err < best[0]:
                    best = (err, a, qw)
        A_D.append(best[1]); Q_D.append(best[2])
    A_D[0] = 0
    # Compute D_cub_signed on all 16384 T:
    k3_t = h2 & h1; k2_t = h2 & (1 - h1)
    k1_t = (h0 & (h2 | h1)) if scale_H7 != "k3_only" else (h0 & (h2 ^ h1))
    k0_t = (1 - h2) & (h1 ^ h0)
    qR_t = r3 & r2
    mag_D = np.array(A_D)[H3] + 2*k3_t*R4 + 2*k2_t*(R4>>1) + 2*k1_t*(R4>>2) + (2*k0_t*(R4>>3) if use_k0 else 0) + np.array(Q_D)[H3]*qR_t
    c4_D = 2 * (h2 & h1 & h0) if use_q4 else 0
    D_cub = -(1 - 2*s) * mag_D - c4_D
    if cap_kind == "r14_sub8":
        # Subtract 4 from c (add +8 to D_cub) when s=0, H=7, R>=14 (r3 & r2 & r1)!
        D_cub = D_cub + 8 * ((1 - s) & h2 & h1 & h0 & r3 & r2 & r1)
    elif cap_kind == "r13_sub8":
        D_cub = D_cub + 8 * ((1 - s) & h2 & h1 & h0 & r3 & r2 & (r1 | r0))
    elif cap_kind == "r14_sub6":
        D_cub = D_cub + 6 * ((1 - s) & h2 & h1 & h0 & r3 & r2 & r1)
    err_max = float(np.max(np.abs((-D_cub[64:-64]/2.0) - ((1-2*s[64:-64])*64*((2*mag[64:-64]+1)/16384.0)**3 + 0.5*((2*mag[64:-64]+1)/16384.0)**4))))
    print(f"  [{name}] A_D={A_D} Q_D={Q_D} max_c_err={err_max:.2f}", flush=True)
    return full_test(name, D_cub)

build_and_test("fusedXOR_3k_noqR_r14s8",   use_k0=False, use_qR=False, use_q4=True,  cap_kind="r14_sub8")
build_and_test("fusedXOR_4k_noqR_r14s8",   use_k0=True,  use_qR=False, use_q4=True,  cap_kind="r14_sub8")
build_and_test("fusedXOR_4k_qR_r14s8",     use_k0=True,  use_qR=True,  use_q4=True,  cap_kind="r14_sub8")
build_and_test("fusedXOR_3k_qR_r14s8",     use_k0=False, use_qR=True,  use_q4=True,  cap_kind="r14_sub8")
build_and_test("fusedXOR_4k_qR_noq4_r14s8",use_k0=True,  use_qR=True,  use_q4=False, cap_kind="r14_sub8")
build_and_test("fusedXOR_4k_qR_r14s6",     use_k0=True,  use_qR=True,  use_q4=True,  cap_kind="r14_sub6")
build_and_test("fusedXOR_3k_nocap_k3only", use_k0=True,  use_qR=True,  use_q4=True,  cap_kind="none", scale_H7="k3_only")
