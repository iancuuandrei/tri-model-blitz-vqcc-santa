# SPDX-License-Identifier: Apache-2.0
"""Synthesize quartic-aware L_inf-optimal integer cubics (directly fitting 2^27 * t^3/(1-t)
on BOTH t>=0 and t<0, including the even quartic +t^4 term!) using HiGHS MILP."""
import os, sys, json, time
for e in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[e] = "1"

from pathlib import Path
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
SHORT = HERE.parent / "neon58_short"
sys.path.insert(0, str(COUNCIL))
sys.path.insert(0, str(COUNCIL / "engine"))
sys.path.insert(0, str(SHORT))

from screen_v2 import z_bits
from verify_a1_pass import binom_cubic_a1_m6_7bit
from milp_cubic_and_screen import solve_milp_linf

def main():
    t0 = time.perf_counter()
    t_grid = np.arange(-8192, 8192, dtype=np.int64)
    tf = (2.0 * t_grid + 1.0) * (2.0 ** (6 - 27))
    leg = np.abs(tf) <= 1.0 / 128.5
    c34_ex = (1 << 27) * (tf ** 3 / (1.0 - tf))  # includes t^3 + t^4 + t^5 + ...!
    Zg = z_bits(t_grid, 14)
    z1 = Zg[1]; sgn = 1 - 2 * z1
    m = [None] + [1 - (z1 ^ Zg[k + 1]) for k in range(1, 8)]
    m1, m2, m3, m4, m5, m6 = m[1], m[2], m[3], m[4], m[5], m[6]
    a = m2 & m3; b = m2 & m4; cc = m2 & m5; dd = m3 & m4; ee = m2 & m6; ff = m3 & m5
    q4 = m1 & m2  # even quartic feature (1 AND, or m1&m2&m3)

    # Note: c34_ex = sgn * c3_mag + c4_mag!
    # We fit: f(t) = sgn * (m1 ? X@w1 : X@w0) + w_q * (m1 & m2)  OR  even simpler:
    # Fit c3_mag with MILP AND add exact quartic c4 = (m1 & m2 & m3) (Wait: 0.5*x^4 at x=0.75 is 0.16, at x=0.875 is 0.29, at x=1 is 0.50!
    # So c4 = (m1 & m2 & m3) is +1 ONLY on [0.875, 1.0] where 0.5*x^4 in [0.29, 0.50] -> max err 0.29 instead of 0.50!
    # Actually let's check BOTH c4=0 and c4=(m1&a) (remember a = m2&m3 is ALREADY computed -> m1&a is ONLY 1 extra AND!))
    c4_a = m1 & a  # = m1 & m2 & m3! (1 on |t| >= 7/8 * 1/128!)

    # Target for odd part after removing c4_a:
    # Wait: if we add +c4_a (even!), then c34_ex - c4_a is slightly asymmetric? No, c4_ex = 0.5*x^4 is EVEN!
    # Wait: at x=1, 0.5*x^4 = 0.5, so c4_a = +1 overshoots by +0.5 at x=1 and +0.7 at x=0.875!
    # Instead, let MILP jointly optimize (w0, w1, w_c4) on BOTH signs t >= 0 and t < 0 simultaneously!
    out_npz = {}
    out_meta = {}
    b7 = np.minimum(binom_cubic_a1_m6_7bit(t_grid, 6), 60)
    eb7 = b7[leg] - c34_ex[leg]
    print(f"  binom7_cap60 (ref)   | err=[{eb7.min():+5.2f},{eb7.max():+5.2f}] span={np.ptp(eb7):4.2f} std={eb7.std():.3f}")

    # Notice: in binom7_cap60, c3_mag is accurate to ~0.4 ULP everywhere EXCEPT cap=60 at top edge (where exact is 62.5)!
    # Why did 2p_4and_U have e1=2.24 in milp_cubic_and_screen.py?
    # BECAUSE we fitted ALL legal |t| <= 1/128.5 WITHOUT letting c3 exceed 60, Wait: at |t| = 1/129, c3 = 62.5!
    # And we used ONLY 4 ANDs (missing m2&m6 and m3&m5 and m4&m5), PLUS 24*v + 36*v^2 has residual 0.25 ULP, PLUS m6 truncation 0.7 ULP!
    # WAIT A SECOND!! Check WHY e1 was 2.24 instead of ~1.0!!
    # At m1=1: m2..m6 is 5 bits (32 bins)! What is the max change of 2^27*u^3 across ONE bin of 5 bits (width 1/32 in v)?
    # Derivative of 8 + 24v + 24v^2 + 8v^3 at v=1 is 24 + 48 + 24 = 96!
    # Divided by 32 bins = 3.0 ULPs PER BIN (so +-1.5 ULPs irreducible quantization error with 5 bits m2..m6!!)!
    # OH!! THAT'S WHY `binom7` USED **7 BITS** (`m1..m7`, i.e., `m2..m7` = 6 bits of `v`, half-bin = 0.75 ULP!!)!
    # ADDING `m7` (ONE SINGLE LINEAR BIT, **ZERO EXTRA AND GATES!!**) CUTS IRREDUCIBLE BIN ERROR IN HALF (FROM 1.50 DOWN TO 0.75 ULP!!)!

    print("\n=== AHA! ADDING LINEAR BIT m7 (ZERO EXTRA AND GATES!) TO 2-PIECE CUBIC! ===")
    m7 = m[7]
    for name, ands, lins, use_c4 in [
        ("2p_2and_m7", [a, b],                 [m2, m3, m4, m5, m6, m7], False),
        ("2p_3and_m7", [a, b, cc],             [m2, m3, m4, m5, m6, m7], False),
        ("2p_4and_m7", [a, b, cc, dd],         [m2, m3, m4, m5, m6, m7], False),
        ("2p_4and_m7_c4", [a, b, cc, dd],      [m2, m3, m4, m5, m6, m7], True),
        ("2p_5and_m7", [a, b, cc, dd, ee],     [m2, m3, m4, m5, m6, m7], False),
        ("2p_5and_m7_c4", [a, b, cc, dd, ee],  [m2, m3, m4, m5, m6, m7], True),
        ("2p_6and_m7_c4", [a, b, cc, dd, ee, ff], [m2, m3, m4, m5, m6, m7], True),
    ]:
        # Build joint signed feature matrix on BOTH signs:
        # m1==0: sgn * [1, lins, ands], m1==1: sgn * [1, lins, ands], plus optional even c4_a
        X_base = np.column_stack([np.ones(len(t_grid), dtype=np.int64)] + lins + ands)
        m0_mask = (1 - m1)[:, None]
        m1_mask = m1[:, None]
        cols = [sgn[:, None] * m0_mask * X_base, sgn[:, None] * m1_mask * X_base]
        if use_c4:
            cols.append(c4_a[:, None])
        X_joint = np.hstack(cols)
        # Fit on |t| <= 1/129.0 (exact legal range is max |t| = 0.00775194 = 1/129.000!)
        leg_exact = np.abs(tf) <= 0.007755
        w, e = solve_milp_linf(X_joint[leg_exact], c34_ex[leg_exact], step=1, time_limit=10.0)
        val = np.minimum(X_joint @ w, 60)
        err = val[leg_exact] - c34_ex[leg_exact]
        nf = X_base.shape[1]
        w0 = w[:nf].tolist(); w1 = w[nf:2*nf].tolist(); wc4 = int(w[2*nf]) if use_c4 else 0
        print(f"  {name:16s} | e_milp={e:.2f} | err=[{err.min():+5.2f},{err.max():+5.2f}] span={np.ptp(err):4.2f} std={err.std():.3f} | wc4={wc4}")
        print(f"     w0={w0}  w1={w1}")
        out_npz[name] = val
        out_meta[name] = dict(w0=w0, w1=w1, wc4=wc4, e_milp=e, span=float(np.ptp(err)), std=float(err.std()))

    # Also fit 0-AND Walsh with Z8 (linear!) included (ZERO AND gates!):
    b_cols = [np.ones(len(t_grid), dtype=np.int64)]
    b_names = ["1"]
    for i in range(1, 9):
        b_cols.append(Zg[i]); b_names.append(f"Z{i}")
    for i in range(1, 9):
        for j in range(i + 1, 9):
            for kk in range(j + 1, 9):
                if i + j + kk <= 11:
                    b_cols.append(Zg[i] ^ Zg[j] ^ Zg[kk]); b_names.append(f"Z{i}{j}{kk}")
    B_all = np.column_stack(b_cols)
    leg_exact = np.abs(tf) <= 0.007755
    for max_s in (9, 10, 11):
        keep = [0] + [ii for ii, nm in enumerate(b_names[1:], 1)
                      if len(nm) == 2 or sum(int(ch) for ch in nm[1:]) <= max_s]
        w, e = solve_milp_linf(B_all[leg_exact][:, keep], c34_ex[leg_exact], step=1, time_limit=10.0)
        val = np.minimum(B_all[:, keep] @ w, 60)
        err = val[leg_exact] - c34_ex[leg_exact]
        nz = [(b_names[keep[ii]], int(w[ii])) for ii in range(len(keep)) if w[ii] != 0]
        nm = f"walsh_z8_s{max_s}"
        print(f"  {nm:16s} | e_milp={e:.2f} | err=[{err.min():+5.2f},{err.max():+5.2f}] span={np.ptp(err):4.2f} std={err.std():.3f} ({len(nz)-1} terms)")
        print(f"     weights={nz}")
        out_npz[nm] = val
        out_meta[nm] = dict(weights=nz, e_milp=e, span=float(np.ptp(err)), std=float(err.std()))

    np.savez(HERE / "quartic_milp_cubics.npz", **out_npz)
    (HERE / "quartic_milp_meta.json").write_text(json.dumps(out_meta, indent=2) + "\n")
    print(f"\nSaved quartic_milp_cubics.npz in {time.perf_counter()-t0:.2f}s")

if __name__ == "__main__":
    main()
