# SPDX-License-Identifier: Apache-2.0
"""Final high-effort (strictly <=45s) check on:
  1. HEAD rev rot14 (5.0 T -> 4.0 T) with strong symmetry breaking & C4/T32 on v_perp=100000 (if hit) + general 4-AND.
  2. Quick confirmation of BM_TAIL j=3 affine carry-in impossibility (all 32 affine functions of v0, v1, s, ref).
"""
import sys, time
from pathlib import Path
import numpy as np
from pysat.solvers import Cadical195

HERE = Path(__file__).resolve().parent
COUNCIL58 = HERE.parent / "council58"
for _p in (str(HERE), str(COUNCIL58), str(COUNCIL58 / "engine"), str(COUNCIL58 / "engine" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from fast_synth import load_cache, care_bitvecs
from probe_grassmann import check_grassmannian
from solve_rot14_gr5 import build_general_mc_sat, extract_solution, verify_solution, topo_constraints, subspace_perp_mask


def main():
    v, u13s = load_cache()
    Xs = u13s >> 1; d = 129 + 2 * v
    vbits = [(v >> i) & 1 for i in range(6)]
    R18 = 8192 + Xs - 48 * d; s17 = (R18 < 0).astype(np.int64)
    R17 = R18 - (1 - 2 * s17) * 8 * d; s16 = (R17 < 0).astype(np.int64)
    R16 = R17 - (1 - 2 * s16) * 4 * d; s15 = (R16 < 0).astype(np.int64)
    R15 = R16 - (1 - 2 * s15) * 2 * d; s14 = (R15 < 0).astype(np.int64)

    ins = vbits[1:] + [(R15 >> 8) & 1]
    y = s14 ^ s15
    M, ones, xs, yt = care_bitvecs(ins, y)
    xs_bits = [[(xs[i] >> r) & 1 for i in range(6)] for r in range(M)]
    y_bits = [(yt >> r) & 1 for r in range(M)]

    hits = check_grassmannian("rev rot14", ins, y, 5)
    perps = [subspace_perp_mask(h, 6) for h in hits]
    print(f"  rot14 v_perp=100000 in hits? {(32 in perps)} (first 8 perps: {[f'{p:06b}' for p in perps[:8]]})", flush=True)

    # Check SPEC[13]'s exact g0 = (13, 22) pinned -> can rot14 do 4 T with g0=(13,22)?
    def pin_g0(cnf, vd):
        cnf.add(-vd['lc'][0]); cnf.add(-vd['rc'][0])
        for i in range(6):
            cnf.add(vd['lx'][0][i] if ((13 >> i) & 1) else -vd['lx'][0][i])
            cnf.add(vd['rx'][0][i] if ((22 >> i) & 1) else -vd['rx'][0][i])

    t0 = time.time()
    cnf, vd = build_general_mc_sat(M, xs_bits, y_bits, 6, 4, extra_constraints=pin_g0)
    with Cadical195(bootstrap_with=cnf.cl) as s:
        s.conf_budget(250000)
        res = s.solve_limited()
        print(f"  rot14 4T pinned g0=(13,22): res={res} in {time.time()-t0:.2f}s", flush=True)
        if res is True:
            mset = set(l for l in s.get_model() if l > 0)
            g, o = extract_solution(mset, vd, 6, 4)
            print(f"  *** SAT!! verified={verify_solution(g, o, M, ones, xs, yt)} g={g} o={o}", flush=True)

    # Check general 4-AND with higher budget (500k) on C4 with v_perp=100000 (if in hits) and unconstrained
    if 32 in perps:
        t1 = time.time()
        cnf, vd = build_general_mc_sat(M, xs_bits, y_bits, 6, 4, extra_constraints=topo_constraints('C4', 32))
        with Cadical195(bootstrap_with=cnf.cl) as s:
            s.conf_budget(400000)
            res = s.solve_limited()
            print(f"  rot14 4T C4 v_perp=100000 (400k): res={res} in {time.time()-t1:.2f}s", flush=True)
            if res is True:
                mset = set(l for l in s.get_model() if l > 0)
                g, o = extract_solution(mset, vd, 6, 4)
                print(f"  *** SAT!! verified={verify_solution(g, o, M, ones, xs, yt)} g={g} o={o}", flush=True)

    # Also test ALL 32 affine carry-in approximations for BM_TAIL j=3 on x=1..65536!
    print("\n=== Checking ALL 32 affine carry-in approximations for BM_TAIL j=3 (quick 65,536) ===", flush=True)
    import json, short_end, short_body
    cfg = json.loads((COUNCIL58 / "body_select0.json").read_text())
    ref = short_end.cache()
    fit = cfg["phase_fit"]
    u, vv, k, y_ref, r_ref = short_end.data(cfg, slice(0, 65536))
    # Simulate exact BM + BM_TAIL up to j=2, then test j=3 with all 32 affine carry-ins!
    d64 = 129 + 2 * vv
    h64 = ((1 << 27) + u) // (d64 << 15)
    R = (1 << 27) + u - ((2 * h64 + 1) * d64 << 14)
    # Apply CNOT taps on r[0] — actually u in short_end.data ALREADY has CNOT taps applied (actual)!
    #Wait: short_end.data returns (u_raw, v, k, y, r) where actual had cnot applied!
    # Let's recompute actual exactly as short_end.data does:
    db = short_end.front(0)[:65536]
    keys, A = short_body.inputs(db, u & ~1)
    actual = u ^ np.bitwise_xor.reduce(A[:, [keys.index(tuple(b)) for b in cfg['cnot']]], 1)
    # Run E.main_m? Let's just run BM + j=1,2 numerically!
    h64 = ((1 << 27) + actual) // (d64 << 15)
    R = (1 << 27) + actual - ((2 * h64 + 1) * d64 << 14)
    for t in range(13, -1, -1):
        s = (R >> (t + 9)) & 1
        R = R + np.where(s == 1, d64 << t, -(d64 << t))
    # Now R is 9-bit signed (in [-d, d), bits 0..8)
    # j=1:
    s1 = (R >> 8) & 1
    win = R & 255
    win = np.where(s1 == 1, win, win ^ 255)
    win = (win + (d64 >> 1) + s1) & 255
    win = np.where(s1 == 1, win, win ^ 255)
    R = (R & ~255) | win
    # j=2:
    s2 = (R >> 7) & 1
    win = R & 127
    win = np.where(s2 == 1, win, win ^ 127)
    win = (win + (d64 >> 2) + (1 - s2)) & 127
    win = np.where(s2 == 1, win, win ^ 127)
    R = (R & ~127) | win
    # Verify exact j=3..6 first!
    v0 = vv & 1; v1 = (vv >> 1) & 1; v2 = (vv >> 2) & 1; v3 = (vv >> 3) & 1; v4 = (vv >> 4) & 1; v5 = (vv >> 5) & 1
    s3 = (R >> 6) & 1
    maj_cin = ((v0 & v1) | (v0 & (s3 ^ v0 ^ s2)) | (v1 & (s3 ^ v0 ^ s2))) & 1
    def finish_from_j3(cin3):
        R2 = R.copy()
        w3 = R2 & 63
        w3 = np.where(s3 == 1, w3, w3 ^ 63)
        w3 = (w3 + (d64 >> 3) + cin3) & 63
        w3 = np.where(s3 == 1, w3, w3 ^ 63)
        R2 = (R2 & ~63) | w3
        # j=4:
        s4 = (R2 >> 5) & 1; w4 = R2 & 31
        w4 = np.where(s4 == 1, w4, w4 ^ 31); w4 = (w4 + (d64 >> 4) + v2) & 31; w4 = np.where(s4 == 1, w4, w4 ^ 31)
        R2 = (R2 & ~31) | w4
        # j=5:
        s5 = (R2 >> 4) & 1; w5 = R2 & 15
        w5 = np.where(s5 == 1, w5, w5 ^ 15); w5 = (w5 + (d64 >> 5) + v3) & 15; w5 = np.where(s5 == 1, w5, w5 ^ 15)
        R2 = (R2 & ~15) | w5
        # j=6:
        s6 = (R2 >> 3) & 1; w6 = (R2 >> 1) & 3
        w6 = np.where(s6 == 1, w6, w6 ^ 3); w6 = (w6 + 1 + v5) & 3; w6 = np.where(s6 == 1, w6, w6 ^ 3)
        R2 = (R2 & ~6) | (w6 << 1)
        code = ((R2 >> 2) & ((1 << 21) - 1)) ^ ((1 << 21) - 1)
        y_out = (h64 << 21) | code
        return y_out

    y_exact = finish_from_j3(maj_cin)
    assert np.array_equal(y_exact, y_ref), "Exact j=3..6 mismatch!"
    best_m = -1 << 62; best_cfg = None
    for mask in range(32):
        c0 = mask & 1
        cin3 = np.full_like(v0, c0)
        if mask & 2: cin3 ^= v0
        if mask & 4: cin3 ^= v1
        if mask & 8: cin3 ^= s3
        if mask & 16: cin3 ^= s2
        y_try = finish_from_j3(cin3)
        w_try = short_end.T.obs_standard(y_try, k)
        actual_p = (w_try.astype(np.uint64) << 28) + short_end.apply(w_try, fit['delta']).astype(np.uint64)
        err = (actual_p - ref[:65536]['ref']).view(np.int64)
        m_min = int((ref[:65536]['tol'] - np.abs(err)).min())
        if m_min > best_m:
            best_m = m_min; best_cfg = mask
    print(f"  Best affine cin3 across ALL 32 affine functions of (v0,v1,s3,s2) on x<=65536: mask={best_cfg:05b}, worst_margin={best_m:,} (exact=+28,958,391+)", flush=True)


if __name__ == "__main__":
    main()
