# SPDX-License-Identifier: Apache-2.0
"""1. Verify ALL 32 affine carry-in approximations for BM_TAIL j=3 on x=1..65536 (exact bit-accurate model).
2. Quick check: does rot14 4T C4 prove UNSAT across all 32 Gr(5,6) subspaces (conf_limit=80k)?"""
import sys, json, time
from pathlib import Path
import numpy as np
from pysat.solvers import Cadical195

HERE = Path(__file__).resolve().parent
COUNCIL58 = HERE.parent / "council58"
for _p in (str(HERE), str(COUNCIL58), str(COUNCIL58 / "engine"), str(COUNCIL58 / "engine" / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import short_end, short_body
from fast_synth import load_cache, care_bitvecs
from probe_grassmann import check_grassmannian
from solve_rot14_gr5 import build_general_mc_sat, extract_solution, verify_solution, topo_constraints, subspace_perp_mask


def check_j3_all_affine():
    print("=== 1. ALL 32 affine cin3 approximations for BM_TAIL j=3 (x=1..65536) ===", flush=True)
    cfg = json.loads((COUNCIL58 / "body_select0.json").read_text())
    ref = short_end.cache()
    fit = cfg["phase_fit"]
    u, vv, k, y_ref, r_ref = short_end.data(cfg, slice(0, 65536))
    db = short_end.front(0)[:65536]
    keys, A = short_body.inputs(db, u & ~1)
    actual = u ^ np.bitwise_xor.reduce(A[:, [keys.index(tuple(b)) for b in cfg['cnot']]], 1)
    d64 = 129 + 2 * vv
    h64 = ((1 << 27) + actual) // (d64 << 15)
    R = ((1 << 27) + actual - ((2 * h64 + 1) * d64 << 14)) & ((1 << 23) - 1)
    # Exact BM (14 rows t=13..0): modifies ONLY bits t..t+8!
    for t in range(13, -1, -1):
        s = (R >> (t + 9)) & 1
        win = (R >> t) & 511
        win = np.where(s == 1, win, win ^ 511)
        win = (win + d64) & 511
        win = np.where(s == 1, win, win ^ 511)
        R = (R & ~(511 << t)) | (win << t)
    # j=1:
    s1 = (R >> 8) & 1
    w1 = R & 255
    w1 = np.where(s1 == 1, w1, w1 ^ 255)
    w1 = (w1 + (d64 >> 1) + s1) & 255
    w1 = np.where(s1 == 1, w1, w1 ^ 255)
    R = (R & ~255) | w1
    # j=2:
    s2 = (R >> 7) & 1
    w2 = R & 127
    w2 = np.where(s2 == 1, w2, w2 ^ 127)
    w2 = (w2 + (d64 >> 2) + (1 - s2)) & 127
    w2 = np.where(s2 == 1, w2, w2 ^ 127)
    R = (R & ~127) | w2

    v0 = vv & 1; v1 = (vv >> 1) & 1; v2 = (vv >> 2) & 1; v3 = (vv >> 3) & 1; v5 = (vv >> 5) & 1
    s3 = (R >> 6) & 1
    c_in_raw = s3 ^ v0 ^ s2
    maj_cin = (v0 & v1) | (v0 & c_in_raw) | (v1 & c_in_raw)

    def finish(cin3):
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
        return (h64 << 21) | code

    y_ex = finish(maj_cin)
    assert np.array_equal(y_ex, y_ref), "Mismatch!"
    print("  Exact j=3..6 model matches short_end.data 100%!", flush=True)
    best_m = -1 << 62; best_cfg = None
    for mask in range(32):
        cin3 = np.full_like(v0, mask & 1)
        if mask & 2: cin3 ^= v0
        if mask & 4: cin3 ^= v1
        if mask & 8: cin3 ^= s3
        if mask & 16: cin3 ^= s2
        y_try = finish(cin3)
        w_try = short_end.T.obs_standard(y_try, k)
        actual_p = (w_try.astype(np.uint64) << 28) + short_end.apply(w_try, fit['delta']).astype(np.uint64)
        err = (actual_p - ref[:65536]['ref']).view(np.int64)
        m_min = int((ref[:65536]['tol'] - np.abs(err)).min())
        if m_min > best_m:
            best_m = m_min; best_cfg = mask
    print(f"  Best affine cin3 across ALL 32 affine functions of (v0,v1,s3,s2) on x<=65536: mask={best_cfg:05b}, worst_margin={best_m:,} (< 0 -> ALL 32 FAIL!)", flush=True)


def check_rot14_c4_unsat():
    print("\n=== 2. Check rot14 4T C4 across all 32 Gr(5,6) subspaces (conf_limit=80k) ===", flush=True)
    v, u13s = load_cache()
    Xs = u13s >> 1; d = 129 + 2 * v
    vbits = [(v >> i) & 1 for i in range(6)]
    R18 = 8192 + Xs - 48 * d; s17 = (R18 < 0).astype(np.int64)
    R17 = R18 - (1 - 2 * s17) * 8 * d; s16 = (R17 < 0).astype(np.int64)
    R16 = R17 - (1 - 2 * s16) * 4 * d; s15 = (R16 < 0).astype(np.int64)
    R15 = R16 - (1 - 2 * s15) * 2 * d; s14 = (R15 < 0).astype(np.int64)
    ins = vbits[1:] + [(R15 >> 8) & 1]; y = s14 ^ s15
    M, ones, xs, yt = care_bitvecs(ins, y)
    xs_bits = [[(xs[i] >> r) & 1 for i in range(6)] for r in range(M)]
    y_bits = [(yt >> r) & 1 for r in range(M)]
    hits = check_grassmannian("rev rot14", ins, y, 5)
    perps = [subspace_perp_mask(h, 6) for h in hits]
    t0 = time.time(); nu = 0; nb = 0
    for idx, vp in enumerate(perps):
        cnf, vd = build_general_mc_sat(M, xs_bits, y_bits, 6, 4, extra_constraints=topo_constraints('C4', vp))
        with Cadical195(bootstrap_with=cnf.cl) as s:
            s.conf_budget(80000)
            res = s.solve_limited()
            if res is True:
                mset = set(l for l in s.get_model() if l > 0)
                g, o = extract_solution(mset, vd, 6, 4)
                print(f"  *** SAT!! sub#{idx} vp={vp:06b} verified={verify_solution(g,o,M,ones,xs,yt)} g={g} o={o}", flush=True)
                return
            elif res is False: nu += 1
            else: nb += 1
    print(f"  C4 (80k budget): {nu}/32 UNSAT, {nb}/32 BUDGET in {time.time()-t0:.2f}s", flush=True)


if __name__ == "__main__":
    check_j3_all_affine()
    check_rot14_c4_unsat()
