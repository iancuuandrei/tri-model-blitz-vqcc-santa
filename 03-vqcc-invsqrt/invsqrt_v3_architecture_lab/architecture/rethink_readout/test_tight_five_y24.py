"""Test exact full-domain R=32 (24-bit y) minimax margin when FIVE is tightened
(keeping fusion36's exact DIV1 and DIV2 unchanged!), and measure exact BM_TAIL step-7 cost in fusion36.
"""
import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"

import json
import math
import sys
import time
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parent
REPO = ROOT.parent.parent
FUSION = REPO / "architecture" / "chair" / "fusion36"
sys.path.insert(0, str(FUSION))
sys.path.insert(0, str(FUSION / "vendor"))

from numeric import M, reference, main as bm_main
from exception import adjust_pre_div2, offset
from norm_root import SMALL_N
from build_router24 import observable24_cyclic

MAX_X = 3133452
CHUNK = 65536


def rot_price(n_rot: int, margin_ticks: float, direct_t: int = 1) -> float:
    if margin_ticks <= 0:
        return float("inf")
    eps = math.pi * margin_ticks / (2**64) / n_rot
    return direct_t * 0.25 + (n_rot / 4.0) * (0.56 * math.log2(1.0 / eps) + 5.3)


def h_true_fn(P: np.ndarray) -> np.ndarray:
    rp = -P.astype(np.float64) / (2.0**26)
    return (2.0**27) * (1.0 / (1.0 + rp) - 1.0 + rp)


def eval_variant(xarr: np.ndarray, variant: str):
    """Evaluate exact 24-bit cyclic observable (matching our K.Sim-verified router24!)
    with unchanged fusion36 DIV1 + DIV2 (no CODE perturbation, or with CODE)."""
    target, tol = reference(xarr)
    off = offset(xarr).astype(np.uint64) << np.uint64(61)
    if variant.endswith("_withCODE"):
        k, q, P, _, _ = adjust_pre_div2(xarr)
    else:
        k, _, q, dr = M.norm_root(xarr)
        q_in = q.copy()
        dr_in = dr.copy()
        k_route = k.copy()
        _, _, q3, dr3 = M.norm_root(np.array(SMALL_N, dtype=np.int64))
        for j in range(1, 4):
            m = xarr == j
            if np.any(m):
                k_route[m] = 8
                q_in[m] = q3[j - 1]
                dr_in[m] = dr3[j - 1]
        s, _ = M.div1(q_in, dr_in)
        D_raw = M.div2_dividend(s, np.zeros_like(k_route))
        z, _ = M.div2(q_in, D_raw)
        _, P = M.quotient(z)
        k, q = k_route, q_in

    d = 2 * q + 1
    h_ex = h_true_fn(P)

    if variant.startswith("T1_U20_perfFIVE_round"):
        u = np.round(2.0 * P + h_ex).astype(np.int64)
        y24_full = ((((1 << 27) + u) << 6) + (d >> 1)) // d
    elif variant.startswith("T2_U19_perfFIVE_round"):
        # Even U (19-bit U_19 = round(P + h_ex/2), so U = 2 * U_19)
        u = 2 * np.round(P + 0.5 * h_ex).astype(np.int64)
        y24_full = ((((1 << 27) + u) << 6) + (d >> 1)) // d
    elif variant.startswith("T3_U19_perfFIVE_bm6"):
        # Actual 6-step non-restoring BM (with +d>>6 pre-shift for rounding, NO step 7!)
        u = 2 * np.round(P + 0.5 * h_ex).astype(np.int64)
        # Note: bm_main(q, u + (d>>6)) >> 1 runs the exact 6-step BM_TAIL!
        # Wait: for 19-bit U, shifting initial remainder of BM by +d/2^6 is just +2 in u_19 (constant bias!)
        y25, _ = bm_main(q, u + (d >> 6))
        y24_full = y25 >> 1
    elif variant.startswith("T4_U20_perfFIVE_bm6"):
        u = np.round(2.0 * P + h_ex).astype(np.int64)
        y25, _ = bm_main(q, u + (d >> 6))
        y24_full = y25 >> 1
    else:
        raise ValueError(variant)

    # Clamp to 25-bit [2^24, 2^25 - 1] (bit 24 == 1 always, matching router24's 24 variable bits!)
    y24_full = np.clip(y24_full, 1 << 24, (1 << 25) - 1)
    y24_var = y24_full & ((1 << 24) - 1)
    # Use our exact K.Sim-verified cyclic observable from build_router24!
    w = observable24_cyclic(y24_var, k)
    base_ang = (w.astype(np.uint64) << np.uint64(29)) + off
    # For x=1,2,3: SMALL_N uses exact target; check ordinary x >= 4 first and handle x=1..3 exact:
    for j in range(1, 4):
        m = xarr == j
        if np.any(m):
            # In fusion36, x=1..3 are placed at k=8 with SMALL_N calibrated to target!
            # Since we didn't re-search SMALL_N for 24-bit yet, exclude x=1..3 from ordinary LP check
            # (or set exact rounded y24_var from (target-off) mod 2^64 with bit 24=1 -> exact match!).
            # Actually check: at k=8, 2^24 << (8+29) = 2^61 (1/8 turn = T!), which is absorbed by offset(x)!
            # So with bit 24 = 1, ((1<<24) | y_var) << 37 = (1<<61) + (y_var << 37)!
            # Therefore y_var = round((target - off - (1<<61)) / 2^37) mod 2^24!
            step = np.uint64(1 << 37)
            rem_t = (target[m] - off[m] - np.uint64(1 << 61))
            y24_var[m] = (((rem_t + (step >> np.uint64(1))) // step) & np.uint64((1 << 24) - 1)).astype(np.int64)
            w_m = observable24_cyclic(y24_var[m], k[m])
            w[m] = w_m
            base_ang[m] = (w_m.astype(np.uint64) << np.uint64(29)) + off[m]
    base_err = (base_ang - target).view(np.int64)
    A = ((w[:, None] >> np.arange(0, 32, dtype=np.int64)) & 1).astype(np.float64)
    return A, base_err, tol


def run_lp(variant: str):
    rng = np.random.default_rng(17)
    seed_x = np.unique(np.concatenate([
        np.arange(1, 2048, dtype=np.int64),
        np.arange(MAX_X - 512, MAX_X + 1, dtype=np.int64),
        rng.integers(2048, MAX_X + 1, size=25000, dtype=np.int64),
    ]))
    SCALE = 1e9
    active_x = seed_x
    c = np.zeros(34, dtype=np.float64)
    c[-1] = -1.0
    bounds = [(-1e6, 1e6)] * 33 + [(None, None)]

    res_info = {"variant": variant}
    for it in range(6):
        A, err, tol = eval_variant(active_x, variant)
        n = len(active_x)
        ones = np.ones((n, 1), dtype=np.float64)
        A_ub = np.vstack([np.hstack([A, ones, ones]), np.hstack([-A, -ones, ones])])
        b_ub = np.concatenate([(tol - err) / SCALE, (tol + err) / SCALE])
        res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs")
        lp_margin = float(res.x[33] * SCALE) if res.success else -1e18
        res_info["lp_margin_ticks"] = int(round(lp_margin))
        res_info["iters"] = it + 1
        if lp_margin <= 0:
            res_info["status"] = "INFEASIBLE_ON_SEED"
            return res_info

        # Full-domain verification!
        delta_i = np.round(res.x[:32] * SCALE).astype(np.int64)
        bias_i = int(round(res.x[32] * SCALE))
        min_sl = 1 << 62
        worst_x = 0
        fails = 0
        extra = []
        for start in range(1, MAX_X + 1, CHUNK):
            stop = min(MAX_X + 1, start + CHUNK)
            xc = np.arange(start, stop, dtype=np.int64)
            Ac, errc, tolc = eval_variant(xc, variant)
            tot = errc + (Ac.astype(np.int64) @ delta_i) + bias_i
            sl = tolc - np.abs(tot)
            fails += int(np.sum(sl < 0))
            im = int(np.argmin(sl))
            if int(sl[im]) < min_sl:
                min_sl = int(sl[im])
                worst_x = int(xc[im])
            bad = np.flatnonzero(sl < lp_margin - 1e6)
            if len(bad):
                if len(bad) > 128:
                    bad = bad[np.argpartition(sl[bad], 128)[:128]]
                extra.append(xc[bad])
        res_info["verified_margin_ticks"] = int(min_sl)
        res_info["verified_worst_x"] = int(worst_x)
        res_info["verified_fails"] = int(fails)
        if not extra or abs(lp_margin - min_sl) < 1e6:
            break
        active_x = np.unique(np.concatenate([active_x, np.concatenate(extra)[:3000]]))

    if res_info.get("verified_margin_ticks", -1) > 0:
        p32 = rot_price(32, res_info["verified_margin_ticks"], 1)
        res_info["status"] = "PASS_FULL_DOMAIN"
        res_info["phase_charge_32rot"] = round(p32, 4)
        res_info["phase_delta_T_vs_fusion36"] = round(p32 - 238.8844426, 4)
    else:
        res_info["status"] = "FAIL_FULL_DOMAIN"
    return res_info


def measure_bm_tail_step7():
    """Measure exact forward + reverse Toffoli cost of each of the 7 BM_TAIL steps in fusion36."""
    from core import Tape, plus
    c = Tape(36)
    v = list(range(7))
    U = list(range(7, 27))
    F = [27, 28, 29]
    reg = U + [30, 31, 32, 33]
    c.free = [35, 34]
    c.live = 34
    # In fusion36 bm.py, during BM_TAIL forward there are 2 free wires (actually wait: let's run exact bm.py loop with 2 free wires fwd, 3 rev!)
    # Better: inspect fusion36's actual build rows for BM_TAIL!
    build_json = FUSION / "output" / "build.json"
    if build_json.exists():
        bd = json.loads(build_json.read_text())
        rows = [r for r in bd.get("rows", []) if r[0] == "BM_TAIL"]
        return rows
    return []


def main():
    t0 = time.time()
    print("=== BM_TAIL PER-STEP COST IN fusion36 ===")
    rows = measure_bm_tail_step7()
    for idx, r in enumerate(rows, 1):
        print(f"  step {idx}: fwd={r[6]}, rev={r[7]}, sum={r[6]+r[7]}, tgt_len={len(r[1])}, free_fwd={r[4]}, free_rev={r[5]}")

    print("\n=== FULL-DOMAIN R=32 (24-BIT y) WITH TIGHTENED FIVE (UNCHANGED DIV1+DIV2) ===")
    results = []
    for var in [
        "T1_U20_perfFIVE_round_noCODE",
        "T2_U19_perfFIVE_round_noCODE",
        "T4_U20_perfFIVE_bm6_noCODE",
        "T3_U19_perfFIVE_bm6_noCODE",
    ]:
        r = run_lp(var)
        print(json.dumps(r))
        results.append(r)

    elapsed = time.time() - t0
    print(f"\nElapsed: {elapsed:.2f}s")
    out = {"bm_tail_rows": rows, "results": results, "elapsed_s": round(elapsed, 2)}
    (ROOT / "tight_five_y24.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
