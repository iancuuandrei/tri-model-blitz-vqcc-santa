# SPDX-License-Identifier: Apache-2.0
"""Optimize physical MAIN CNOT taps for K10_ex_nh5_off119 (aiming to push phase from 242.09 T down to ~237-239 T!)
and synthesize + verify its exact 500.50 T o35_end backend KMX inside architecture/o35_l7_mid/."""
import os, sys, json, time, random
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
COUNCIL = ROOT / "architecture" / "council58"
SHORT = ROOT / "architecture" / "neon58_short"
CURVE = ROOT / "architecture" / "o35_curve"
O35_END = ROOT / "architecture" / "o35_end"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine" / "vendor", SHORT, CURVE, O35_END):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import scipy.optimize as _sopt
_orig_lp = _sopt.linprog
def _clean_lp(*a, **kw):
    kw.pop("options", None)
    return _orig_lp(*a, **kw)
import short_parity, round_lp
short_parity.linprog = _clean_lp
round_lp.linprog = _clean_lp

import explore_short as E
import test_centered as T_mod
from short_parity import lp, apply, N, objective
from round_lp import fit, analyze
from short_body import inputs as body_inputs
from verify_full_domain_taps import load_front_db, batches, BASE_CFG
from audit_cost import count as audit_kmx
import o35_end
from core import K

t0 = time.perf_counter()
db = load_front_db("j6_1")
ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
p = db["p"].astype(np.int64); q = db["q"].astype(np.int64); k = db["k"].astype(np.int64)
L = 7; half_n = 4096
old = (p >> L) & 1

H_arr = np.load(HERE / "H_K10_ex_nh5_off119.npy")
fe = 2 * H_arr
u_even = 2 * p + fe[(p >> L) + half_n]

w0 = np.empty(N, np.int64); w1 = np.empty(N, np.int64)
for sl in batches():
    qs = q[sl]; ks = k[sl]; us = u_even[sl]
    y0, _ = E.main_m(qs, us, 6); w0[sl] = T_mod.obs_standard(y0, ks)
    y1, _ = E.main_m(qs, us | 1, 6); w1[sl] = T_mod.obs_standard(y1, ks)
er = [((w.astype(np.uint64) << 28) - ref["ref"]).view(np.int64) for w in (w0, w1)]
sol_rel, both = fit([w0, w1], er, ref["tol"], BASE_CFG, allow=True, mask=0)
print(f"Relaxed 3.13M margin = {sol_rel['margin']:,} (phase~{objective(sol_rel['margin']):.4f} T)", flush=True)

# Greedy GF(2) row-forcing + nullspace maximization + iterative LP refit (6 rounds)!
# Walking worst-margin rows in order and skipping inconsistent rows breaks single-row GF(2) bottlenecks!
def solve_greedy_gf2(A_mat, target, mins_ix, both_ix, old_ix, keys, seed=2026):
    """Incrementally build maximum-priority consistent linear system over GF(2) using Gaussian elimination."""
    n_rows, n_cols = A_mat.shape
    pivots = {}   # bit_pos -> (row_mask_int, rhs_bit)
    # Prepack rows as Python ints for blazing-fast O(n_cols) GF(2) insertion!
    row_ints = [sum((int(A_mat[r, c]) << c) for c in range(n_cols)) for r in range(n_rows)]
    forced_rows = []
    skipped = []
    for r in range(n_rows):
        v = row_ints[r]
        b = int(target[r])
        # Reduce against existing pivots
        x = v
        while x:
            lsb = (x & -x).bit_length() - 1
            if lsb in pivots:
                pv, pb = pivots[lsb]
                x ^= pv
                b ^= pb
            else:
                break
        if x == 0:
            if b == 0:
                forced_rows.append(r)  # already satisfied!
            else:
                skipped.append(r)      # inconsistent -> skip!
                if len(skipped) >= 1 and mins_ix[r] < 0:
                    pass
        else:
            lsb = (x & -x).bit_length() - 1
            pivots[lsb] = (x, b)
            forced_rows.append(r)
            if len(pivots) == n_cols:
                break
    # Back-substitute to get particular solution + nullspace basis!
    piv_cols = sorted(pivots.keys(), reverse=True)
    # First make RREF
    rref = dict(pivots)
    for col in sorted(rref.keys()):
        v, b = rref[col]
        for col2 in list(rref.keys()):
            if col2 != col and ((rref[col2][0] >> col) & 1):
                v2, b2 = rref[col2]
                rref[col2] = (v2 ^ v, b2 ^ b)
    s_mask = 0
    for col, (v, b) in rref.items():
        if b:
            s_mask |= (1 << col)
    free_cols = [c for c in range(n_cols) if c not in rref]
    null = []
    for fc in free_cols:
        nv = 1 << fc
        for col, (v, _) in rref.items():
            if (v >> fc) & 1:
                nv |= (1 << col)
        null.append(nv)
    # Optimize over nullspace (coordinate ascent + random restarts) to maximize min margin on ALL ix!
    rng = random.Random(seed)
    def eval_sm(sm):
        u_idx = [i for i in range(n_cols) if (sm >> i) & 1]
        pred = np.bitwise_xor.reduce(A_mat[:, u_idx], 1) if u_idx else np.zeros(n_rows, dtype=np.int64)
        dec = old_ix ^ pred
        return int(np.where(dec, both_ix[1], both_ix[0]).min())
    best_sm = s_mask
    best_m = eval_sm(best_sm)
    # Try greedy coordinate ascent over nullspace from multiple random starts
    for trial in range(12):
        sm = s_mask
        if trial > 0:
            for nv in null:
                if rng.random() < 0.5:
                    sm ^= nv
        cur_m = eval_sm(sm)
        improved = True
        while improved:
            improved = False
            for nv in null:
                cand = sm ^ nv
                cm = eval_sm(cand)
                if cm > cur_m:
                    sm, cur_m = cand, cm
                    improved = True
        if cur_m > best_m:
            best_m, best_sm = cur_m, sm
    return len(forced_rows), len(pivots), len(null), best_sm, best_m, len(skipped)

best_fit = None; best_used = None; best_dec = None
for round_idx in range(6):
    mins = both.min(0); lim = int(both.max(0).min())
    ix = np.flatnonzero(mins < lim)
    order_all = np.argsort(mins[ix])
    cap = min(len(order_all), 12000)
    ix = ix[order_all[:cap]]
    keys, A_mat = body_inputs(db[ix], u_even[ix])
    target = both[:, ix].argmax(0) ^ old[ix]
    n_f, rank, n_null, best_sm, best_m, n_sk = solve_greedy_gf2(
        A_mat, target, mins[ix], both[:, ix], old[ix], keys, seed=2026 + 17 * round_idx
    )
    used = [keys[i] for i in range(len(keys)) if (best_sm >> i) & 1]
    used_idx = [i for i in range(len(keys)) if (best_sm >> i) & 1]
    decision = old.copy()
    if used_idx:
        for sl in batches():
            keys1, A1 = body_inputs(db[sl], u_even[sl])
            decision[sl] ^= np.bitwise_xor.reduce(A1[:, used_idx], 1)
    w_final = np.where(decision, w1, w0)
    final_fit = lp(w_final, sol_rel, ref, 0)
    print(f"  Round {round_idx}: forced={n_f} skipped={n_sk} rank={rank} null={n_null} cx={len(used)} | "
          f"pre_min={best_m:,} | PHYS_M={final_fit.get('margin', -1):,} ph={final_fit.get('phase', 999):.4f} T", flush=True)
    if final_fit.get("margin", -1) > 0 and final_fit.get("failures", 1) == 0 and final_fit.get("bias", 1) == 0:
        if best_fit is None or final_fit["phase"] < best_fit["phase"]:
            best_fit = final_fit; best_used = used; best_dec = decision
    if "delta" in final_fit:
        d_cur = final_fit["delta"]
        both = np.array([ref["tol"] - np.abs(er[b] + apply(w, d_cur)) for b, w in enumerate((w0, w1))])
    else:
        break

assert best_fit is not None
print(f"\nBEST PHYSICAL FIT: PHYS_M={best_fit['margin']:,}, phase={best_fit['phase']:.6f} T, cx={len(best_used)}")

# Synthesize exact 500.50 T o35_end backend KMX!
# Check schema of j61_backend_masks.json for how o35_end.make is called!
bm = json.loads((CURVE / "j61_backend_masks.json").read_text())
ref_ent = bm["j61_L7_h5_4q2and_nocap_ubm1"]
print("ref_ent['cfg'] keys:", list(ref_ent["cfg"].keys()))

# Synthesize Q1, Q2_stump, P8 masks using o35_curve's proven Stern-ISD synthesizer!
from synth_and_verify_o35_end import synth_o35_end_masks_for_curve
f_par = fe + (np.arange(-half_n, half_n, dtype=np.int64) & 1)
cnot_list = [[tag, int(b)] for tag, b in best_used]
q1_masks, q2_stump, p8_masks = synth_o35_end_masks_for_curve(db, f_par, L, 13, cnot_list, seed=20261231)
print("SYNTHESIZED & VERIFIED Q1 / Q2_STUMP / P8 MASKS FOR K10_ex_nh5_off119!!", flush=True)

# Build cfg and emit o35_end KMX using o35_end.make with monkeypatched _get_masks!
cfg = json.loads(json.dumps(ref_ent["cfg"]))
cfg["name"] = "K10_ex_nh5_off119"
cfg["cnot"] = [[tag, int(b)] for tag, b in best_used]
cfg["phase_fit"] = best_fit
cfg["delta"] = best_fit["delta"]

orig_get = o35_end._get_masks
o35_end._get_masks = lambda _c: (q1_masks, q2_stump, p8_masks)
try:
    c_end, doc_end = o35_end.make(cfg, high_t=False)
finally:
    o35_end._get_masks = orig_get

kmx_txt = K.kmx_text(c_end, list(range(21)) + list(range(23, 32)))
end_kmx = HERE / "o35_end_K10_ex_nh5_off119.kmx"
end_kmx.write_bytes(kmx_txt.encode("ascii"))
aud = audit_kmx(end_kmx)
print(f"EMITTED {end_kmx.name}: peak={c_end.peak}, audit={aud} ({time.perf_counter()-t0:.1f}s)", flush=True)
assert aud["expected"] == 500.5 and len(aud["arbitrary_wires"]) <= 4

meta = dict(
    name="K10_ex_nh5_off119",
    phase=float(best_fit["phase"]),
    phys_margin=int(best_fit["margin"]),
    cnot=cfg["cnot"],
    phase_fit=best_fit,
    q1_masks=list(q1_masks),
    q2_stump=list(q2_stump),
    p8_masks=list(p8_masks),
    backend_kmx=str(end_kmx),
    backend_audit=aud,
)
(HERE / "k10_backend_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
print("Saved k10_backend_meta.json!", flush=True)
