# SPDX-License-Identifier: Apache-2.0
"""ALTERNATING IDLE-TAPS + 33-ANGLE MINIMAX LP MARGIN BOOSTER (0.00 T arithmetic cost!!):
Starting from skip's verified TAPS (margin = 38,669,880, phase = 238.6344 T):
  Loop:
    1. Evaluate ACTIVE parity y_act(x) and OPPOSITE parity y_opp(x) across ALL 3,133,452 inputs!
    2. Identify:
         - BAD_ACT: inputs x with sl_act(x) < M_target AND sl_opp(x) > sl_act(x) (want delta_bit(x) = 1!)
         - PROTECT: inputs x with sl_act(x) >= M_target AND sl_opp(x) < M_target (want delta_bit(x) = 0!)
       Wait: if |BAD_ACT| + |PROTECT| <= 160 (GF(2) tap rank!), solve A @ delta_taps = want EXACTLY!!
       If |BAD_ACT| + |PROTECT| > 160, sort PROTECT by sl_opp ascending (protect the WORST opposite-parity
       inputs first — especially all sl_opp < M_safe!) and greedily take the MAX solvable prefix of constraints!
       (Because random un-pinned inputs have sl_opp >= M_safe anyway, OR even simpler: pick the exact
        maximal consistent subset of (BAD_ACT + worst PROTECT) so ALL flipped inputs strictly improve margin!)
    3. Re-solve the EXACT 33-angle cutting-plane minimax LP on the NEW active parity y_act(x) across ALL 3.13M!
    4. Repeat! Every +16% margin gain saves -1.00 T (-36 score points) for FREE!!
Also checks ALL legal 0-T CNOT taps in BM_HEAD + BM (including post16:23, post15:23, orient16/15/14, post1..16)!
"""
import os, sys, time, math, json
from pathlib import Path
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

SKIP_ROOT = Path(__file__).resolve().parents[2] / "council58" / "skip"
sys.path.insert(0, str(SKIP_ROOT))
sys.path.insert(0, str(SKIP_ROOT / "vendor"))

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix
from exception import adjust_pre_div2, offset
from folded import correction
from numeric import main as skip_main, reference
from router import observable
from angles import fit as angles_fit, WITNESS
from idle import TAPS as SKIP_TAPS

N = 3133452
H_CORR = correction()

def extract_full_legal_taps(q, u, k):
    """Extract EVERY legal 0-T CNOT tap available in BM_HEAD + BM (matching reduced.py + bm.py!).
    Note: u passed in MUST have bit 0 stripped (or ignored), since reg[0] is the target!
    Returns (keys_list, X_feat uint8).
    Each key is (stage_name, bit_idx) matching idle.TAPS!
    """
    d = 2 * q + 1
    feats = []; keys = []
    def add(st, idx, arr):
        keys.append((st, idx))
        feats.append((arr & 1).astype(np.uint8))

    add("const", 0, np.ones_like(u))
    for i in range(1, 20): add("seed", i, u >> i)
    for i in range(7): add("v", i, q >> i)
    kc = np.minimum(k, 7)
    for i in range(3): add("k", i, kc >> i)
    rem = (1 << 27) + (u & ~1) - 3 * d * (1 << 17)
    # init: reg[18..22] (reduced.py asserts 23 not in TAPS['init'])
    for i in range(18, 23): add("init", i, rem >> i)
    for t in (16, 15, 14):
        s = (rem >= 0).astype(np.int64)
        # orient{t}: reg[14..22] are framed by s; reg[23] is unframed!
        for i in range(14, 23): add(f"orient{t}", i, (rem >> i) ^ s)
        rem = rem - (2 * s - 1) * (d << t)
        for i in range(t, 23): add(f"post{t}", i, (rem >> i) ^ s)
        if t == 14:
            # reduced.py supports 23 in TAPS['post14']!
            add("post14", 23, rem >> 23)
    for t in range(13, 0, -1):
        rem = rem - np.where(rem < 0, -d, d) * (1 << t)
        for i in range(t, min(t + 10, 23)):
            add(f"post{t}", i, rem >> i)
    return keys, np.column_stack(feats)

def taps_dict_to_vec(taps_dict, keys):
    v = np.zeros(len(keys), dtype=np.uint8)
    for idx, (st, bi) in enumerate(keys):
        if bi in taps_dict.get(st, ()):
            v[idx] = 1
    return v

def vec_to_taps_dict(v, keys):
    out = {}
    for idx, bit in enumerate(v):
        if bit:
            st, bi = keys[idx]
            out.setdefault(st, []).append(bi)
    return {k: tuple(val) for k, val in out.items()}

def eval_active_and_opp_3m(tap_vec, keys, d_vec, bias, keep_thresh=55_000_000):
    """Evaluate ACTIVE parity (from tap_vec) and OPPOSITE parity on ALL 3,133,452 inputs!"""
    active_idx = np.flatnonzero(tap_vec)
    bias_u = np.uint64(bias % (1 << 64))
    deltas = [int(dv) for dv in d_vec]
    mn_act = 1 << 62; wx_act = -1
    fails = 0
    tight_x, tight_sa, tight_so = [], [], []
    # Also collect worst 300 active points for cutting-plane LP
    w_x, w_y, w_s = [], [], []

    for lo in range(1, N + 1, 262144):
        hi = min(lo + 262144, N + 1)
        xf = np.arange(lo, hi, dtype=np.int64)
        kf, qf, Pf, _, _ = adjust_pre_div2(xf)
        uf = 2 * Pf + H_CORR[(Pf >> 7) + 2048]
        _, Af = extract_full_legal_taps(qf, uf, kf)
        fb = (Af[:, active_idx].sum(axis=1) & 1).astype(np.int64) if len(active_idx) else np.zeros_like(uf)
        tf, tolf = reference(xf)
        of61 = offset(xf).astype(np.uint64) << 61
        def es(y):
            obs = observable(y, kf)
            ph = (obs.astype(np.uint64) << 28) + of61 + bias_u
            for j, d_ in enumerate(deltas): ph += (((obs >> j) & 1) * d_).astype(np.uint64)
            return tolf - np.abs((ph - tf).view(np.int64))
        ya, _ = skip_main(qf, uf ^ fb)
        yo, _ = skip_main(qf, uf ^ fb ^ 1)
        sa = es(ya); so = es(yo)
        mn = int(sa.min())
        if mn < mn_act: mn_act = mn; wx_act = int(xf[int(sa.argmin())])
        fails += int(np.sum(sa <= 0))

        # Tight active OR dangerous opposite!
        ix = np.flatnonzero((sa < keep_thresh) | (so < keep_thresh))
        if len(ix):
            tight_x.append(xf[ix]); tight_sa.append(sa[ix]); tight_so.append(so[ix])
        k_top = min(150, len(sa))
        w_idx = np.argpartition(sa, k_top - 1)[:k_top]
        w_x.append(xf[w_idx]); w_y.append(ya[w_idx]); w_s.append(sa[w_idx])

    tx = np.concatenate(tight_x) if tight_x else np.array([], dtype=np.int64)
    tsa = np.concatenate(tight_sa) if tight_sa else np.array([], dtype=np.int64)
    tso = np.concatenate(tight_so) if tight_so else np.array([], dtype=np.int64)
    wx_all = np.concatenate(w_x); wy_all = np.concatenate(w_y); ws_all = np.concatenate(w_s)
    ord_w = np.argsort(ws_all)[:400]
    return fails, mn_act, wx_act, tx, tsa, tso, wx_all[ord_w], wy_all[ord_w]

def fit_angles_3m(tap_vec, keys, d_init, b_init, max_cp=6):
    """Exact cutting-plane minimax LP for FIXED tap_vec across ALL 3,133,452 inputs!"""
    active_idx = np.flatnonzero(tap_vec)
    rng = np.random.default_rng(7)
    ws_x = np.unique(np.concatenate([
        np.array(WITNESS, dtype=np.int64),
        np.arange(1, 1024, dtype=np.int64),
        rng.integers(1, N + 1, 3000, dtype=np.int64),
    ]))
    ws_set = set(ws_x.tolist())
    d_cur = d_init.copy(); b_cur = b_init

    for cp in range(max_cp):
        fails, mn_act, wx_act, tx, tsa, tso, wx_top, wy_top = eval_active_and_opp_3m(tap_vec, keys, d_cur, b_cur, keep_thresh=65_000_000)
        ws_set.update(wx_top.tolist())
        # Solve LP on ws_set!
        xs = np.array(sorted(ws_set), dtype=np.int64)
        kf, qf, Pf, _, _ = adjust_pre_div2(xs)
        uf = 2 * Pf + H_CORR[(Pf >> 7) + 2048]
        _, Af = extract_full_legal_taps(qf, uf, kf)
        fb = (Af[:, active_idx].sum(axis=1) & 1).astype(np.int64) if len(active_idx) else np.zeros_like(uf)
        ys, _ = skip_main(qf, uf ^ fb)
        obs = observable(ys, kf)
        tf, tolf = reference(xs)
        e_ws = ((obs.astype(np.uint64) << 28) + (offset(xs).astype(np.uint64) << 61) - tf).view(np.int64).astype(np.float64)
        A_ws = ((obs[:, None] >> np.arange(33)) & 1).astype(np.float64)
        M_all = len(xs); SC = 1e-8
        c_m = np.zeros(35); c_m[34] = -1.0
        r_p = np.arange(M_all); r_m = np.arange(M_all, 2 * M_all)
        nz_r, nz_c = np.nonzero(A_ws)
        rows = np.concatenate([nz_r, r_p, r_p, nz_r + M_all, r_m, r_m])
        cols = np.concatenate([nz_c, np.full(M_all, 33), np.full(M_all, 34), nz_c, np.full(M_all, 33), np.full(M_all, 34)])
        vals = np.concatenate([np.ones(len(nz_r)), np.ones(M_all), np.ones(M_all), -np.ones(len(nz_r)), -np.ones(M_all), np.ones(M_all)])
        rhs_m = np.concatenate([(tolf.astype(np.float64) - e_ws) * SC, (tolf.astype(np.float64) + e_ws) * SC])
        A_m = csc_matrix((vals, (rows, cols)), shape=(2 * M_all, 35))
        res = linprog(c_m, A_ub=A_m, b_ub=rhs_m, bounds=[(None, None)] * 35, method="highs")
        d_new = np.round(res.x[:33] / SC).astype(np.int64)
        b_new = int(round(res.x[33] / SC))
        lp_m = res.x[34] / SC
        if mn_act >= lp_m - 5 and cp > 0:
            return mn_act, wx_act, d_cur, b_cur, tx, tsa, tso
        d_cur, b_cur = d_new, b_new
    fails, mn_act, wx_act, tx, tsa, tso, _, _ = eval_active_and_opp_3m(tap_vec, keys, d_cur, b_cur, keep_thresh=65_000_000)
    return mn_act, wx_act, d_cur, b_cur, tx, tsa, tso

def solve_gf2_greedy_priority(A_rows, want_rows, n_cols):
    """Add constraints one by one in priority order! Keep every constraint that is consistent with prior ones.
    Returns (sol_vec uint8 of len n_cols, n_satisfied, n_skipped_conflicts).
    """
    # Maintain row-echelon basis of constraints (each row is a Python int of n_cols+1 bits: cols in bits 1..n_cols, rhs in bit 0)!
    pivs = {}
    sat = 0; skipped = 0
    for i in range(len(want_rows)):
        # Pack row i
        r = 0
        row = A_rows[i]
        for j in np.flatnonzero(row):
            r |= 1 << (int(j) + 1)
        r |= int(want_rows[i])
        t = r
        while t >= 2:
            tc = t >> 1
            p = (tc & -tc).bit_length()
            if p not in pivs:
                pivs[p] = t
                sat += 1
                break
            t ^= pivs[p]
        else:
            if t == 0:
                sat += 1  # automatically satisfied!
            else:
                skipped += 1  # inconsistent with higher-priority constraints!
    # Back-substitute to get exact solution vector!
    pkeys = sorted(pivs.keys())
    for p in reversed(pkeys):
        rp = pivs[p]
        for q in pkeys:
            if q < p and ((pivs[q] >> p) & 1):
                pivs[q] ^= rp
    sol = np.zeros(n_cols, dtype=np.uint8)
    for p, rp in pivs.items():
        if rp & 1:
            sol[p - 1] = 1
    return sol, sat, skipped

def main():
    t0 = time.time()
    # First check exact rank of extract_full_legal_taps!
    rng = np.random.default_rng(77)
    rx = rng.integers(1, N + 1, 600, dtype=np.int64)
    kr, qr, Pr, _, _ = adjust_pre_div2(rx)
    ur = 2 * Pr + H_CORR[(Pr >> 7) + 2048]
    keys, Ar = extract_full_legal_taps(qr, ur, kr)
    bas = {}
    for j in range(Ar.shape[1]):
        w = int.from_bytes(np.packbits(Ar[:, j], bitorder="little"), "little")
        while w:
            p = w.bit_length() - 1
            if p not in bas: bas[p] = w; break
            w ^= bas[p]
    print(f"Full legal BM_HEAD+BM taps: {len(keys)} features, GF(2) rank = {len(bas)}", flush=True)

    fit0 = angles_fit()
    d_cur = np.array(fit0["delta"], dtype=np.int64)
    b_cur = int(fit0["bias"])
    tap_cur = taps_dict_to_vec(SKIP_TAPS, keys)

    # Verify baseline skip reproduces exact 38,669,880!
    fails, mn_act, wx_act, tx, tsa, tso, _, _ = eval_active_and_opp_3m(tap_cur, keys, d_cur, b_cur, keep_thresh=65_000_000)
    print(f"[Round 0 BASELINE] fails={fails}, margin={mn_act} (x={wx_act}), tight(<65M)={len(tx)} [{time.time()-t0:.1f}s]", flush=True)
    assert fails == 0 and mn_act == 38669880

    best_margin = mn_act
    best_state = (tap_cur.copy(), d_cur.copy(), b_cur, mn_act, wx_act)

    # ALTERNATING ROUNDS: flip worst active inputs (where opposite parity is strictly better!) while protecting
    # ALL inputs whose opposite parity is < M_protect!
    for rnd in range(1, 10):
        # Partition tx into:
        #   - FLIP candidates: tsa < M_goal AND tso > tsa (sorted by tsa ascending — fix the TIGHTEST active points!)
        #   - PROTECT: tso < M_goal AND tsa >= M_goal (sorted by tso ascending — protect the MOST DANGEROUS opposite points!)
        #   Wait: also protect inputs where tsa < M_goal AND tso <= tsa (so we don't make them WORSE: want=0)!
        M_goal = int(mn_act * 1.15)
        # Actually priority order:
        #   1. First protect ALL inputs with tso <= 0 (so we NEVER create a failure, ~112 inputs? Wait: remember we solve
        #      for `delta_tap`! Wait: solving for `delta_tap` means `want = 0` for protect, `want = 1` for flip!)
        #   HOLD ON!! If we have 112 inputs with tso <= 0, protecting all 112 leaves 163 - 112 = 51 FREE DIMENSIONS
        #   to flip the ~51 tightest active inputs!!
        #   AND wait: if we instead allow `tso` down to `mn_act`? No, protecting ALL `tso < mn_act` (~220 > 163) would
        #   oversubscribe! Protecting `tso < M_prot` where `|protect| <= 135` leaves `~28` dimensions to flip!
        #   EVEN BETTER: if we try MULTIPLE `n_flip` in {5, 10, 15, 20, 30, 45}, and protect the `(rank - n_flip - 5)`
        #   lowest-`tso` points, check which gives the HIGHEST immediate `min_act` BEFORE even re-running LP!
        #   Wait: let's test `n_flip` in [8, 16, 28, 42] right in memory on `tx` (0.05s each!!)!
        kf_t, qf_t, Pf_t, _, _ = adjust_pre_div2(tx)
        uf_t = 2 * Pf_t + H_CORR[(Pf_t >> 7) + 2048]
        _, At = extract_full_legal_taps(qf_t, uf_t, kf_t)

        # Flip candidates: active < 62M and opp > active + 2M!
        flip_mask = (tsa < 62_000_000) & (tso > tsa + 2_000_000)
        flip_idx = np.flatnonzero(flip_mask)
        flip_idx = flip_idx[np.argsort(tsa[flip_idx])]
        # Protect candidates: opp < 55M and act >= opp!
        prot_mask = (~flip_mask) & (tso < 55_000_000)
        prot_idx = np.flatnonzero(prot_mask)
        prot_idx = prot_idx[np.argsort(tso[prot_idx])]

        print(f"\n[Round {rnd}] flip_cands={len(flip_idx)} (worst act={int(tsa[flip_idx[0]]) if len(flip_idx) else 0}), "
              f"prot_cands={len(prot_idx)} (tso<=0: {int(np.sum(tso[prot_idx]<=0))})", flush=True)

        # Try several (n_flip, prot_cap) settings and pick the one with highest resulting min(new_sa) on tx!
        best_cand = (-1 << 62, None)
        for n_flip in (6, 12, 20, 32, 48):
            nf = min(n_flip, len(flip_idx))
            # Priority list: first the nf tightest flip points (want=1), then ALL prot points sorted by tso ascending (want=0)!
            # Actually: protect ALL tso <= 0 FIRST (must not fail!), THEN flip nf tightest, THEN protect remaining tso < 55M!
            p_hard = prot_idx[tso[prot_idx] <= 20_000_000]
            p_soft = prot_idx[tso[prot_idx] > 20_000_000]
            order = np.concatenate([p_hard, flip_idx[:nf], p_soft])
            want = np.concatenate([
                np.zeros(len(p_hard), dtype=np.uint8),
                np.ones(nf, dtype=np.uint8),
                np.zeros(len(p_soft), dtype=np.uint8),
            ])
            delta, sat, sk = solve_gf2_greedy_priority(At[order], want, len(keys))
            flipped = (At @ delta) & 1
            new_sa = np.where(flipped == 1, tso, tsa)
            mn_new = int(new_sa.min())
            print(f"    try n_flip={nf:2d}: p_hard={len(p_hard)}, sat={sat}, skip={sk} -> new_min_on_tx={mn_new}", flush=True)
            if mn_new > best_cand[0]:
                best_cand = (mn_new, (tap_cur ^ delta, nf))

        if best_cand[1] is None or best_cand[0] <= 0:
            print("  No positive margin step found on tx; stopping.", flush=True)
            break
        tap_new, used_nf = best_cand[1]
        # Now run exact 3.13M cutting-plane LP for tap_new!
        mn_new, wx_new, d_new, b_new, tx_n, tsa_n, tso_n = fit_angles_3m(tap_new, keys, d_cur, b_cur, max_cp=5)
        eps = math.pi * max(1, mn_new) / (2**64) / 33
        ph = 33 * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0
        dph = ph - 238.634442596504
        print(f"  >>> [Round {rnd} AFTER LP] 3.13M margin = {mn_new} (x={wx_new}), phase = {ph:.4f} (dph = {dph:+.4f} T = {dph*36:+.2f} pts) [{time.time()-t0:.1f}s]", flush=True)
        if mn_new > best_margin:
            best_margin = mn_new
            best_state = (tap_new.copy(), d_new.copy(), b_new, mn_new, wx_new)
            # Save immediately!
            np.savez(Path(__file__).parent / "best_phase_boost.npz",
                     tap_vec=tap_new, d=d_new, bias=b_new, margin=mn_new, worst_x=wx_new)
            Path(__file__).with_name("best_phase_boost_taps.json").write_text(
                json.dumps({"margin": int(mn_new), "worst_x": int(wx_new), "dph": dph,
                            "taps": vec_to_taps_dict(tap_new, keys),
                            "delta": [int(x) for x in d_new], "bias": int(b_new)}, indent=2)
            )
            tap_cur, d_cur, b_cur, mn_act, tx, tsa, tso = tap_new, d_new, b_new, mn_new, tx_n, tsa_n, tso_n
        else:
            print("  Margin did not improve; stopping.", flush=True)
            break

    print(f"\n=== FINAL BEST MARGIN: {best_margin} (vs skip 38,669,880) ===", flush=True)

if __name__ == "__main__":
    main()
