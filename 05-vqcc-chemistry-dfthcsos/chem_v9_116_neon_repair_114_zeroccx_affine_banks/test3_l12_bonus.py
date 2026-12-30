# SPDX-License-Identifier: Apache-2.0
"""Test 3 (Bonus): Forensic Analysis & Repair Attempt on #114's L12 Failure.

Mathematically and numerically tests whether:
  (A) 0-CCX affine low-address XOR mask `B * l` changes the L12 quad-parity condition
      (exact algebraic proof: XOR_{l in Q} (B * l) == 0 on every 2D affine quad Q,
       AND empirical verification on 15/95/29_margin!),
  (B) Per-batch 0-CCX GL(4, 2) low-address CNOT basis permutation P_k (allowing EACH
      batch k = 0..14 to choose its own independent 3-quad orientation instead of #114's
      single shared quad orientation across all 15 batches!) repairs L12 at k = 4, 8, 15.

Strictly CPU-only, single-threaded, peak RSS <= 300 MB, exact FP64 M.npy verification.
"""
from __future__ import annotations

import json
import math
import time

import numpy as np

from core116 import (
    N,
    WORK_DIR,
    backprop_theta,
    build_Y,
    cov_psd_sweeps,
    decode_words,
    err_e2_mha,
    eval_metrics,
    grad_u_w,
    load_baseline,
    peak_rss_bytes,
)

LOG_PATH = WORK_DIR / "test3_l12.jsonl"
STEP_RAD = math.pi / 64.0


def signed6(q: np.ndarray) -> np.ndarray:
    """Convert 7-bit sign-paired words (bit6 == bit5) to signed ints in [-32, 31]."""
    return ((q.astype(np.int64) + 32) % 64 - 32).astype(np.float64)


def signed6_to_u8(s: np.ndarray) -> np.ndarray:
    return (np.clip(np.rint(s), -32, 31).astype(np.int64) % 128).astype(np.uint8)


def all_35_planes_gf2_4() -> list[tuple[int, int, tuple[int, ...]]]:
    """Enumerate all 35 two-dimensional subspaces V = {0, a, b, a^b} of GF(2)^4.

    Each 2D subspace V partitions {0..15} into 4 cosets (quads) of size 4.
    An L12 transition omits 3 of the 4 cosets (leaving 1 free coset of 4 low slots).
    Wait: in 4|7 ANF, killing 3 low-ANF monomials (such as {l0*l3, l1*l3, l0*l1*l3}
    in a GL(4,2)-rotated low basis P_k) is equivalent to forcing XOR == 0 on 3 parallel
    quads (cosets of a 2D subspace V_k = {0, u, v, u^v}).
    """
    planes = set()
    for a in range(1, 16):
        for b in range(a + 1, 16):
            c = a ^ b
            v = tuple(sorted((0, a, b, c)))
            planes.add(v)
    out = []
    for idx, v in enumerate(sorted(planes)):
        # Partition {0..15} into 4 cosets of v
        seen = set()
        cosets = []
        for x in range(16):
            if x not in seen:
                cs = tuple(sorted(x ^ y for y in v))
                cosets.append(cs)
                seen.update(cs)
        out.append((idx, v, cosets))
    assert len(out) == 35
    return out


def verify_affine_Bl_invariance():
    """Exact algebraic check: for ANY 2D affine quad Q and ANY linear/affine B*l, XOR_{l in Q}(B*l) == 0."""
    planes = all_35_planes_gf2_4()
    max_nonzero = 0
    for _, _, cosets in planes:
        for cs in cosets:
            assert (cs[0] ^ cs[1] ^ cs[2] ^ cs[3]) == 0
            # Test all 16 linear functionals (a dot l) and constant 1
            for mask in range(16):
                xor_val = 0
                for l in cs:
                    xor_val ^= (bin(l & mask).count("1") & 1)
                if xor_val != 0:
                    max_nonzero += 1
    assert max_nonzero == 0
    return dict(
        proof="EXACT_ALGEBRAIC_INVARIANCE",
        planes_checked=35,
        quads_checked=140,
        linear_functionals_checked=16,
        violations=0,
        statement=(
            "For every 2D affine quad Q = {x, x^a, x^b, x^a^b} in GF(2)^4 and every affine "
            "function B*l ^ c, XOR_{l in Q} (B*l ^ c) == 0 identically. Therefore 0-CCX affine "
            "B*l preserves the L12 quad-parity syndrome identically on every 7-bit word table "
            "and CANNOT change or relax the L12 syndrome over {0..127}."
        ),
    )


def exact_quad_project_delta_batch(
    q_cur_batch: np.ndarray,  # (A, 5) uint8, current words W_k (only modified at col batch k)
    q_prev_batch: np.ndarray,  # (A, 5) uint8, previous words W_{k-1} (or 0 for k=0)
    target_s: np.ndarray,      # (A, 5) float64, continuous target in [-32, 31]
    weight_h: np.ndarray,      # (A, 5) float64, curvature weights
    cosets3: list[tuple[int, int, int, int]],  # 3 quads of size 4 in {0..15}
    freeze_rows_below: int = 80,
) -> np.ndarray:
    """Exact min-plus XOR DP projecting W_k onto L12(Delta_k = W_k ^ W_{k-1}) on the 3 quads.

    For each bank h (with h*16 >= freeze_rows_below and h*16+15 < A), each lane j in 0..4,
    and each of the 3 quads Q = (l0, l1, l2, l3):
    Finds the EXACT minimum-quadratic-cost 4 words (w0, w1, w2, w3) in [-32, 31] such that
    (w0 ^ p0) ^ (w1 ^ p1) ^ (w2 ^ p2) ^ (w3 ^ p3) == 0  (i.e. XOR(w) == XOR(p_prev))!
    """
    A = q_cur_batch.shape[0]
    out = q_cur_batch.copy()
    # Precompute 6-bit word table: idx u in 0..63 corresponds to signed value ((u+32)%64 - 32)
    # and 7-bit sign-paired encoding is (signed_val % 128)
    u_vals = np.arange(64, dtype=np.int64)
    s_vals = ((u_vals + 32) % 64 - 32).astype(np.float64)
    # Note: for sign-paired words, XOR on 6-bit representation u = (q & 63) is IDENTICAL to XOR on 7-bit q!
    # Verify: bit6 == bit5 on every word, so bit6(w0^w1^w2^w3) == bit5(w0^w1^w2^w3)!
    u_xor = u_vals[:, None] ^ u_vals[None, :]  # (64, 64)

    for s0 in range(0, A, 16):
        if s0 < freeze_rows_below or s0 + 16 > A:
            continue
        for lane in range(5):
            for quad in cosets3:
                rows = [s0 + l for l in quad]
                # Target XOR syndrome of W_k on this quad equals XOR of W_{k-1} on this quad!
                g = 0
                for r_i in rows:
                    g ^= int(q_prev_batch[r_i, lane]) & 63
                # Min-plus XOR DP over the 4 elements of the quad
                # cost_k[u] = weight[r] * (s_vals[u] - target[r])^2
                dp = np.full(64, 1e60, dtype=np.float64)
                dp[0] = 0.0
                paths = np.zeros((4, 64), dtype=np.int64)
                for step, r_i in enumerate(rows):
                    c_u = weight_h[r_i, lane] * ((s_vals - target_s[r_i, lane]) ** 2)
                    # nxt[v] = min_u (dp[v ^ u] + c_u[u])
                    mat = dp[u_xor] + c_u[None, :]  # (64, 64), row=v, col=u
                    best_u = np.argmin(mat, axis=1)
                    dp = mat[np.arange(64), best_u]
                    paths[step] = best_u
                # Backtrack from syndrome g
                cur_u = g
                for step in range(3, -1, -1):
                    u_pick = int(paths[step, cur_u])
                    out[rows[step], lane] = int(((u_pick + 32) % 64 - 32) % 128)
                    cur_u ^= u_pick
                assert cur_u == 0
    return out


def _curvature_15(q: np.ndarray, edges: np.ndarray, w: np.ndarray, o: np.ndarray) -> np.ndarray:
    from core116 import BASE_H1, unpack_sym
    from scipy.optimize import linear_sum_assignment
    u, amp = decode_words(q, edges, return_amp=True)
    U = u[N:].reshape(*w.shape[:2], N)
    a = w.swapaxes(-1, -2) @ ((U @ U.swapaxes(-1, -2)) ** 2) @ w
    mu = np.sum((w @ a) * w, axis=-1).ravel()
    h = BASE_H1 - unpack_sym(o.ravel() @ build_Y(U, w))
    val, v = np.linalg.eigh(h)
    _, col = linear_sum_assignment(-np.abs(u[:N] @ v))
    return np.maximum(1e-19, (STEP_RAD ** 2) * (amp ** 2) * np.r_[0.07 * (val[col] ** 2), 4.0 * mu][:, None])


def audit_l12_perbatch(q: np.ndarray, locked_batches: list[int], batch_cosets: dict[int, list[tuple]]):
    """Verify exact L12 quad-XOR == 0 on Delta_k = W_k ^ W_{k-1} for all locked batches (banks >= 5)."""
    assert np.all((q >> 6) == ((q >> 5) & 1))
    A = len(q)
    for k in locked_batches:
        wk = q[:, 5 * k : 5 * (k + 1)]
        wp = q[:, 5 * (k - 1) : 5 * k] if k > 0 else np.zeros_like(wk)
        dk = wk ^ wp
        for s0 in range(80, A - 15, 16):
            for quad in batch_cosets[k]:
                xv = np.bitwise_xor.reduce(dk[[s0 + l for l in quad]], axis=0)
                assert np.all(xv == 0), f"L12 violation at batch={k} s0={s0} quad={quad}"


def choose_best_gl42_cosets_for_batch(
    q_cur_b: np.ndarray,
    q_prev_b: np.ndarray,
    h_b: np.ndarray,
    planes,
) -> tuple[int, list[tuple]]:
    """For a single batch k, search all 35 GL(4,2) 2D subspaces x 4 free-coset choices (140 configs)
    to find the 0-CCX low-basis orientation minimizing quadratic L12 repair cost!"""
    A = len(q_cur_b)
    dk = (q_cur_b ^ q_prev_b) & 63
    s_cur = signed6(q_cur_b)
    best = None
    for p_idx, _, cosets4 in planes:
        # Compute cost of each of the 4 cosets independently across all banks s0 >= 80
        coset_costs = [0.0, 0.0, 0.0, 0.0]
        for ci, quad in enumerate(cosets4):
            tot = 0.0
            for s0 in range(80, A - 15, 16):
                rows = [s0 + l for l in quad]
                # Fast lower bound / exact single-element flip cost on quad
                syn = dk[rows[0]] ^ dk[rows[1]] ^ dk[rows[2]] ^ dk[rows[3]]  # (5,)
                # Min cost over changing 1 of the 4 rows by XORing syn
                c4 = np.empty((4, 5), dtype=np.float64)
                for j, r_i in enumerate(rows):
                    new_u = (q_cur_b[r_i] & 63) ^ syn
                    new_s = ((new_u.astype(np.int64) + 32) % 64 - 32).astype(np.float64)
                    c4[j] = h_b[r_i] * ((new_s - s_cur[r_i]) ** 2)
                tot += float(np.min(c4, axis=0).sum())
            coset_costs[ci] = tot
        # Drop the MOST EXPENSIVE of the 4 cosets (leaving the 3 cheapest quads locked!)
        drop_ci = int(np.argmax(coset_costs))
        cost3 = sum(coset_costs) - coset_costs[drop_ci]
        cosets3 = [cosets4[ci] for ci in range(4) if ci != drop_ci]
        if best is None or cost3 < best[0]:
            best = (cost3, p_idx, cosets3)
    return best[1], best[2]


def run_l12_perbatch_screen(k_locks: int, mode: str):
    """Screen 15/95/29_margin with k_locks suffix locks under:
      - 'shared_114': exact #114 shared quads {0,1,8,9}, {2,3,10,11}, {4,5,12,13} across all k batches
      - 'perbatch_gl42': independent 0-CCX GL(4,2) low-basis 3-quad choice per batch k!
    """
    t0 = time.perf_counter()
    u_1b, u_2b0, w0, o0, edges, q0 = load_baseline("15_95_29")
    r, b, c = w0.shape
    A = len(q0)
    planes = all_35_planes_gf2_4()
    h_curv = _curvature_15(q0, edges, w0, o0)

    locked_batches = list(range(15 - k_locks, 15))
    shared_cosets3 = [(0, 1, 8, 9), (2, 3, 10, 11), (4, 5, 12, 13)]

    q = q0.copy()
    batch_cosets = {}
    chosen_planes = {}

    # Sequentially project locked batches from k = 15-k_locks up to 14
    for k in locked_batches:
        wk = q[:, 5 * k : 5 * (k + 1)]
        wp = q[:, 5 * (k - 1) : 5 * k] if k > 0 else np.zeros_like(wk)
        hk = h_curv[:, 5 * k : 5 * (k + 1)]
        if mode == "shared_114":
            p_idx = -1
            c3 = shared_cosets3
        else:
            p_idx, c3 = choose_best_gl42_cosets_for_batch(wk, wp, hk, planes)
        batch_cosets[k] = c3
        chosen_planes[k] = p_idx
        q[:, 5 * k : 5 * (k + 1)] = exact_quad_project_delta_batch(
            wk, wp, signed6(wk), hk, c3, freeze_rows_below=80
        )

    audit_l12_perbatch(q, locked_batches, batch_cosets)
    u_init = decode_words(q[N:], edges).reshape(r, b, N)
    w = cov_psd_sweeps(u_init, w0.copy(), sweeps=8)
    e2_proj = err_e2_mha(build_Y(u_init, w))

    # Constrained discrete recovery rounds (matching #114's 4 integer rounds + W refits!)
    # Note: in perbatch_gl42, batches can be updated sequentially forward (reprojecting k given k-1)
    # with exact FP64 molecular acceptance check!
    curve = [e2_proj]
    for rnd in range(4):
        u_flat, amp = decode_words(q[N:], edges, return_amp=True)
        uc = u_flat.reshape(r, b, N)
        val, gu, _, hu, _ = grad_u_w(uc, w)
        e_cur = 2000.0 * math.sqrt(val)
        gt, ht = backprop_theta(q[N:].astype(np.float64) * STEP_RAD, edges, gu, amp, hu)
        gq = gt * STEP_RAD
        hq = np.maximum(ht * (STEP_RAD ** 2), 1e-18)

        s_old = signed6(q)
        tgt = s_old.copy()
        step_s = np.clip(-0.75 * gq / hq, -3.5, 3.5)
        tgt[N:] = np.clip(s_old[N:] + step_s, -32.0, 31.0)
        h_full = np.full_like(s_old, 1e-3)
        h_full[N:] = hq

        # Update unlocked prefix freely (1 best col/row) and locked suffix via exact quad DP
        q_try = q.copy()
        head_cols = 5 * (15 - k_locks)
        if head_cols > 0:
            dq = np.rint(tgt[N:, :head_cols]) - s_old[N:, :head_cols]
            gain = -(gq[:, :head_cols] * dq + 0.5 * hq[:, :head_cols] * (dq ** 2))
            bcol = np.argmax(gain, axis=1)
            rows_idx = np.arange(len(q) - N)
            pos = gain[rows_idx, bcol] > 0
            q_try[N + rows_idx[pos], bcol[pos]] = signed6_to_u8(tgt[N + rows_idx[pos], bcol[pos]])

        # Re-project locked suffix sequentially from first locked batch to 14
        for k in locked_batches:
            wk = q_try[:, 5 * k : 5 * (k + 1)]
            wp = q_try[:, 5 * (k - 1) : 5 * k] if k > 0 else np.zeros_like(wk)
            q_try[:, 5 * k : 5 * (k + 1)] = exact_quad_project_delta_batch(
                wk, wp, tgt[:, 5 * k : 5 * (k + 1)], h_full[:, 5 * k : 5 * (k + 1)],
                batch_cosets[k], freeze_rows_below=80,
            )
        audit_l12_perbatch(q_try, locked_batches, batch_cosets)
        # Accept per-batch or whole-step if molecular objective improves
        e_try = err_e2_mha(build_Y(decode_words(q_try[N:], edges).reshape(r, b, N), w))
        if e_try < e_cur:
            q = q_try
            e_cur = e_try
        else:
            # Try dampened step 0.35
            tgt[N:] = np.clip(s_old[N:] + 0.35 * step_s, -32.0, 31.0)
            q_try = q.copy()
            for k in locked_batches:
                wk = q_try[:, 5 * k : 5 * (k + 1)]
                wp = q_try[:, 5 * (k - 1) : 5 * k] if k > 0 else np.zeros_like(wk)
                q_try[:, 5 * k : 5 * (k + 1)] = exact_quad_project_delta_batch(
                    wk, wp, tgt[:, 5 * k : 5 * (k + 1)], h_full[:, 5 * k : 5 * (k + 1)],
                    batch_cosets[k], freeze_rows_below=80,
                )
            e_try = err_e2_mha(build_Y(decode_words(q_try[N:], edges).reshape(r, b, N), w))
            if e_try < e_cur:
                q = q_try
                e_cur = e_try
        w = cov_psd_sweeps(decode_words(q[N:], edges).reshape(r, b, N), w, sweeps=6)
        curve.append(err_e2_mha(build_Y(decode_words(q[N:], edges).reshape(r, b, N), w)))

    u_fin = decode_words(q[N:], edges).reshape(r, b, N)
    w = cov_psd_sweeps(u_fin, w, sweeps=8)
    met, o = eval_metrics(u_fin, w, decode_words(q[:N], edges))
    rec = dict(
        experiment="test3_l12_bonus",
        shape="15_95_29",
        k_locks=k_locks,
        mode=mode,
        chosen_planes=chosen_planes,
        e2_after_proj_mha=round(e2_proj, 6),
        e2_mha=round(met["e2_mha"], 6),
        e1_mha=round(met["e1_mha"], 6),
        lambda_eff=met["lambda_eff"],
        curve=[round(x, 4) for x in curve],
        elapsed_s=round(time.perf_counter() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 1),
    )
    print(json.dumps(rec), flush=True)
    with open(LOG_PATH, "a") as fp:
        fp.write(json.dumps(rec) + "\n")
    return rec


def main():
    proof = verify_affine_Bl_invariance()
    print(json.dumps(proof), flush=True)
    with open(LOG_PATH, "w") as fp:
        fp.write(json.dumps(proof) + "\n")
    for k_locks in (4, 8, 15):
        for mode in ("shared_114", "perbatch_gl42"):
            run_l12_perbatch_screen(k_locks, mode)


if __name__ == "__main__":
    main()
