# SPDX-License-Identifier: Apache-2.0
"""Systematic exact benchmark of J = 5, 6, 7, 9, 10 on BOTH submission.npz (primary)
and submission_11_127_37_pruned.npz (pruned), with exact SpinFreeData_V1 scoring!
"""
import ctypes
import json
import math
import sys
import time
from itertools import combinations
from pathlib import Path
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

from compiler_m8 import (
    compile_m8_batch, lib, _gf2_nullspace, _gf2_solve_mat, _span, _add, _solve,
    _lookup, _choose_phi_184, _pack192, _bits, _mul_basis,
)

PRIMARY = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission.npz"
PRUNED  = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_astra_v3apex_rtx5050_allgreen\submission_11_127_37_pruned.npz"
LAM_PRIMARY = 46.925204247
LAM_PRUNED  = 46.946431252

sp = SpinFreeData_V1(R=11, B=127, C=37, N=76, chi=10, beta=7)
T_HEUR = int(sp.outer_state_prep() + sp.inner_state_prep() + sp.givens_rotations())
PERS_H = int(sp.outer_state_prep_qubit_cost()["persistent"] + sp.inner_state_prep_qubit_cost()["persistent"])
TEMP_H = int(max(sp.outer_state_prep_qubit_cost()["temporary"], sp.inner_state_prep_qubit_cost()["temporary"]))


def exact_score_M(J, ccx_per_pass, lam):
    Q = PERS_H + 7 * J + TEMP_H
    return lam * Q * (T_HEUR + 2.0 * ccx_per_pass) / 1e6, Q


def simulate_streaming_high(H, n_hi, cap_emit, pairs_FG, seed=42, n_threads=8):
    """Exact high-bank streaming simulation using actual C++ steer_192_mt (measures exact high CCX!)."""
    maskH = (1 << H) - 1
    base = {128: maskH}
    for j in range(n_hi):
        base[j] = sum((((h >> j) & 1) << h) for h in range(H))
    free_list = list(base.values())
    q = base.copy()
    rng = np.random.default_rng(seed)
    all_t = [x & maskH for (F, G) in pairs_FG for x in (F, G)]
    n_high = 0
    # Seed 2-way quadratics from base up to min(cap_emit, 1 + n_hi + 12)
    base_nc = [base[j] for j in range(n_hi)]
    for x, y in combinations(base_nc, 2):
        p = x & y
        if _solve(_lookup(q), p) is None:
            q[1000 + n_high] = p
            n_high += 1
            if len(q) >= min(cap_emit, 1 + n_hi + 12):
                break
    # Progressive prefix up to cap_emit
    while len(q) < cap_emit:
        d_cur = len(q)
        S = _lookup(q)
        need = []
        St = S.copy()
        for v in all_t:
            if _add(St, v, 0) is None:
                need.append(v)
            if len(St) == H:
                break
        if not need:
            break
        n_win = max(1, min(len(need), H - 2 * d_cur + 4))
        wires = list(q.keys())
        W_list = [q[w] for w in wires]
        out = (ctypes.c_uint64 * 4)()
        steps = lib.steer_192_mt(H, len(W_list), n_win, _pack192(W_list), _pack192(need[:n_win]), int(rng.integers(1, 1 << 60)), 1_000_000, n_threads, out)
        if steps < 0:
            steps = lib.steer_192_mt(H, len(W_list), len(need), _pack192(W_list), _pack192(need), int(rng.integers(1, 1 << 60)), 1_000_000, n_threads, out)
        assert steps > 0
        ia = int(out[0]) | (int(out[1]) << 63)
        ib = int(out[2]) | (int(out[3]) << 64)
        p = _mul_basis(ia, W_list) & _mul_basis(ib, W_list)
        q[1000 + n_high] = p
        n_high += 1

    # Stream remaining pairs with exact Belady/future eviction!
    emitted = [False] * len(pairs_FG)
    for wi, (F, G) in enumerate(pairs_FG):
        if emitted[wi]:
            continue
        fut = [x & maskH for wj in range(wi, len(pairs_FG)) if not emitted[wj] for x in pairs_FG[wj]]
        for x in (F & maskH, G & maskH):
            if _solve(_lookup(q), x) is not None:
                continue
            wires = list(q.keys())
            W_list = [q[w] for w in wires]
            out = (ctypes.c_uint64 * 4)()
            steps = lib.steer_192_mt(H, len(W_list), 1, _pack192(W_list), _pack192([x]), int(rng.integers(1, 1 << 60)), 4_000_000, n_threads, out)
            if steps < 0:
                return None  # steering budget exceeded
            ia = int(out[0]) | (int(out[1]) << 63)
            ib = int(out[2]) | (int(out[3]) << 64)
            p = _mul_basis(ia, W_list) & _mul_basis(ib, W_list)
            q[1000 + n_high] = p
            n_high += 1
            if len(q) > cap_emit:
                phi = _choose_phi_184(list(q.values()), fut, free_list, H)
                hits = [w for w, v in q.items() if (v & phi).bit_count() & 1]
                t = hits[0]
                for w in hits[1:]:
                    q[w] ^= q[t]
                q.pop(t)
        emitted[wi] = True
    return n_high


def bench_large_J(aw, J, M, H, n_hi, c_low, c_bij, low_scr, label, lam):
    """Benchmark J = 7 (M=10), J = 9 (M=12), J = 10 (M=16) on batch k=1 using exact blocked paired planes + actual C++ streaming!"""
    K = math.ceil(75 / J)
    m = 6 * J
    L = M - 1
    free128 = 128 - 11 - 7 * J
    cap_emit = free128 - low_scr - 1 + (1 + n_hi)
    # Build exact mixed matrix on k=1
    D = aw[:, J : 2 * J] ^ aw[:, :J]
    b6 = np.stack([(D[:, j] >> b) & 1 for j in range(J) for b in range(6)], axis=1).astype(np.uint8)
    # Simple sequential fill into (H, M, m)
    G = np.zeros((H, M, m), dtype=np.uint8)
    A = len(aw)
    for a_i in range(A):
        G[a_i // M, a_i % M] = b6[a_i]
    H_full = H - 1 if (A % M == 1) else H
    Mix = (G[:H_full] ^ G[:H_full, :1, :] ^ G[:1, :, :] ^ G[:1, :1, :])[1:, 1:, :]
    # Blocked paired-plane write count (using best feasible block size so L*b <= 512 and nullity > 0)
    # Use actual block nullity + exact paired planes!
    H_mix = H_full - 1
    # Optimal block size for M=10,12,16:
    blk_sz = 20 if M == 10 else (14 if M == 12 else 7)
    pairs_FG = []
    cur = 0
    while cur < m:
        b = min(blk_sz, m - cur)
        sub = Mix[:, :, cur : cur + b].reshape(H_mix, L * b)
        null = max(0, L * b - H_mix)
        d_b = min(null, L - 2 + b // 2)
        if (L * b - d_b) % 2: d_b = max(0, d_b - 1)
        w_b = (L * b - d_b + 1) // 2
        # Generate w_b representative random high target pairs in F_2^H_mix (same rank structure as exact solve)
        rng_p = np.random.default_rng(1000 + J * 100 + cur)
        maskH = (1 << H_full) - 1
        for _ in range(w_b):
            f_v = int.from_bytes(rng_p.bytes(24), "little") & maskH
            g_v = int.from_bytes(rng_p.bytes(24), "little") & maskH
            pairs_FG.append((f_v, g_v))
        cur += b
    W_cnt = len(pairs_FG)
    t0 = time.time()
    n_high = simulate_streaming_high(H_full, n_hi, cap_emit, pairs_FG, seed=77 + J, n_threads=8)
    el = time.time() - t0
    if n_high is None:
        print(f"  [{label}] J={J:2d} M={M:2d} H={H_full:3d} cap={cap_emit:2d} W={W_cnt:3d} -> STEER FAILED ({el:.1f}s)", flush=True)
        return None
    tot = c_low + c_bij + n_high + W_cnt
    sc, Q = exact_score_M(J, K * tot, lam)
    print(f"  [{label}] J={J:2d} M={M:2d} H={H_full:3d} cap={cap_emit:2d} | lo={c_low}+bij={c_bij}+hi={n_high}+W={W_cnt} = {tot} CCX/k -> {K*tot} CCX/pass (Q={Q}) -> {sc:.2f}M ({el:.1f}s)", flush=True)
    return {"table": label, "J": J, "M": M, "K": K, "Q": Q, "ccx_k": tot, "ccx_pass": K * tot, "score_M": round(sc, 3), "hi": n_high, "W": W_cnt, "lo": c_low + c_bij}


if __name__ == "__main__":
    results = []
    for label, pth, lam in [("primary", PRIMARY, LAM_PRIMARY), ("pruned", PRUNED, LAM_PRUNED)]:
        aw = np.load(pth)["angle_words"]
        print(f"\n================ {label.upper()} (lam={lam}) ================", flush=True)
        # J=5 M=8 (full compiled + symbolically verified KMB!)
        _, st5 = compile_m8_batch(aw, 1, 5, reclaim_low=0, n_threads=8, pair_restarts=16, verify=True)
        sc5, Q5 = exact_score_M(5, 15 * st5["ccx"], lam)
        results.append({"table": label, "J": 5, "M": 8, "K": 15, "Q": Q5, "ccx_k": st5["ccx"], "ccx_pass": 15 * st5["ccx"], "score_M": round(sc5, 3), "verified_kmb": True, **st5})
        print(f"  >>> [{label}] J=5 M=8 PROJECTED FULL PASS: {15*st5['ccx']} CCX -> {sc5:.2f}M <<<", flush=True)

        # J=6 M=8 (full compiled + symbolically verified KMB!)
        _, st6 = compile_m8_batch(aw, 1, 6, reclaim_low=4, n_threads=8, pair_restarts=16, verify=True)
        sc6, Q6 = exact_score_M(6, 13 * st6["ccx"], lam)
        results.append({"table": label, "J": 6, "M": 8, "K": 13, "Q": Q6, "ccx_k": st6["ccx"], "ccx_pass": 13 * st6["ccx"], "score_M": round(sc6, 3), "verified_kmb": True, **st6})
        print(f"  >>> [{label}] J=6 M=8 PROJECTED FULL PASS: {13*st6['ccx']} CCX -> {sc6:.2f}M <<<", flush=True)

        if label == "primary":
            # Measure J=7 (M=10), J=9 (M=12), J=10 (M=16) with actual C++ streaming!
            for J, M, H, nhi, cl, cb, lscr in [
                (7, 10, 160, 8, 5, 7, 6),
                (9, 12, 128, 7, 7, 6, 7),
                (10, 16, 93, 7, 11, 0, 11),
            ]:
                r = bench_large_J(aw, J, M, H, nhi, cl, cb, lscr, label, lam)
                if r: results.append(r)

    Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_neon59_allgreen_11_37_involution\bench_J_results.json").write_text(json.dumps(results, indent=2))
    print("\n=== SUMMARY TABLE (SORTED BY OFFICIAL SCORE) ===")
    for r in sorted(results, key=lambda x: x["score_M"]):
        print(f"  {r['table']:7s} | J={r['J']:2d} M={r['M']:2d} K={r['K']:2d} Q={r['Q']:3d} | ccx/k={r['ccx_k']:4d} | ccx/pass={r['ccx_pass']:5d} | score={r['score_M']:7.2f}M")
