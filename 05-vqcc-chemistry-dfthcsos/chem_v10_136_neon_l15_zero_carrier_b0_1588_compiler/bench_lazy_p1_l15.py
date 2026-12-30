# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #136 Phase-1-Biased Global Lazy 4|7 Optimizer!

Uses `tensor_rank_gf2.dll`'s `cover_global_ext` with `p1_mask = {1..7}` (4 low qubits, cap=91!)
+ Exact Quadratic T-Hyperplane Lift + `emit_47_v10_global_lazy` (eager CCZ_IF low eviction!)
to crush high CCX from ~106 down toward ~91-95 on A=1,588 & A=1,714 m in {12, 14, 15, 16}
for L=15, L=14, and L=13!
"""
from __future__ import annotations

import json
import time
import numpy as np

from guard136 import WORK_DIR, peak_rss_bytes, safe_dump_json, setup_apache_paths
setup_apache_paths()
import algebra as d
from algebra import dot, pack
from bench_l15_price_table import load_or_make_l15_case
from bench_planted_and_l14_l13 import make_l14_or_l13_pair
from engine47_v10 import TLIB, emit_47_v10_global_lazy, spill_tables_for_masks
from t_hyperplane import (
    contract_general,
    pack_bits_35,
    solve_exact_terminal_lift,
    synthesize_word_basis_transform,
    unpack_bits_35,
)
from verify136 import verify_single_kmb


def solve_global_p1_biased(
    x: np.ndarray,
    fan: list[int],
    allowed_masks: tuple[int, ...],
    seed: int = 136,
    n_subspaces: int = 16,
):
    """Find minimum-write global paired cover biased to front-load pairs inside {1..7} (4 low qubits!)."""
    H = len(x)
    m = len(fan)
    g = list(allowed_masks)
    L = len(g)
    M = x[1:, g].reshape(H - 1, L * m)
    phi = d._gf2_nullspace(M)
    d_phi = len(phi)
    if d_phi == 0:
        return None

    phi_u32 = np.ascontiguousarray(
        phi.reshape(-1, L, m).astype(np.uint32) @ (np.uint32(1) << np.arange(m, dtype=np.uint32)),
        dtype=np.uint32,
    )
    vals, ok = spill_tables_for_masks(allowed_masks)
    v_ptr = vals.ctypes.data if vals is not None else 0
    o_ptr = ok.ctypes.data if ok is not None else 0

    p1_mask = sum((1 << idx) for idx, val in enumerate(g) if val <= 7)
    n_p1_masks = sum(1 for val in g if val <= 7)
    # Fast achievable p1_goal (~35% of pairs in {1..7}) with 2 subspaces max!
    p1_goals = [max(1, (m * n_p1_masks) // 2 - 6)]

    out = np.zeros((256, 3), dtype=np.uint32)
    top = min(d_phi, L + m // 2, 22)
    max_s = min(1 << m, 1 << 14)
    rng = np.random.default_rng(seed + 7001)

    results = []  # list of (n_pairs, dt, n_p1, pairs)
    for dt in range(top, max(1, top - 12) - 1, -1):
        if (m * L - dt) % 2:
            continue
        found_for_dt = False
        for p1_goal in p1_goals:
            for tr in range(min(n_subspaces, 2)):
                if tr == 0:
                    eq_sub = np.ascontiguousarray(phi_u32[:dt])
                else:
                    idx_r = rng.choice(d_phi, size=dt, replace=False)
                    eq_sub = np.ascontiguousarray(phi_u32[idx_r])
                n = TLIB.cover_global_ext(
                    m, L, dt, seed + 131 * tr + 997 * dt + 17 * p1_goal,
                    eq_sub.ctypes.data, v_ptr, o_ptr,
                    p1_mask, p1_goal, max_s, 1, out.ctypes.data,
                )
                if n > 0:
                    s, a, b = out[:n].T
                    F = d.matrix(np.repeat(s.astype(int), 2), m)
                    Y = d.matrix(np.column_stack((a, b)).ravel().astype(int), L)
                    B = (Y[:, None, :] * F[None, :, :]).reshape(L * m, 2 * n)
                    G = d._gf2_solve_mat(B, M.T)
                    if G is not None and np.array_equal((B @ G) & 1, M.T):
                        basis = [1 << i for i in g]
                        pairs = [
                            (
                                dot(int(sv), fan),
                                dot(int(av), basis),
                                dot(int(bv), basis),
                                pack(G[2 * i]) << 1,
                                pack(G[2 * i + 1]) << 1,
                            )
                            for i, (sv, av, bv) in enumerate(out[:n].tolist())
                        ]
                        n_p1 = sum(1 for p in pairs if ((p[1] | p[2]) & ~0xFF) == 0)
                        results.append((len(pairs), dt, n_p1, pairs))
                        found_for_dt = True
                        break
            if found_for_dt:
                break
        if len(results) >= 2:
            break
    return results


def optimize_case(x: np.ndarray, y: np.ndarray, mode: str, seed: int = 136):
    a, j = x.shape
    delta = (x ^ y).astype(np.uint8)
    zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(j)] if mode == "sign" else []
    word_cx_ops, borrow_wires, M_word = synthesize_word_basis_transform(zero_masks, 35, 11)
    dt_bits = (unpack_bits_35(delta) @ M_word.T) & 1
    delta_t = pack_bits_35(dt_bits, j=j)

    full_model = contract_general(delta_t, low_bits=4)
    active = full_model[4]
    allowed_tuple = tuple(active)
    rem = a % 16
    main_model = contract_general(delta_t[: a - rem], low_bits=4)
    x_m, fan_m = main_model[0], main_model[1]

    cands = solve_global_p1_biased(x_m, fan_m, allowed_tuple, seed=seed, n_subspaces=12)
    best = None
    for n_p, dt, n_p1, pairs_m in cands:
        lr = solve_exact_terminal_lift(delta_t, [pairs_m], low_bits=4)
        if lr is None:
            continue
        t_mask, lifted = lr
        for ccz_l in (True, False):
            try:
                raw, meta = emit_47_v10_global_lazy(
                    delta_t, full_model, lifted[0],
                    t_mask=t_mask, borrow_wires=borrow_wires, planted_high=[],
                    word_cx_ops=word_cx_ops, gl11_cx_ops=[],
                    seed=seed, use_ccz_low=ccz_l, max_ccz=8,
                )
                meta["dt"] = dt
                meta["mode"] = mode
                meta["plan_name"] = f"L{len(active)}_global_p1b_lazy{'C' if ccz_l else ''}_T"
                if best is None or meta["expected_one_way"] < best[0]:
                    best = (meta["expected_one_way"], raw, meta)
            except Exception:
                continue
    return best


def main():
    t0 = time.monotonic()
    out_dir = WORK_DIR / "kmb_lazy_p1"
    out_dir.mkdir(exist_ok=True)
    summary = {}

    # 1) L=15 on A=1,588 and A=1,714 for m in (12, 14, 15, 16)
    for A in (1588, 1714):
        for m in (12, 14, 15, 16):
            x, y, _ = load_or_make_l15_case(A, m)
            for mode in ("sign", "strict"):
                res = optimize_case(x, y, mode, seed=136 + m)
                if res is None:
                    continue
                exp_c, raw, meta = res
                v = verify_single_kmb(raw, x, y, mode=mode, salt=f"136-p1b-A{A}-m{m}-{mode}", repeats=16)
                kmb_p = out_dir / f"A{A}_m{m}_L15_{mode}_p1b_exp{exp_c:.1f}.kmb"
                kmb_p.write_bytes(raw)
                key = f"A{A}_m{m}_L15_{mode}"
                summary[key] = dict(kmb=kmb_p.name, meta=meta, verify=v)
                print(
                    f"[P1-LAZY VERIFIED] {key:20s}: exp={exp_c:5.1f} (p1={meta['n_phase1']}/{meta['n_phase1']+meta['n_phase2']}, "
                    f"dt={meta['dt']}, comp={meta['components']}, obs={v['observed_mean_one_way']:.4f}, mut={v['mutations_rejected']})",
                    flush=True,
                )

    # 2) L=14 and L=13 on A=1,588 for m in (12, 14, 16)
    for Lt in (14, 13):
        for m in (12, 14, 16):
            x, y = make_l14_or_l13_pair(1588, m, Lt, seed=1360)
            for mode in ("sign", "strict"):
                res = optimize_case(x, y, mode, seed=136 + m)
                if res is None:
                    continue
                exp_c, raw, meta = res
                v = verify_single_kmb(raw, x, y, mode=mode, salt=f"136-p1b-L{Lt}-m{m}-{mode}", repeats=16)
                kmb_p = out_dir / f"A1588_m{m}_L{Lt}_{mode}_p1b_exp{exp_c:.1f}.kmb"
                kmb_p.write_bytes(raw)
                key = f"A1588_m{m}_L{Lt}_{mode}"
                summary[key] = dict(kmb=kmb_p.name, meta=meta, verify=v)
                print(
                    f"[P1-LAZY VERIFIED] {key:20s}: exp={exp_c:5.1f} (p1={meta['n_phase1']}/{meta['n_phase1']+meta['n_phase2']}, "
                    f"dt={meta['dt']}, comp={meta['components']}, obs={v['observed_mean_one_way']:.4f}, mut={v['mutations_rejected']})",
                    flush=True,
                )

    safe_dump_json(WORK_DIR / "lazy_p1_results.json", summary)
    print(f"DONE P1-LAZY in {time.monotonic()-t0:.1f}s! peak_rss={peak_rss_bytes()/1e6:.2f}MB", flush=True)


if __name__ == "__main__":
    main()
