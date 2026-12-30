# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #140 Deliverable 1: Exact 64-Shot Verified Compiler Price Table
for A in {1311, 1406, 1408, 1473, 1501} (B=95 / B=111 / B=127 shapes).

For a given --A, compiles and 64-shot native Kickmix verifies (Q <= 128, 0 errors,
0 Z_POW, 11-12 mutation rejections):
  - Zero-carrier B0 (0 -> B0 -> 0, b6==b5)
  - Dense B1 (r=30, L=15, zero-carrier sign)
  - Pure L=15 (m in {22, 20, 18, 16, 14})
  - Planted Pure-High L=15 (m in {20, 18, 16, 14} with r_hi = 30 - m, ZERO 4-row coupling!)
    + Planted B0 (r_hi = 14, r_hi = 16)
  - Disjoint L=12 (m in {20, 16, 12})
  - Soft L=14 (m in {16, 12}) and Soft L=13 (m in {16, 12})
  - L=10 (m = 16)
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from guard140 import WORK_DIR, peak_rss_bytes, safe_dump_json, setup_apache_paths

setup_apache_paths()
from engine38_140 import compile_38_140
from engine38_zerostall_140 import compile_38_zerostall
from engine47_140 import compile_47_140
from t_hyperplane_140 import (
    contract_general,
    detect_invariant_controls,
    pack_bits_35,
    sample_joint_gl11_b95,
)
from verify140 import signok, verify_single_kmb


def make_zc_dense_pair(A: int, seed: int = 1400) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed + A)
    p6 = rng.integers(0, 64, size=(A, 5), dtype=np.uint8)
    B0 = (p6 | ((p6 & 32) << 1)).astype(np.uint8)
    q6 = rng.integers(0, 64, size=(A, 5), dtype=np.uint8)
    B1 = (q6 | ((q6 & 32) << 1)).astype(np.uint8)
    assert signok(B0) and signok(B1)
    return B0, B1


def make_pure_l15_pair(A: int, m: int, seed: int = 1400) -> tuple[np.ndarray, np.ndarray]:
    """Zero-carrier pair with exact rank m, L=15, and ZERO planted pure-high controls (copied bits are row-dependent)."""
    rng = np.random.default_rng(seed + 31 * A + 100 * m)
    all_30 = [(lane, bp) for bp in range(5, -1, -1) for lane in range(5)]
    active_cols = all_30[:m]
    copied_cols = all_30[m:]
    b0 = np.zeros((A, 35), dtype=np.uint8)
    b1 = np.zeros((A, 35), dtype=np.uint8)
    for lane, bp in active_cols:
        c = 7 * lane + bp
        b0[:, c] = rng.integers(0, 2, size=A, dtype=np.uint8)
        b1[:, c] = rng.integers(0, 2, size=A, dtype=np.uint8)
    for lane, bp in copied_cols:
        c = 7 * lane + bp
        v = rng.integers(0, 2, size=A, dtype=np.uint8)
        b0[:, c] = v
        b1[:, c] = v
    for lane in range(5):
        b0[:, 7 * lane + 6] = b0[:, 7 * lane + 5]
        b1[:, 7 * lane + 6] = b1[:, 7 * lane + 5]
    B0, B1 = pack_bits_35(b0, j=5), pack_bits_35(b1, j=5)
    _, fan, _, _, act = contract_general((B0 ^ B1).astype(np.uint8), low_bits=4)
    det = detect_invariant_controls(B0, B1, low_bits=4)
    assert len(fan) == m and len(act) == 15 and len(det["planted_high_masks"]) == 0
    return B0, B1


def make_planted_l15_pair(A: int, m: int, r_high: int, seed: int = 1400) -> tuple[np.ndarray, np.ndarray]:
    """Zero-carrier pair with exact rank m, L=15, and r_high planted pure-high controls P*x_k = H(h)."""
    assert r_high <= 30 - m
    rng = np.random.default_rng(seed + 37 * A + 100 * m + 7 * r_high)
    H = (A + 15) // 16
    h_idx = np.arange(A) // 16
    all_30 = [(lane, bp) for bp in range(5, -1, -1) for lane in range(5)]
    active_cols = all_30[:m]
    planted_cols = all_30[m : m + r_high]
    copied_cols = all_30[m + r_high :]
    b0 = np.zeros((A, 35), dtype=np.uint8)
    b1 = np.zeros((A, 35), dtype=np.uint8)
    for lane, bp in active_cols:
        c = 7 * lane + bp
        b0[:, c] = rng.integers(0, 2, size=A, dtype=np.uint8)
        b1[:, c] = rng.integers(0, 2, size=A, dtype=np.uint8)
    for lane, bp in copied_cols:
        c = 7 * lane + bp
        v = rng.integers(0, 2, size=A, dtype=np.uint8)
        b0[:, c] = v
        b1[:, c] = v
    for lane, bp in planted_cols:
        c = 7 * lane + bp
        h_vec = rng.integers(0, 2, size=H, dtype=np.uint8)
        v = h_vec[h_idx]
        b0[:, c] = v
        b1[:, c] = v
    for lane in range(5):
        b0[:, 7 * lane + 6] = b0[:, 7 * lane + 5]
        b1[:, 7 * lane + 6] = b1[:, 7 * lane + 5]
    B0, B1 = pack_bits_35(b0, j=5), pack_bits_35(b1, j=5)
    _, fan, _, _, act = contract_general((B0 ^ B1).astype(np.uint8), low_bits=4)
    det = detect_invariant_controls(B0, B1, low_bits=4)
    assert len(fan) == m and len(act) == 15 and len(det["planted_high_masks"]) == r_high
    return B0, B1


def make_omitted_pair(A: int, m: int, L_target: int, seed: int = 1400) -> tuple[np.ndarray, np.ndarray]:
    """Zero-carrier pair with exact rank m and canonical L in {14, 13, 12, 10}."""
    assert L_target in (14, 13, 12, 10)
    rng = np.random.default_rng(seed + 41 * A + 1000 * L_target + 31 * m)
    H = (A + 15) // 16
    p6 = rng.integers(0, 64, size=(A, 5), dtype=np.uint8)
    prev = (p6 | ((p6 & 32) << 1)).astype(np.uint8)
    all_30 = [(lane, bp) for bp in range(5, -1, -1) for lane in range(5)]
    active_cols = all_30[:m]
    d_bits = np.zeros((H, 16, 35), dtype=np.uint8)
    for lane, bp in active_cols:
        c = 7 * lane + bp
        vals = rng.integers(0, 2, size=(H, 16), dtype=np.uint8)
        if L_target == 14:
            # Omit {15}: XOR_{l=0..15} == 0
            vals[:, 15] = np.bitwise_xor.reduce(vals[:, :15], axis=1)
        elif L_target == 13:
            # Omit {14, 15}: XOR_{even} == 0 and XOR_{odd} == 0
            vals[:, 14] = np.bitwise_xor.reduce(vals[:, 0:14:2], axis=1)
            vals[:, 15] = np.bitwise_xor.reduce(vals[:, 1:15:2], axis=1)
        elif L_target == 12:
            # Omit {9, 11, 13}: quartets {0,1,8,9}, {2,3,10,11}, {4,5,12,13} XOR to 0!
            for a0, a1, a2, a3 in ((0, 1, 8, 9), (2, 3, 10, 11), (4, 5, 12, 13)):
                vals[:, a3] = vals[:, a0] ^ vals[:, a1] ^ vals[:, a2]
        elif L_target == 10:
            # Omit {9, 11, 13, 14, 15}: ANF coefficients at masks {9,11,13,14,15} == 0
            # Equivalently build random ANF on the 10 allowed masks + mask 0 and inverse Mobius!
            anf = np.zeros((H, 16), dtype=np.uint8)
            for mk in (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12):
                anf[:, mk] = rng.integers(0, 2, size=H, dtype=np.uint8)
            vals = anf.copy()
            for b_i in range(4):
                b = 1 << b_i
                for idx in range(16):
                    if idx & b:
                        vals[:, idx] ^= vals[:, idx ^ b]
        d_bits[:, :, c] = vals
        if bp == 5:
            d_bits[:, :, 7 * lane + 6] = vals
    delta = pack_bits_35(d_bits.reshape(H * 16, 35)[:A], j=5)
    nxt = (prev ^ delta).astype(np.uint8)
    assert signok(nxt)
    _, fan, _, _, act = contract_general(delta, low_bits=4)
    assert len(fan) == m and len(act) == L_target, f"Expected m={m} L={L_target}, got m={len(fan)} L={len(act)}"
    return prev, nxt


def compile_dense_best(prev: np.ndarray, nxt: np.ndarray, A: int, seed: int) -> tuple[bytes, dict, str]:
    """Race Zero-Stall 3|8 (tuned nl + GL(11,2)) AND g0-trim 3|8 (GL(11,2)), picking lowest verified cost!"""
    cands = []
    # Empirically tuned n_pref_lock per A for Zero-Stall 3|8:
    nl_map = {1311: (16, 20), 1406: (14, 18), 1408: (14, 18), 1473: (10, 12), 1501: (10, 12)}
    nls = nl_map.get(A, (14, 18))
    rng = np.random.default_rng(seed + 777)
    shears = [(None, 0)] + [sample_joint_gl11_b95(A, 3, rng, allow_high_perm=True) for _ in range(3)]

    # 1) Zero-stall 3|8 on identity + 3 Joint GL(11,2) shears!
    for si, (M, c) in enumerate(shears):
        for nl in (nls if si == 0 else (nls[0],)):
            try:
                raw, meta, vm = compile_38_zerostall(
                    prev, nxt, mode="sign", use_t_hyperplane=True,
                    n_pref_lock=nl, n_keep_anc=4, seed=seed + 19 * si + 3 * nl,
                    nseeds_plane=8, gl11_M=M, gl11_c=c,
                )
                meta["gl11_idx"] = si
                cands.append((meta["expected_one_way"], raw, meta, vm))
                if meta["recomp_w"] == 0 and meta["ccz_if"] == 0 and meta["terminal_bridges"] == 0 and meta["components"]["writes"] <= 96:
                    return raw, meta, vm
            except Exception:
                continue

    # 2) Also race g0-trim / staged 3|8 on identity + 2 Joint GL(11,2) shears!
    for si, (M, c) in enumerate(shears[:3]):
        for g0c in ((None, 6) if si == 0 else (None,)):
            try:
                raw, meta, vm = compile_38_140(
                    prev, nxt, mode="sign", use_t_hyperplane=True, g0_cap=g0c, iq=22, nanchor=5,
                    seed=seed + 31 * si, nseeds_plane=16, speed=8.0, gl11_M=M, gl11_c=c,
                )
                meta["gl11_idx"] = si
                cands.append((meta["expected_one_way"], raw, meta, vm))
            except Exception:
                continue

    assert cands, f"All dense 3|8 compilers failed for A={A}"
    cands.sort(key=lambda t: t[0])
    return cands[0][1], cands[0][2], cands[0][3]


def run_for_A(A: int, save_kmb: bool = True):
    t0 = time.monotonic()
    kmb_dir = WORK_DIR / f"kmb_price_A{A}"
    if save_kmb:
        kmb_dir.mkdir(exist_ok=True)
    res = dict(A=A, H16=(A + 15) // 16, rem16=A % 16, H8=(A + 7) // 8, rem8=A % 8, entries={})

    def record_entry(key: str, x: np.ndarray, y: np.ndarray, raw: bytes, meta: dict, vm: str):
        v = verify_single_kmb(raw, x, y, mode=vm, salt=f"140-A{A}-{key}", repeats=16)
        assert v["verified"] and v["qubits"] <= 128 and v["z_pow"] == 0
        kmb_name = f"A{A}_{key}_exp{meta['expected_one_way']:.1f}.kmb"
        if save_kmb:
            (kmb_dir / kmb_name).write_bytes(raw)
        res["entries"][key] = dict(kmb=kmb_name, meta=meta, verify=v)
        print(
            f"[A={A} VERIFIED] {key:18s}: exp={meta['expected_one_way']:5.1f} "
            f"(ccx={v['ccx']}, ccz={v['ccz_if']}, eng={meta['engine']}, T={int(meta.get('t_hyperplane', False))}, "
            f"comp={meta['components']}) obs={v['observed_mean_one_way']:.5f} mut={v['mutations_rejected']} "
            f"rss={v['peak_rss_mb']}MB",
            flush=True,
        )
        safe_dump_json(WORK_DIR / f"price_table_A{A}.json", res)

    # 1) Dense B0 (zero-carrier) & Dense B1 (r=30, L=15)
    B0, B1 = make_zc_dense_pair(A, seed=1400)
    z0 = np.zeros_like(B0)
    raw, meta, vm = compile_dense_best(z0, B0, A, seed=1401)
    record_entry("B0_zc", z0, B0, raw, meta, vm)
    raw, meta, vm = compile_dense_best(B0, B1, A, seed=1402)
    record_entry("B1_dense_r30", B0, B1, raw, meta, vm)

    # 2) Pure L=15 (m in {22, 20, 18, 16, 14})
    for m in (22, 20, 18, 16, 14):
        x, y = make_pure_l15_pair(A, m, seed=1400)
        raw, meta, vm = compile_47_140(
            x, y, mode="sign", use_t_hyperplane=True, use_planted_high=False,
            n_gl11=2, n_subspaces=32, seed=1410 + m,
        )
        record_entry(f"L15_m{m}", x, y, raw, meta, vm)

    # 3) Planted Pure-High L=15 (m in {20, 18, 16, 14}, r_hi = 30 - m) + Planted B0 (r_hi=14, 16)
    for m in (20, 18, 16, 14):
        r_hi = 30 - m
        x, y = make_planted_l15_pair(A, m, r_hi, seed=1400)
        raw, meta, vm = compile_47_140(
            x, y, mode="planted", use_t_hyperplane=True, use_planted_high=True,
            n_gl11=1, n_subspaces=32, seed=1420 + m,
        )
        record_entry(f"PL15_m{m}_r{r_hi}", x, y, raw, meta, vm)
        if m in (16, 14):
            # Also price B0 when r_hi LSBs of B0 are pure-high H(h) (0 mixed low dependence on those r_hi bits!)
            raw0, meta0, vm0 = compile_47_140(
                z0, x, mode="sign", use_t_hyperplane=True, use_planted_high=False,
                n_gl11=1, n_subspaces=32, seed=1430 + m,
            )
            record_entry(f"PL15_B0_m{m}", z0, x, raw0, meta0, vm0)

    # 4) Disjoint L=12 (m in {20, 16, 12})
    for m in (20, 16, 12):
        x, y = make_omitted_pair(A, m, 12, seed=1400)
        raw, meta, vm = compile_47_140(
            x, y, mode="sign", use_t_hyperplane=True, use_planted_high=False,
            n_gl11=2, n_subspaces=32, seed=1440 + m,
        )
        record_entry(f"L12_m{m}", x, y, raw, meta, vm)

    # 5) Soft L=14 (m in {16, 12}) & Soft L=13 (m in {16, 12})
    for L_t in (14, 13):
        for m in (16, 12):
            x, y = make_omitted_pair(A, m, L_t, seed=1400)
            raw, meta, vm = compile_47_140(
                x, y, mode="sign", use_t_hyperplane=True, use_planted_high=False,
                n_gl11=0, n_subspaces=32, seed=1450 + 10 * L_t + m,
            )
            record_entry(f"L{L_t}_m{m}", x, y, raw, meta, vm)

    # 6) L=10 (m = 16)
    x, y = make_omitted_pair(A, 16, 10, seed=1400)
    raw, meta, vm = compile_47_140(
        x, y, mode="sign", use_t_hyperplane=True, use_planted_high=False,
        n_gl11=0, n_subspaces=32, seed=1490,
    )
    record_entry("L10_m16", x, y, raw, meta, vm)

    res["elapsed_s"] = round(time.monotonic() - t0, 2)
    res["peak_rss_mb"] = round(peak_rss_bytes() / 1e6, 2)
    safe_dump_json(WORK_DIR / f"price_table_A{A}.json", res)
    print(f"=== DONE A={A} in {res['elapsed_s']}s! peak_rss={res['peak_rss_mb']}MB ===", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--A", type=int, required=True)
    args = ap.parse_args()
    run_for_A(args.A)
