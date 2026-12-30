# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #136 Deliverables 1B, 3A, 3C:
  1) Zero-Carrier B0 25-Active-Bit (b6==b5==b4, 10 free CX zero qubits) vs 30-Active-Bit (b6==b5, 5 free CX)
     on A=1,588 and A=1,714!
  2) Explicit Tail-Bank h=99 Peeling (compile_47_tail_peel_h99) A/B vs 0-CCX Exact Quadratic T-Hyperplane
     on A=1,588 (r30, r16 L12, r20 L12, r16 L15)!
  3) A=1,714 Follower Wall Smashing (r16 L12, r16 L10, r12 L12, r20 L12) with Exact Quadratic T-Hyperplane!
  4) #134 (A=1,473, 3,597 CCX) Shave Check on B0 (279), B1 (270), and B4 (225)!
"""
from __future__ import annotations

import time
import numpy as np

from guard136 import DIR_112, DIR_124, INP_129, INP_24_DIAG, WORK_DIR, peak_rss_bytes, safe_dump_json
from engine38_v10 import compile_38_v10
from engine47_v10 import compile_47_tail_peel_h99, compile_47_v10
from t_hyperplane import contract_general, pack_bits_35, sample_joint_gl11_bijection, unpack_bits_35
from gl11_shears import rotate_table
from verify136 import verify_single_kmb


def main():
    t0 = time.monotonic()
    out_dir = WORK_DIR / "kmb_deliverables_1_3"
    out_dir.mkdir(exist_ok=True)
    report = {}

    # =========================================================================
    # 1) ZERO-CARRIER B0: 25-Active-Bit (10 free CX zeros) control on A=1,588 & A=1,714!
    # =========================================================================
    print("=== 1) ZERO-CARRIER B0 25-ACTIVE-BIT (10 FREE CX ZEROS) ===", flush=True)
    w1588 = np.load(INP_24_DIAG)["angle_words"].astype(np.uint8)
    B0_1588_30 = w1588[:, :5].copy()
    # Build 25-active-bit canonical zero-carrier B0: b6 == b5 == b4 (words in {0..15, 112..127} -> 25 active bits + 10 free zeros!)
    b_bits = unpack_bits_35(B0_1588_30).copy()
    for lane in range(5):
        b_bits[:, 7 * lane + 5] = b_bits[:, 7 * lane + 4]
        b_bits[:, 7 * lane + 6] = b_bits[:, 7 * lane + 4]
    B0_1588_25 = pack_bits_35(b_bits, j=5)
    z0_1588 = np.zeros_like(B0_1588_25)

    # Compile 25-active-bit B0 on A=1,588 in BOTH 4|7 and 3|8!
    raw_25_47, meta_25_47, vm_25_47 = compile_47_v10(z0_1588, B0_1588_25, mode="zero_mask", max_borrow_zero=10, n_gl11=1, seed=136)
    v_25_47 = verify_single_kmb(raw_25_47, z0_1588, B0_1588_25, mode=vm_25_47, zero_rels=meta_25_47["zero_rels"], salt="136-b025-47", repeats=16)
    print(
        f"[B0 25-BIT 4|7 VERIFIED] A=1588: exp={meta_25_47['expected_one_way']:5.1f} "
        f"(borrow={meta_25_47['n_borrow_zero']}, comp={meta_25_47['components']}, obs={v_25_47['observed_mean_one_way']:.4f}, mut={v_25_47['mutations_rejected']})",
        flush=True,
    )
    raw_25_38, meta_25_38, vm_25_38 = compile_38_v10(
        z0_1588, B0_1588_25, mode="zero_mask", borrow_count=10, use_t_hyperplane=True,
        nanchor=3, seed=136, speed=4.0, cap=20, locksize=10,
    )
    v_25_38 = verify_single_kmb(raw_25_38, z0_1588, B0_1588_25, mode=vm_25_38, zero_rels=meta_25_38["zero_rels"], salt="136-b025-38", repeats=16)
    print(
        f"[B0 25-BIT 3|8 VERIFIED] A=1588: exp={meta_25_38['expected_one_way']:5.1f} "
        f"(borrow={meta_25_38['n_borrow_zero']}, T={meta_25_38['t_hyperplane']}, comp={meta_25_38['components']}, "
        f"obs={v_25_38['observed_mean_one_way']:.4f}, mut={v_25_38['mutations_rejected']})",
        flush=True,
    )
    (out_dir / f"A1588_B0_25bit_38_exp{meta_25_38['expected_one_way']:.1f}.kmb").write_bytes(raw_25_38)
    (out_dir / f"A1588_B0_25bit_47_exp{meta_25_47['expected_one_way']:.1f}.kmb").write_bytes(raw_25_47)

    # Also 25-active-bit B0 on A=1,714!
    p17 = np.load(DIR_124 / "cases/A1714_J5_r30_L15_sign/pair.npz")
    B0_1714_30 = p17["nxt"].astype(np.uint8)
    b17_bits = unpack_bits_35(B0_1714_30).copy()
    for lane in range(5):
        b17_bits[:, 7 * lane + 5] = b17_bits[:, 7 * lane + 4]
        b17_bits[:, 7 * lane + 6] = b17_bits[:, 7 * lane + 4]
    B0_1714_25 = pack_bits_35(b17_bits, j=5)
    z0_1714 = np.zeros_like(B0_1714_25)
    raw_17_25, meta_17_25, vm_17_25 = compile_47_v10(z0_1714, B0_1714_25, mode="zero_mask", max_borrow_zero=10, n_gl11=1, seed=136)
    v_17_25 = verify_single_kmb(raw_17_25, z0_1714, B0_1714_25, mode=vm_17_25, zero_rels=meta_17_25["zero_rels"], salt="136-b025-1714", repeats=16)
    print(
        f"[B0 25-BIT 4|7 VERIFIED] A=1714: exp={meta_17_25['expected_one_way']:5.1f} "
        f"(borrow={meta_17_25['n_borrow_zero']}, T={meta_17_25['t_hyperplane']}, comp={meta_17_25['components']}, "
        f"obs={v_17_25['observed_mean_one_way']:.4f}, mut={v_17_25['mutations_rejected']})",
        flush=True,
    )
    (out_dir / f"A1714_B0_25bit_47_exp{meta_17_25['expected_one_way']:.1f}.kmb").write_bytes(raw_17_25)
    report["b0_25bit"] = dict(
        A1588_47=dict(meta=meta_25_47, verify=v_25_47),
        A1588_38=dict(meta=meta_25_38, verify=v_25_38),
        A1714_47=dict(meta=meta_17_25, verify=v_17_25),
    )

    # =========================================================================
    # 2) EXPLICIT TAIL-BANK h=99 PEELING vs 0-CCX T-HYPERPLANE ON A=1,588!
    # =========================================================================
    print("\n=== 2) TAIL-BANK h=99 PEELING vs 0-CCX T-HYPERPLANE (A=1,588) ===", flush=True)
    tail_res = {}
    for name, path in [
        ("A1588_r16_L12", DIR_112 / "fixtures/A1588_m16_omit.npz"),
        ("A1588_r20_L12", DIR_112 / "fixtures/A1588_m20_omit.npz"),
        ("A1588_r16_L15", DIR_124 / "cases/A1588_J5_r16_L15_sign/pair.npz"),
        ("A1588_r30_L15", DIR_124 / "cases/A1588_J5_r30_L15_sign/pair.npz"),
    ]:
        p = np.load(path)
        x, y = p["prev"].astype(np.uint8), p["nxt"].astype(np.uint8)
        raw_tp, meta_tp, vm_tp = compile_47_tail_peel_h99(x, y, mode="sign", seed=136)
        v_tp = verify_single_kmb(raw_tp, x, y, mode=vm_tp, salt=f"136-tail-{name}", repeats=16)
        raw_th, meta_th, vm_th = compile_47_v10(x, y, mode="sign", use_t_hyperplane=True, n_gl11=1, seed=136)
        v_th = verify_single_kmb(raw_th, x, y, mode=vm_th, salt=f"136-thyp-{name}", repeats=16)
        print(
            f"[TAIL-PEEL A/B VERIFIED] {name:14s}: "
            f"TailPeel_h99={meta_tp['expected_one_way']:5.1f} (patch={meta_tp['tail_patch_ccx']}, fused_LB={meta_tp['fused_lower_bound']:5.1f}, obs={v_tp['observed_mean_one_way']:.4f}) vs "
            f"0-CCX T-Hyper={meta_th['expected_one_way']:5.1f} (T={meta_th['t_hyperplane']}, obs={v_th['observed_mean_one_way']:.4f})",
            flush=True,
        )
        tail_res[name] = dict(
            tail_peel_h99=dict(meta=meta_tp, verify=v_tp),
            zero_ccx_t_hyperplane=dict(meta=meta_th, verify=v_th),
        )
    report["tail_peel_ab"] = tail_res

    # =========================================================================
    # 3) A=1,714 FOLLOWER WALL SMASHING (Exact Quadratic T-Hyperplane Lift!)
    # =========================================================================
    print("\n=== 3) A=1,714 FOLLOWER WALL SMASHING (T-HYPERPLANE) ===", flush=True)
    f1714_res = {}
    for name, path, b_st, b_sg in [
        ("A1714_r12_L12", DIR_124 / "cases/A1714_J5_r12_L12_strict/pair.npz", 180.0, 175.0),
        ("A1714_r16_L10", DIR_124 / "cases/A1714_J5_r16_L10_strict/pair.npz", 186.5, 180.0),
        ("A1714_r16_L12", DIR_124 / "cases/A1714_J5_r16_L12_strict/pair.npz", 221.0, 216.0),
        ("A1714_r20_L12", DIR_124 / "cases/A1714_J5_r20_L12_strict/pair.npz", 262.0, 251.0),
    ]:
        p = np.load(path)
        x, y = p["prev"].astype(np.uint8), p["nxt"].astype(np.uint8)
        f1714_res[name] = {}
        for mode, bref in (("sign", b_sg), ("strict", b_st)):
            raw, meta, vm = compile_47_v10(x, y, mode=mode, use_t_hyperplane=True, n_gl11=1, seed=136)
            v = verify_single_kmb(raw, x, y, mode=vm, salt=f"136-1714-{name}-{mode}", repeats=16)
            kmb_p = out_dir / f"{name}_{mode}_exp{meta['expected_one_way']:.1f}.kmb"
            kmb_p.write_bytes(raw)
            print(
                f"[A1714 VERIFIED] {name:14s} {mode:6s}: #131={bref:5.1f} -> #136={meta['expected_one_way']:5.1f} "
                f"(delta={meta['expected_one_way']-bref:+5.1f}, T={meta['t_hyperplane']}, plan={meta['plan_name']}, "
                f"comp={meta['components']}, obs={v['observed_mean_one_way']:.4f}, mut={v['mutations_rejected']})",
                flush=True,
            )
            f1714_res[name][mode] = dict(baseline_131=bref, kmb=kmb_p.name, meta=meta, verify=v)
    report["a1714_followers"] = f1714_res

    # =========================================================================
    # 4) #134 (A=1,473, 3,597 CCX) SHAVE PROBE (B4/5/7/8 writes<=134? B1 writes<=95?)
    # =========================================================================
    print("\n=== 4) #134 (A=1,473, 3,597 CCX) SHAVE PROBE ===", flush=True)
    w129 = np.load(INP_129)["angle_words"].astype(np.uint8)
    shave134 = {}
    # Check B4, B5, B7, B8 (225 = 11 low + 79 high_LB + 135 writes) with GL(11,2) + 8+7_closed + 555!
    from engine47_v10 import solve_stage_pairs_v10
    for k in (4, 5, 7, 8):
        prev_k = w129[:, 5 * (k - 1) : 5 * k]
        nxt_k = w129[:, 5 * k : 5 * (k + 1)]
        delta_k = (prev_k ^ nxt_k).astype(np.uint8)
        # Main 92 full banks (A=1472) since #134 uses T-hyperplane on bank 92!
        x92, fan92, _, _, act92 = contract_general(delta_k[:1472], low_bits=4)
        # Test 8+7_closed and 555 writes across identity + 4 GL(11,2) shears
        best_w = 135
        best_plan = "baseline_135"
        rng134 = np.random.default_rng(13600 + k)
        for si in range(5):
            if si == 0:
                dw = delta_k[:1472]
            else:
                M, c = sample_joint_gl11_bijection(1473, 4, rng134, preserve_l12=False, allow_high_perm=False)
                dw = rotate_table(delta_k, M, c)[0][:1472]
            xm, fm, _, _, _ = contract_general(dw, low_bits=4)
            for pname, grps in [
                ("8+7", [[8, 9, 10, 11, 12, 13, 14, 15], [1, 2, 3, 4, 5, 6, 7]]),
                ("555", [[1, 2, 3, 7, 11], [4, 8, 12, 13, 14], [5, 6, 9, 10, 15]]),
            ]:
                tot_w = 0
                for gi, gs in enumerate(grps):
                    ps, _ = solve_stage_pairs_v10(xm, fm, gs, tuple(range(1, 16)), seed=136 + 17 * si + gi, n_subspaces=32)
                    tot_w += len(ps)
                if tot_w < best_w:
                    best_w = tot_w
                    best_plan = f"{pname}_gl{si}"
        print(f"  #134 B{k} (m=20 L=15, baseline writes=135): best_writes={best_w} ({best_plan})", flush=True)
        shave134[f"B{k}"] = dict(baseline_writes=135, best_writes=best_w, best_plan=best_plan)

    # Check B1 (270 = 4 low + 170 high_LB + 96 writes): can GL(11,2) get <= 95 writes in 3|8?
    import engines as eng112
    d_b1 = (w129[:, 0:5] ^ w129[:, 5:10]).astype(np.uint8)
    best_b1_w = 96
    rng_b1 = np.random.default_rng(13699)
    for si in range(6):
        if si == 0:
            dw = d_b1[:1472]
        else:
            M, c = sample_joint_gl11_bijection(1473, 3, rng_b1, allow_high_perm=False)
            dw = rotate_table(d_b1, M, c)[0][:1472]
        X8, fan8, _, _ = eng112.tensor(dw, 8)
        _, _, grps8 = eng112.choose_groups(X8, fan8, 136 + si, 8)
        w8 = sum(len(g) for g in grps8)
        if w8 < best_b1_w:
            best_b1_w = w8
    print(f"  #134 B1 (m=30 3|8, baseline writes=96): best_writes={best_b1_w}", flush=True)
    shave134["B1_38"] = dict(baseline_writes=96, best_writes=best_b1_w)
    report["shave_134_probe"] = shave134

    safe_dump_json(WORK_DIR / "deliverables_1_3_results.json", report)
    print(f"DONE deliverables 1 & 3 in {time.monotonic()-t0:.1f}s! peak_rss={peak_rss_bytes()/1e6:.2f}MB", flush=True)


if __name__ == "__main__":
    main()
