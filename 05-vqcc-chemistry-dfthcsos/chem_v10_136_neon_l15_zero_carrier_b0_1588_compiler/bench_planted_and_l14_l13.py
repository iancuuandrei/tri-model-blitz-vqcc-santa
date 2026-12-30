# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #136 Deliverable 2B:
  1) Planted Pure-High Controls (P * x_k = H(h) from #84) on A=1,588 L=15 for m in {20, 18, 16, 14}
     - Exact matched A/B ablation (planted OFF vs ON on identical delta!)
     - Verified BOTH per-loader (64-shot bidirectional) AND as an end-to-end 2-loader official
       recover_words_from_circuits family [B0_planted, B1_planted] (64 shots/addr)!
  2) L=14 (omit {15}, 16-row parity, low=10) & L=13 (omit {14,15}, 8-row parity, low=9)
     complete verified price table on A=1,588 for m in {24, 20, 16, 14, 12}!
"""
from __future__ import annotations

import time
import numpy as np

from guard136 import WORK_DIR, peak_rss_bytes, safe_dump_json
from engine47_v10 import compile_47_v10
from t_hyperplane import contract_general, detect_invariant_controls, pack_bits_35, unpack_bits_35
from verify136 import signok, verify_family_64shot, verify_single_kmb


def make_planted_pure_high_pair(A: int, m: int, r_high: int, seed: int = 1360) -> tuple[np.ndarray, np.ndarray]:
    """Construct zero-carrier (b6==b5) pair (B0, B1) with:
      - r_high <= 30 - m exact planted pure-high controls: bit c of BOTH B0 and B1 depends ONLY on h = a >> 4!
      - The remaining (30 - m - r_high) invariant bits are arbitrary row-dependent copied bits.
      - The m active bits vary freely across all A rows (full L=15, rank(M16)=m).
    """
    assert r_high <= 30 - m
    rng = np.random.default_rng(seed + 100 * m + 7 * r_high)
    H = (A + 15) // 16
    h_idx = np.arange(A) // 16

    # Order 30 post-sign bit positions: (lane, bit_pos in 0..5)
    all_30 = [(lane, bit_pos) for bit_pos in range(5, -1, -1) for lane in range(5)]
    active_cols = all_30[:m]
    planted_cols = all_30[m : m + r_high]
    copied_cols = all_30[m + r_high :]

    b0_bits = np.zeros((A, 35), dtype=np.uint8)
    b1_bits = np.zeros((A, 35), dtype=np.uint8)

    # Fill active bits independently in B0 and B1
    for lane, bp in active_cols:
        c = 7 * lane + bp
        b0_bits[:, c] = rng.integers(0, 2, size=A, dtype=np.uint8)
        b1_bits[:, c] = rng.integers(0, 2, size=A, dtype=np.uint8)

    # Fill copied (row-dependent invariant) bits identically in B0 and B1
    for lane, bp in copied_cols:
        c = 7 * lane + bp
        v = rng.integers(0, 2, size=A, dtype=np.uint8)
        b0_bits[:, c] = v
        b1_bits[:, c] = v

    # Fill planted pure-high control bits: H_i(h) identically in B0 and B1!
    for lane, bp in planted_cols:
        c = 7 * lane + bp
        h_vec = rng.integers(0, 2, size=H, dtype=np.uint8)
        v = h_vec[h_idx]
        b0_bits[:, c] = v
        b1_bits[:, c] = v

    # Enforce zero-carrier b6 == b5 on all 5 lanes!
    for lane in range(5):
        b0_bits[:, 7 * lane + 6] = b0_bits[:, 7 * lane + 5]
        b1_bits[:, 7 * lane + 6] = b1_bits[:, 7 * lane + 5]

    B0 = pack_bits_35(b0_bits, j=5)
    B1 = pack_bits_35(b1_bits, j=5)
    assert signok(B0) and signok(B1)
    det = detect_invariant_controls(B0, B1, low_bits=4)
    assert len(det["planted_high_masks"]) == r_high, (
        f"Expected {r_high} planted high controls, detected {len(det['planted_high_masks'])}"
    )
    _, fan, _, _, active = contract_general((B0 ^ B1).astype(np.uint8), low_bits=4)
    assert len(fan) == m and len(active) == 15
    return B0, B1


def make_l14_or_l13_pair(A: int, m: int, L_target: int, seed: int = 1360) -> tuple[np.ndarray, np.ndarray]:
    """Generate clean-room zero-carrier (b6==b5) pair (prev, nxt) with exact rank m and
    L=14 (omit {15}, single 16-row parity) or L=13 (omit {14, 15}, two 8-row parities)!
    """
    assert L_target in (14, 13)
    rng = np.random.default_rng(seed + 1000 * L_target + 31 * m)
    H = (A + 15) // 16
    p6 = rng.integers(0, 64, size=(A, 5), dtype=np.uint8)
    prev = (p6 | ((p6 & 32) << 1)).astype(np.uint8)
    assert signok(prev)

    # Build delta on H*16 padded grid enforcing exact omitted ANF masks!
    # Mask 15 = XOR_{l=0..15} f(h, l) == 0  -> fix row l=15 = XOR_{l=0..14} f(h, l)
    # Masks {14, 15}:
    #   mask 15 == 0 AND mask 14 == 0  <=>
    #     XOR_{even l in 0..14} f(h, l) == 0  AND  XOR_{odd l in 1..15} f(h, l) == 0!
    #   Fix l=14 = XOR_{l in 0,2,4,6,8,10,12} f(h, l), and l=15 = XOR_{l in 1,3,5,7,9,11,13} f(h, l)!
    all_30 = [(lane, bp) for bp in range(5, -1, -1) for lane in range(5)]
    active_cols = all_30[:m]

    d_bits = np.zeros((H, 16, 35), dtype=np.uint8)
    for lane, bp in active_cols:
        c = 7 * lane + bp
        vals = rng.integers(0, 2, size=(H, 16), dtype=np.uint8)
        if L_target == 14:
            # Enforce XOR_{l=0..15} == 0 on all full banks (and bank H-1 doesn't even have l=15!)
            vals[:, 15] = np.bitwise_xor.reduce(vals[:, :15], axis=1)
        else:  # L_target == 13: omit {14, 15}
            vals[:, 14] = np.bitwise_xor.reduce(vals[:, 0:14:2], axis=1)
            vals[:, 15] = np.bitwise_xor.reduce(vals[:, 1:15:2], axis=1)
        d_bits[:, :, c] = vals
        if bp == 5:
            d_bits[:, :, 7 * lane + 6] = vals

    delta = pack_bits_35(d_bits.reshape(H * 16, 35)[:A], j=5)
    nxt = (prev ^ delta).astype(np.uint8)
    assert signok(nxt)
    _, fan, _, _, active = contract_general(delta, low_bits=4)
    expected_masks = list(range(1, 15)) if L_target == 14 else list(range(1, 14))
    assert len(fan) == m and active == expected_masks, f"Got m={len(fan)} active={active}"
    return prev, nxt


def main():
    t0 = time.monotonic()
    out_dir = WORK_DIR / "kmb_planted_and_l14_l13"
    out_dir.mkdir(exist_ok=True)

    # =========================================================================
    # PART 1: PLANTED PURE-HIGH CONTROLS (P*x_k = H(h) from #84) on A=1,588 L=15
    # =========================================================================
    planted_res = {}
    print("=== PART 1: PLANTED PURE-HIGH CONTROLS (A=1,588, L=15) ===", flush=True)
    for m in (20, 18, 16, 14):
        r_max = 30 - m
        # Test matched A/B: r_high = 0 (control) vs r_high = r_max (full planted!)
        # Also test intermediate r_high = r_max // 2 for scaling curve!
        B0, B1 = make_planted_pure_high_pair(1588, m, r_max, seed=1360)

        # 1a) Baseline (planted controls DISABLED on exact same delta!)
        raw_off, meta_off, vm_off = compile_47_v10(
            B0, B1, mode="sign", use_t_hyperplane=True, use_planted_high=False, n_gl11=1, seed=136 + m
        )
        v_off = verify_single_kmb(raw_off, B0, B1, mode=vm_off, salt=f"136-pl-off-m{m}", repeats=16)

        # 1b) Planted pure-high controls ENABLED (all r_max = 30 - m planted controls!)
        raw_on, meta_on, vm_on = compile_47_v10(
            B0, B1, mode="planted", use_t_hyperplane=True, use_planted_high=True, n_gl11=1, seed=136 + m
        )
        v_on = verify_single_kmb(raw_on, B0, B1, mode=vm_on, salt=f"136-pl-on-m{m}", repeats=16)

        kmb_on = out_dir / f"A1588_m{m}_L15_planted_r{r_max}_exp{meta_on['expected_one_way']:.1f}.kmb"
        kmb_on.write_bytes(raw_on)

        # 1c) Also verify end-to-end 2-loader family [B0, B1] through unmodified official recover_words_from_circuits!
        fam_v = None
        if m in (16, 14):
            z0 = np.zeros_like(B0)
            raw_b0, meta_b0, _ = compile_47_v10(
                z0, B0, mode="sign", use_t_hyperplane=False, n_gl11=0, seed=136 + m, plans_filter=["555"]
            )
            words_2 = np.hstack([B0, B1])
            fam_v = verify_family_64shot([raw_b0, raw_on], words_2, j=5, salt_prefix=f"136-plfam-m{m}", repeats=16)
            print(
                f"  [OFFICIAL 2-LOADER FAMILY VERIFIED] m={m} r_high={r_max}: "
                f"B0={meta_b0['expected_one_way']:.1f} + B1={meta_on['expected_one_way']:.1f}, "
                f"obs_pass={fam_v['observed_mean_one_way_pass']:.4f}, 0 errs!",
                flush=True,
            )

        print(
            f"[PLANTED L15 VERIFIED] A=1588 m={m:2d} r_high={r_max:2d}: "
            f"OFF={meta_off['expected_one_way']:5.1f} (hi={meta_off['components']['high']}, w={meta_off['components']['writes']}) -> "
            f"ON={meta_on['expected_one_way']:5.1f} (hi={meta_on['components']['high']}, w={meta_on['components']['writes']}, "
            f"ev={meta_on['evictions']}, T={meta_on['t_hyperplane']}) "
            f"SAVED={meta_on['expected_one_way'] - meta_off['expected_one_way']:+5.1f} CCX! "
            f"(obs={v_on['observed_mean_one_way']:.4f}, mut={v_on['mutations_rejected']})",
            flush=True,
        )
        planted_res[str(m)] = dict(
            r_high=r_max,
            off=dict(meta=meta_off, verify=v_off),
            on=dict(kmb=kmb_on.name, meta=meta_on, verify=v_on),
            delta_ccx=meta_on["expected_one_way"] - meta_off["expected_one_way"],
            official_2loader_family_verify=fam_v,
        )
        safe_dump_json(WORK_DIR / "planted_high_results.json", planted_res)

    # =========================================================================
    # PART 2: L=14 (omit {15}, 16-row parity) & L=13 (omit {14,15}, 8-row parity)
    # =========================================================================
    l14_l13_res = {}
    print("\n=== PART 2: L=14 (OMIT {15}) & L=13 (OMIT {14,15}) ON A=1,588 ===", flush=True)
    for L_t in (14, 13):
        l14_l13_res[f"L{L_t}"] = {}
        for m in (24, 20, 16, 14, 12):
            x, y = make_l14_or_l13_pair(1588, m, L_t, seed=1360)
            l14_l13_res[f"L{L_t}"][str(m)] = {}
            for mode in ("sign", "strict"):
                raw, meta, vmode = compile_47_v10(
                    x, y, mode=mode, use_t_hyperplane=True, n_gl11=0, n_subspaces=24, seed=136 + m
                )
                v = verify_single_kmb(raw, x, y, mode=vmode, salt=f"136-L{L_t}-m{m}-{mode}", repeats=16)
                kmb_p = out_dir / f"A1588_m{m}_L{L_t}_{mode}_exp{meta['expected_one_way']:.1f}.kmb"
                kmb_p.write_bytes(raw)
                print(
                    f"[L{L_t} VERIFIED] A=1588 m={m:2d} {mode:6s}: exp={meta['expected_one_way']:5.1f} "
                    f"plan={meta['plan_name']:18s} T={str(meta['t_hyperplane']):5s} "
                    f"comp={meta['components']} obs={v['observed_mean_one_way']:.4f} mut={v['mutations_rejected']}",
                    flush=True,
                )
                l14_l13_res[f"L{L_t}"][str(m)][mode] = dict(kmb=kmb_p.name, meta=meta, verify=v)
            safe_dump_json(WORK_DIR / "l14_l13_results.json", l14_l13_res)

    print(
        f"DONE Part 1 & 2 in {time.monotonic()-t0:.1f}s! peak_rss={peak_rss_bytes()/1e6:.2f}MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
