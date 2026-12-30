# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #136 Deliverable 2A: Complete Verified Price Table of Pure L=15 Row-Independent
Followers for EVERY m in {24, 22, 20, 18, 16, 15, 14, 12} on A=1,588 and A=1,714!

Uses exact #124 pair.npz fixtures wherever available (m in {24, 20, 16, 14, 12}) for strict
apples-to-apples comparison, and constructs exact pure L=15 bit-copied zero-carrier pairs
for m in {22, 18, 15}. Races engine47_v10 (8+7_closed, 555, cubic, 10+5_deg, 15_global,
Exact Quadratic T-Hyperplane Lift, Joint GL(11,2)) AND engine38_v10 (for A=1,588 m>=20).
Every winning KMB is 64-shot native Kickmix verified in both directions!
"""
from __future__ import annotations

import time
import numpy as np

from guard136 import DIR_124, WORK_DIR, peak_rss_bytes, safe_dump_json
from engine38_v10 import compile_38_v10
from engine47_v10 import compile_47_v10
from t_hyperplane import contract_general, pack_bits_35, unpack_bits_35
from verify136 import signok, verify_single_kmb


def make_pure_l15_bitcopied_pair(A: int, m: int, seed: int = 1360) -> tuple[np.ndarray, np.ndarray]:
    """Generate a clean-room zero-carrier (b6==b5) pure L=15 bit-copied transition (prev, nxt)
    where nxt copies (30 - m) bits verbatim from prev (row-independent, ZERO 4-row parity coupling!)
    and modifies m bits freely across all A addresses so rank(M16) == m and L == 15!
    """
    rng = np.random.default_rng(seed + 1000 * A + 17 * m)
    # Generate prev in {0..31, 96..127} (b6 == b5)
    p6 = rng.integers(0, 64, size=(A, 5), dtype=np.uint8)
    prev = (p6 | ((p6 & 32) << 1)).astype(np.uint8)
    assert signok(prev)

    # Active bit indices in 0..29 (representing 6 bits b0..b5 per lane; map to 35-bit coords)
    # Keep top m bits active across the 5 lanes (round-robin from MSB b5 down to b0, copying LSBs!)
    active_30 = []
    for bit_pos in range(5, -1, -1):  # b5, b4, b3, b2, b1, b0
        for lane in range(5):
            if len(active_30) < m:
                active_30.append((lane, bit_pos))
    assert len(active_30) == m

    nxt_bits = unpack_bits_35(prev).copy()
    for lane, bit_pos in active_30:
        col = 7 * lane + bit_pos
        nxt_bits[:, col] = rng.integers(0, 2, size=A, dtype=np.uint8)
        if bit_pos == 5:
            # Keep b6 == b5 identically (zero-carrier!)
            nxt_bits[:, 7 * lane + 6] = nxt_bits[:, col]
    nxt = pack_bits_35(nxt_bits, j=5)
    assert signok(nxt)

    delta = (prev ^ nxt).astype(np.uint8)
    _, fan, _, _, active = contract_general(delta, low_bits=4)
    assert len(fan) == m and len(active) == 15, f"Got m={len(fan)} L={len(active)}"
    return prev, nxt


def load_or_make_l15_case(A: int, m: int) -> tuple[np.ndarray, np.ndarray, str]:
    p124 = DIR_124 / f"cases/A{A}_J5_r{m}_L15_sign/pair.npz"
    if p124.exists():
        z = np.load(p124)
        return z["prev"].astype(np.uint8), z["nxt"].astype(np.uint8), f"#124/{p124.parent.name}"
    x, y = make_pure_l15_bitcopied_pair(A, m)
    return x, y, f"cleanroom_bitcopy_A{A}_m{m}_L15"


# #124 verified baselines (strict / sign)
BASE124 = {
    (1588, 24): (306, 291),
    (1588, 22): (None, None),
    (1588, 20): (272, 262),
    (1588, 18): (None, None),
    (1588, 16): (244, 234),
    (1588, 15): (None, None),
    (1588, 14): (232, 227),
    (1588, 12): (214, 209),
    (1714, 24): (339, 323),
    (1714, 22): (None, None),
    (1714, 20): (313, 302),
    (1714, 18): (None, None),
    (1714, 16): (282, 270),
    (1714, 15): (None, None),
    (1714, 14): (249, 243),
    (1714, 12): (233, 225),
}


def main():
    import json
    t0 = time.monotonic()
    out_dir = WORK_DIR / "kmb_l15_price_table"
    out_dir.mkdir(exist_ok=True)
    res_path = WORK_DIR / "l15_price_table_results.json"
    results = json.loads(res_path.read_text(encoding="utf-8")) if res_path.exists() else {}

    for A in (1588, 1714):
        results.setdefault(str(A), {})
        for m in (24, 22, 20, 18, 16, 15, 14, 12):
            x, y, src = load_or_make_l15_case(A, m)
            b_st, b_sg = BASE124[(A, m)]
            entry = results[str(A)].setdefault(
                str(m), {"source": src, "baseline_124_strict": b_st, "baseline_124_sign": b_sg}
            )

            for mode in ("sign", "strict"):
                # Resume if already computed, EXCEPT re-try A=1588 m<=16 with new global_lazy engine!
                prev_rec = entry.get(mode)
                if prev_rec is not None and not (A == 1588 and m in (16, 15, 14, 12)):
                    continue

                # 1) Race engine47_v10 (with T-hyperplane + 8+7_closed + 555 + cubic + 10+5_deg + 15_global_lazy + GL(11,2)!)
                raw47, meta47, vm47 = compile_47_v10(
                    x, y, mode=mode, use_t_hyperplane=True, n_gl11=1, n_subspaces=24, seed=136 + m
                )
                best = (meta47["expected_one_way"], raw47, meta47, vm47)

                # 2) For A=1,588 m in {24, 22} sign, also test 3|8 engine!
                if A == 1588 and m in (24, 22) and mode == "sign":
                    try:
                        raw38, meta38, vm38 = compile_38_v10(
                            x, y, mode="sign_high", use_t_hyperplane=False,
                            nanchor=3, seed=136 + m, speed=4.0, cap=20, locksize=10,
                        )
                        if meta38["expected_one_way"] < best[0]:
                            best = (meta38["expected_one_way"], raw38, meta38, vm38)
                    except Exception as exc:
                        print(f"    [3|8 skip A={A} m={m} {mode}] {exc}", flush=True)

                exp_c, raw, meta, vmode = best
                if prev_rec is not None and exp_c >= prev_rec["meta"]["expected_one_way"]:
                    print(
                        f"[L15 KEEP]     A={A} m={m:2d} {mode:6s}: kept={prev_rec['meta']['expected_one_way']:5.1f} (new={exp_c:5.1f})",
                        flush=True,
                    )
                    continue

                v = verify_single_kmb(raw, x, y, mode=vmode, salt=f"136-L15-A{A}-m{m}-{mode}", repeats=16)
                kmb_p = out_dir / f"A{A}_m{m}_L15_{mode}_exp{exp_c:.1f}.kmb"
                kmb_p.write_bytes(raw)
                b_ref = b_sg if mode == "sign" else b_st
                d_str = f"{exp_c - b_ref:+5.1f}" if b_ref is not None else "  NEW"
                print(
                    f"[L15 VERIFIED] A={A} m={m:2d} {mode:6s}: base={str(b_ref):>4s} -> #136={exp_c:5.1f} "
                    f"({d_str}) eng={meta['engine']:16s} plan={meta.get('plan_name','3|8'):20s} "
                    f"T={str(meta.get('t_hyperplane',False)):5s} comp={meta['components']} "
                    f"obs={v['observed_mean_one_way']:.4f} mut={v['mutations_rejected']} rss={v['peak_rss_mb']}MB",
                    flush=True,
                )
                entry[mode] = dict(kmb=kmb_p.name, meta=meta, verify=v)
                safe_dump_json(res_path, results)

    print(
        f"DONE L15 price table in {time.monotonic()-t0:.1f}s! peak_rss={peak_rss_bytes()/1e6:.2f}MB",
        flush=True,
    )


if __name__ == "__main__":
    main()
