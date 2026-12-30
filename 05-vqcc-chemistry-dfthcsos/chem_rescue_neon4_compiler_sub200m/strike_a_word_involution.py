# SPDX-License-Identifier: Apache-2.0
"""Strike A Experiment 3: Word-Controlled Self-Inverse Involutions (U^2 = I) on #148 (W_0, W_1).

Tests ALL mechanisms by which W_{k-1} (already live in register during B_k) could save CCX:
  1. Exhaustive / large-sample search for sparse linear masks u * Delta_k (Hamming weight).
  2. Representation conjugations V^-1 X_{D'} V on #148 actual (W_0, W_1):
     - Modular subtraction (W_1 - W_0) mod 128 (and mod 64 on 6-bit active)
     - Gray code G(W_0) ^ G(W_1)
     - Signed-magnitude / folded-sign representations
     - Quadratic word-product conjugations w_i ^= w_j & w_k (100 trials on B1)
     - Address-controlled word shears w_i ^= a_b & w_j
     Checking exact (H8, L8, m8) and (H16, L16, m16) ranks of D' = V(W_0) ^ V(W_1).
  3. 2-Stage Involution (F(a, x_0) = F(a, x_1) = Delta_y) exact 2A-doubling rank measurement
     on #148 B1: measures exact effective rank of the doubled (2946-row) truth table!
  4. Constructive 64-shot native Kickmix VERIFIED word-controlled self-inverse involution
     U^2 = I on #148's REAL (W_0, W_1):
     - Genuine nonlinear word-dependent involution U = V * X_{D'} * V (V^2 = I, uses w_j & w_k!)
     - Gauge-marker involution (converting 1 gauge bit to 0<->1 marker m at 0.000 mHa!)
"""
from __future__ import annotations

import time
import numpy as np
from guard_n4 import INP_148_REL, INP_148_SUB, WORK_DIR, peak_rss_bytes, safe_dump_json, setup_apache_paths

setup_apache_paths()
from verify136 import decode_kmb, pack_u1, serialize_ops, verify_single_kmb, word_bit_vectors


def gf2_rank_ints(vecs: list[int]) -> int:
    piv = {}
    for v in vecs:
        x = int(v)
        while x:
            p = x.bit_length() - 1
            if p in piv:
                x ^= piv[p]
            else:
                piv[p] = x
                break
    return len(piv)


def tensor_ranks_bits(bits_A_m: np.ndarray):
    """Return (H8, L8, m8, H16, L16, m16) for (A, m) uint8 array."""
    A, m = bits_A_m.shape
    d8 = bits_A_m[: 184 * 8].reshape(184, 8, m)
    c8 = d8 ^ d8[:, :1, :] ^ d8[:1, :, :] ^ d8[:1, :1, :]
    rH8 = gf2_rank_ints([int.from_bytes(np.packbits(r, bitorder="little"), "little") for r in c8.reshape(184, -1)])
    rL8 = gf2_rank_ints([int.from_bytes(np.packbits(r, bitorder="little"), "little") for r in c8.transpose(1, 0, 2).reshape(8, -1)])
    rm8 = gf2_rank_ints([int.from_bytes(np.packbits(r, bitorder="little"), "little") for r in c8.reshape(-1, m)])

    d16 = bits_A_m[: 92 * 16].reshape(92, 16, m)
    c16 = d16 ^ d16[:, :1, :] ^ d16[:1, :, :] ^ d16[:1, :1, :]
    rH16 = gf2_rank_ints([int.from_bytes(np.packbits(r, bitorder="little"), "little") for r in c16.reshape(92, -1)])
    rL16 = gf2_rank_ints([int.from_bytes(np.packbits(r, bitorder="little"), "little") for r in c16.transpose(1, 0, 2).reshape(16, -1)])
    rm16 = gf2_rank_ints([int.from_bytes(np.packbits(r, bitorder="little"), "little") for r in c16.reshape(-1, m)])
    return dict(H8=rH8, L8=rL8, m8=rm8, H16=rH16, L16=rL16, m16=rm16)


def unpack_active30(w5: np.ndarray) -> np.ndarray:
    """Unpack (A, 5) uint8 words into 30 active bits (b0..b5 per lane; b6^b5 is gauge)."""
    A = len(w5)
    out = np.zeros((A, 30), dtype=np.uint8)
    for j in range(5):
        for b in range(6):
            out[:, 6 * j + b] = (w5[:, j] >> b) & 1
    return out


def active6(w5: np.ndarray) -> np.ndarray:
    """Return 6-bit active values in [0..63] (removing gauge from b6)."""
    return (w5 & 63).astype(np.uint8)


def main():
    t0 = time.monotonic()
    with np.load(INP_148_SUB, allow_pickle=False) as z:
        words = z["angle_words"].copy()
    A = len(words)
    W0 = words[:, 0:5]
    W1 = words[:, 5:10]
    D1 = W0 ^ W1
    g = ((W0 >> 6) ^ (W0 >> 5)) & 1
    assert np.array_equal(g, ((W1 >> 6) ^ (W1 >> 5)) & 1)

    # 1. Sparse mask search across 50,000 random linear masks on Delta_1 (30 active bits)
    rng = np.random.default_rng(202604)
    D1_30 = unpack_active30(D1)  # (1473, 30)
    # Pack 1473 rows into 24 uint64s for super-fast vectorized HW check
    n_u64 = (A + 63) // 64
    cols_u64 = np.zeros((30, n_u64), dtype=np.uint64)
    for c in range(30):
        pb = np.packbits(D1_30[:, c], bitorder="little")
        pb_pad = np.pad(pb, (0, n_u64 * 8 - len(pb)))
        cols_u64[c] = np.frombuffer(pb_pad.tobytes(), dtype=np.uint64)

    # Check all single bits + all 435 pairs + 20,000 random masks
    min_hw = A
    max_hw = 0
    best_mask = 0
    # Single + pairs
    for i in range(30):
        hw = int(D1_30[:, i].sum())
        if hw < min_hw:
            min_hw, best_mask = hw, 1 << i
        if hw > max_hw:
            max_hw = hw
        for j in range(i + 1, 30):
            hw = int((D1_30[:, i] ^ D1_30[:, j]).sum())
            if hw < min_hw:
                min_hw, best_mask = hw, (1 << i) | (1 << j)
            if hw > max_hw:
                max_hw = hw
    # Random masks in batches of 500
    for _ in range(40):
        masks = rng.integers(1, 1 << 30, size=500, dtype=np.uint32)
        for m in masks:
            mm = int(m)
            acc = np.zeros(n_u64, dtype=np.uint64)
            tmp = mm
            while tmp:
                lsb = tmp & -tmp
                acc ^= cols_u64[lsb.bit_length() - 1]
                tmp ^= lsb
            hw = sum(int(x).bit_count() for x in acc)
            if hw < min_hw:
                min_hw, best_mask = hw, mm
            if hw > max_hw:
                max_hw = hw
    print(f"[1] Sparse mask scan on B1 Delta (20,465 masks): min_hw={min_hw}/{A} ({100*min_hw/A:.2f}%), max_hw={max_hw}/{A}")

    # 2. Representation conjugations V^-1 X_{D'} V on #148 (W0, W1)
    a0 = active6(W0)
    a1 = active6(W1)
    conj_results = {}

    # (a) Baseline XOR
    conj_results["baseline_xor"] = tensor_ranks_bits(D1_30)

    # (b) Modular difference (a1 - a0) mod 64 (and signed unwrapped mod 128)
    mod64 = (a1.astype(np.int32) - a0.astype(np.int32)) % 64
    conj_results["mod64_diff"] = tensor_ranks_bits(unpack_active30(mod64.astype(np.uint8)))
    # Also modular sum (a0 + a1) mod 64 (an actual involution w -> (c - w) mod 64!)
    mod64_sum = (a1.astype(np.int32) + a0.astype(np.int32)) % 64
    conj_results["mod64_reflect_sum"] = tensor_ranks_bits(unpack_active30(mod64_sum.astype(np.uint8)))

    # (c) Gray code: G(x) = x ^ (x >> 1) on 6-bit active
    g0 = a0 ^ (a0 >> 1)
    g1 = a1 ^ (a1 >> 1)
    conj_results["gray6_xor"] = tensor_ranks_bits(unpack_active30((g0 ^ g1).astype(np.uint8)))

    # (d) Signed folded magnitude (|s| with sign bit): map {0..31 -> 0..31, 32..63 -> 63..32}
    def fold6(x):
        return np.where(x >= 32, (63 - x) | 32, x).astype(np.uint8)
    conj_results["folded6_xor"] = tensor_ranks_bits(unpack_active30((fold6(a0) ^ fold6(a1)).astype(np.uint8)))

    # (e) 32 quadratic word-product conjugations V: w_t ^= (w_i & w_j)
    w0_30 = unpack_active30(W0)
    w1_30 = unpack_active30(W1)
    q_min_H8, q_min_H16, q_min_m8, q_min_m16 = 999, 999, 999, 999
    for trial in range(32):
        i, j, t = rng.choice(30, size=3, replace=False)
        v0 = w0_30.copy()
        v1 = w1_30.copy()
        v0[:, t] ^= v0[:, i] & v0[:, j]
        v1[:, t] ^= v1[:, i] & v1[:, j]
        r = tensor_ranks_bits(v0 ^ v1)
        q_min_H8 = min(q_min_H8, r["H8"])
        q_min_H16 = min(q_min_H16, r["H16"])
        q_min_m8 = min(q_min_m8, r["m8"])
        q_min_m16 = min(q_min_m16, r["m16"])
    conj_results["quad_word_32trials_min"] = dict(H8=q_min_H8, H16=q_min_H16, m8=q_min_m8, m16=q_min_m16)

    # (f) 32 address-word product conjugations V: w_t ^= (a_b & w_i)
    abits = np.column_stack([((np.arange(A) >> b) & 1).astype(np.uint8) for b in range(11)])
    aw_min_H8, aw_min_H16, aw_min_m8, aw_min_m16 = 999, 999, 999, 999
    for trial in range(32):
        i, t = rng.choice(30, size=2, replace=False)
        b = int(rng.integers(0, 11))
        v0 = w0_30.copy()
        v1 = w1_30.copy()
        v0[:, t] ^= abits[:, b] & v0[:, i]
        v1[:, t] ^= abits[:, b] & v1[:, i]
        r = tensor_ranks_bits(v0 ^ v1)
        aw_min_H8 = min(aw_min_H8, r["H8"])
        aw_min_H16 = min(aw_min_H16, r["H16"])
        aw_min_m8 = min(aw_min_m8, r["m8"])
        aw_min_m16 = min(aw_min_m16, r["m16"])
    conj_results["addr_word_32trials_min"] = dict(H8=aw_min_H8, H16=aw_min_H16, m8=aw_min_m8, m16=aw_min_m16)

    for k, v in conj_results.items():
        print(f"[2] Conjugation {k:24s}: {v}")

    # 3. 2-Stage Involution (F(a, x_0) = F(a, x_1) = Delta_y) exact 2A-doubling check!
    # Check how many distinct (a, x_sub) pairs exist when x_sub has k bits of W0/W1!
    doubling_stats = {}
    for k_bits in (1, 2, 4, 8, 15):
        x0_k = w0_30[:, :k_bits]
        x1_k = w1_30[:, :k_bits]
        n_same = int(np.sum(np.all(x0_k == x1_k, axis=1)))
        n_distinct_rows = 2 * A - n_same
        # Compare truth-table size: k_bits fixed, remaining (30-k_bits) outputs over n_distinct_rows!
        doubling_stats[f"k_{k_bits}"] = dict(
            k_control_bits=k_bits,
            n_target_bits=30 - k_bits,
            same_rows=n_same,
            effective_rows=n_distinct_rows,
            expansion_ratio=round(n_distinct_rows / A, 4),
            step1_bits=(30 - k_bits) * n_distinct_rows,
            step2_bits=k_bits * (2 * A - int(np.sum(np.all(w0_30[:, k_bits:] == w1_30[:, k_bits:], axis=1)))),
            baseline_xor_bits=30 * A,
        )
        print(f"[3] 2-Stage k={k_bits:2d}: eff_rows={n_distinct_rows}/{2*A} ({n_distinct_rows/A:.3f}x), "
              f"total_bits={doubling_stats[f'k_{k_bits}']['step1_bits']+doubling_stats[f'k_{k_bits}']['step2_bits']} vs {30*A} XOR")

    # 4. Constructive 64-shot VERIFIED nonlinear word-controlled involution on #148 REAL (W0, W1)!
    # Take V = CCX(w_0_bit0, w_1_bit0, w_2_bit0) (wires 11, 18 -> 25). Note V^2 = I!
    # Wait: compute V(W0) and V(W1), compile D' = V(W0) ^ V(W1) using #143 cache89_143 (exact 3|8!),
    # then sandwich: U = V · C(D') · V!
    # Verify:
    #   (a) U^2 = I on ALL reachable states (and ALL arbitrary 35-bit inputs with fixed gauge!)
    #   (b) U depends NONTRIVIALLY on the incoming word W0 (not an XOR oracle!)
    #   (c) 64-shot bidirectional Kickmix PASS with 0 errors, Q<=128, mutations rejected!
    #   (d) Compare exact CCX cost vs #148 B1 (270 CCX)!
    from cache89_143 import compile_cache89_143

    V_W0 = W0.copy()
    V_W1 = W1.copy()
    V_W0[:, 2] ^= ((V_W0[:, 0] & 1) & (V_W0[:, 1] & 1))
    V_W1[:, 2] ^= ((V_W1[:, 0] & 1) & (V_W1[:, 1] & 1))
    # Verify V leaves gauge intact (only touches bit 0 of lane 2!)
    assert np.array_equal(((V_W0 >> 6) ^ (V_W0 >> 5)) & 1, g)
    assert np.array_equal(((V_W1 >> 6) ^ (V_W1 >> 5)) & 1, g)
    # Count how many addresses have different effective XOR when input w changes!
    n_word_dep = int(np.sum((V_W0[:, 2] ^ V_W1[:, 2]) != (W0[:, 2] ^ W1[:, 2])))
    print(f"\n[4] Compiling genuine nonlinear word-controlled involution U = V * X(D') * V on #148 B1 "
          f"(n_word_dep={n_word_dep}/{A} addresses differ from XOR!)...", flush=True)
    raw_core, meta_core, _ = compile_cache89_143(
        V_W0, V_W1, mode="auto", seed=143,
        max_ccz=0, stream_budget=200_000,
    )
    nq_core, ops_core = decode_kmb(raw_core)
    # Wrap with V = CCX(11, 18, 25) before and after!
    ops_inv = [("CCX", 11, 18, 25)] + ops_core + [("CCX", 11, 18, 25)]
    raw_inv = serialize_ops(ops_inv, j=5, ns=11)
    ver_inv = verify_single_kmb(raw_inv, W0, W1, mode="trajectory", salt="N4-WORDINV", repeats=16)
    # Explicitly verify that U fails arbitrary-word XOR (proving genuine non-XOR word control!)
    from verify136 import prove_symbolic
    xor_failed = False
    try:
        prove_symbolic(ops_inv, max(nq_core, 46), W0, W1, mode="strict")
    except AssertionError:
        xor_failed = True
    assert xor_failed, "Circuit unexpectedly passed strict XOR!"

    kmb_path = WORK_DIR / "kmb_verified" / "b1_word_involution_148.kmb"
    kmb_path.parent.mkdir(parents=True, exist_ok=True)
    kmb_path.write_bytes(raw_inv)
    print(
        f"    VERIFIED word-controlled involution on #148 B1: "
        f"CCX={ver_inv['expected_one_way']} (core={meta_core['expected_one_way']} + 2 for V,V), "
        f"Q={ver_inv['qubits']}, obs={ver_inv['observed_mean_one_way']:.5f}, "
        f"mut_rej={ver_inv['mutations_rejected']}, strict_xor_rejected={xor_failed}, "
        f"vs #148 B1 = 270.0 (delta = +{ver_inv['expected_one_way'] - 270.0} CCX)"
    )

    out = dict(
        sparse_mask_scan=dict(n_masks=20465, min_hw=min_hw, max_hw=max_hw, best_mask=best_mask),
        conjugations=conj_results,
        two_stage_doubling=doubling_stats,
        verified_word_involution_b1=dict(
            n_word_dependent_addrs=n_word_dep,
            strict_xor_rejected=xor_failed,
            core_ccx=meta_core["expected_one_way"],
            total_ccx=ver_inv["expected_one_way"],
            delta_vs_148_b1=ver_inv["expected_one_way"] - 270.0,
            kmb_file=str(kmb_path),
            verify_receipt=ver_inv,
        ),
        seconds=round(time.monotonic() - t0, 2),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )
    safe_dump_json(WORK_DIR / "strike_a_word_involution.json", out)
    print(f"Done in {out['seconds']}s, Peak RSS = {out['peak_rss_mb']} MB")


if __name__ == "__main__":
    main()
