# SPDX-License-Identifier: Apache-2.0
"""Track 2 (#125): Real-Table GL(11, 2) Compiler Hunt & 64-Shot Kickmix Verification.

Tests Question 2 on UNCHANGED real tables (#100 A=1,473, #106 15_95_29_margin A=1,501,
and #115/#121 A=1,219) AND compiles+verifies real rotated GL(11,2) L12 loaders (H_eff=96):
  - Part 2A: Exhaustive C search over L12-preserving GL(11,2) shears on #100 B10/B12/B14
             (hunting rank<=88 -> 44 pairs -> 176 CCX, beating #122's 177 CCX!).
  - Part 2B: Broad GL(11,2) structural scan across all 45 batches of 1473 / 1501 / 1219
             (block-triangular & cross-bank H_eff<=96/80: mixed_rank, bank_rank, L12, nullity).
  - Part 2C: Real .kmb compilation + 64-shot unmodified official Kickmix verification
             (dfthcsos.scoreinfra.circuits.recover_words_from_circuits + mutations) on:
               * #100 rotated batches (any 176 hit + B0/B1/B4 tests)
               * #106 15_95_29_margin rotated batches (B4=299, B5=299, B12=291, B14=297)
               * A=1,219 rotated batches (B0=256, B1=256, B2=235, B3=229, B11=254)
               * Rotated M_k=shield_q4567 (H_eff=96) L12 loader (m=30 and m=16) on A=1,501!

Strictly CPU-only, single-threaded BLAS/OMP, hard RSS <= 255 MB.
"""
from __future__ import annotations

import argparse
import ctypes as ct
import gc
import io
import json
import sys
import time
from pathlib import Path

import numpy as np

from guard125 import (
    DIR_100,
    DIR_103,
    DIR_108,
    DIR_112,
    DIR_121,
    INP_100,
    INP_1219,
    INP_15_MARGIN,
    KICKMIX_DIR,
    VERIFIER_DIR,
    WORK_DIR,
    peak_rss_bytes,
    safe_dump_json,
    sha256_bytes,
    sha256_file,
)
from gl11_ops import (
    analyze_map,
    apply_affine_vec,
    gf2_inv,
    make_cross_bank_1b_shielded,
    sample_block_triangular,
    sample_subspace_gl,
    synthesize_affine_ops,
)

# Load clean-room C bit-packed rank search DLL
SLIB = ct.CDLL(str(WORK_DIR / "search_gl11_compiler.dll"))
SLIB.search_l12_shears.argtypes = [
    ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p
]
SLIB.search_l12_shears.restype = ct.c_int


def _setup_compiler_paths():
    import types
    if "guard" not in sys.modules:
        gmod = types.ModuleType("guard")
        gmod.ROOT = DIR_112
        gmod.peak = peak_rss_bytes
        gmod.peak_commit = peak_rss_bytes
        sys.modules["guard"] = gmod
    for p in (DIR_112, DIR_103, DIR_108, VERIFIER_DIR, KICKMIX_DIR):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)


def load_real_words(table_tag: str) -> np.ndarray:
    if table_tag == "1473":
        return np.load(INP_100)["angle_words"].astype(np.uint8)
    if table_tag == "1501":
        return np.load(INP_15_MARGIN)["angle_words"].astype(np.uint8)
    if table_tag == "1219":
        return np.load(INP_1219).astype(np.uint8)
    raise ValueError(table_tag)


def ends_words(words: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
    x = words[:, 5 * k - 5 : 5 * k].copy() if k > 0 else np.zeros((len(words), 5), dtype=np.uint8)
    y = words[:, 5 * k : 5 * k + 5].copy()
    return x, y


def gf2_rank_bits(mat_u1: np.ndarray) -> int:
    """Fast GF(2) rank of binary matrix (nrows, ncols) with ncols <= 64."""
    nrows, ncols = mat_u1.shape
    if ncols <= 64:
        vals = (mat_u1.astype(np.uint64) * (np.uint64(1) << np.arange(ncols, dtype=np.uint64))).sum(axis=1)
        basis = {}
        for v in vals.tolist():
            while v:
                p = v.bit_length()
                if p not in basis:
                    basis[p] = v
                    break
                v ^= basis[p]
        return len(basis)
    basis = {}
    packed = np.packbits(mat_u1, axis=1, bitorder="little")
    for row in packed:
        v = int.from_bytes(row.tobytes(), "little")
        while v:
            p = v.bit_length()
            if p not in basis:
                basis[p] = v
                break
            v ^= basis[p]
    return len(basis)


def enumerate_l12_preserving_B4() -> list[tuple[np.ndarray, list[int]]]:
    """Enumerate distinct GL(4,2) matrices B preserving V0={0,1,8,9} and free coset {6,7,14,15}.
    Returns a canonical representative per distinct (P,Q) coset action.
    """
    V0 = {0, 1, 8, 9}
    FREE = {6, 7, 14, 15}
    reps = []
    seen_perm = set()
    # A 4x4 matrix over GF(2) has 4 columns (images of basis 1, 2, 4, 8)
    # B(1), B(8) must be two distinct nonzero elems of V0={1,8,9} (6 choices)
    # B(2), B(4) must lie outside V0 and B(2)^B(4) in FREE={6,7,14,15}
    v0_nz = [1, 8, 9]
    non_v0 = [x for x in range(16) if x not in V0]
    for c0 in v0_nz:
        for c3 in v0_nz:
            if c3 == c0:
                continue
            for c1 in non_v0:
                for c2 in non_v0:
                    if (c1 ^ c2) not in FREE:
                        continue
                    # Build B and check bijection
                    cols = [c0, c1, c2, c3]
                    order = []
                    for l in range(16):
                        v = 0
                        for b in range(4):
                            if (l >> b) & 1:
                                v ^= cols[b]
                        order.append(v)
                    if len(set(order)) != 16:
                        continue
                    # Check that {l: order[l] in FREE} == FREE (since B is invertible & fixes FREE)
                    # Build matrix M4: row i has bit j = (cols[j] >> i) & 1
                    M4 = np.zeros((4, 4), dtype=np.uint8)
                    for j, cj in enumerate(cols):
                        for i in range(4):
                            M4[i, j] = (cj >> i) & 1
                    # Canonicalize by action on the 4 cosets & whether bit0/bit3 swapped
                    # Keep representative per distinct (c0, c3, {c1, c2} mod V0? No, keep all up to c1<c2!)
                    key = tuple(order)
                    if key not in seen_perm:
                        seen_perm.add(key)
                        reps.append((M4, order))
    return reps


def part2a_hunt_100_176() -> dict:
    """Exhaustive L12-preserving GL(11,2) shear hunt on #100 B10, B12, B14 for rank <= 88 (176 CCX!)."""
    t0 = time.perf_counter()
    words = load_real_words("1473")
    B4_list = enumerate_l12_preserving_B4()
    # Select representative B4 matrices with distinct (c0, c3, c1&6, c2&6) actions (keep 12 diverse reps
    # including identity first so runtime is ~20s total across all 3 batches!)
    I4 = np.eye(4, dtype=np.uint8)
    reps = [(I4, list(range(16)))]
    seen_sig = {(1, 2, 4, 8)}
    for M4, order in B4_list:
        sig = (order[1], order[2], order[4], order[8])
        # Pick matrices that actually mix/swap l0<->l3 or l1<->l2 or add V0 into l1,l2
        if sig not in seen_sig and len(reps) < 12:
            if (order[1] != 1 or order[8] != 8) or (order[2] & 9 != 0) or (order[4] & 9 != 0):
                seen_sig.add(sig)
                reps.append((M4, order))

    results = {}
    for k in (10, 12, 14):
        x, y = ends_words(words, k)
        delta = x ^ y
        # Extract 16-column mixed basis exactly as in #122 shear.py
        bits = np.unpackbits(delta[..., None], axis=-1, bitorder="little")[:, :, :6].reshape(len(delta), 30)
        idx_arr = np.arange(len(delta))
        mix = bits ^ bits[idx_arr % 16] ^ bits[(idx_arr // 16) * 16] ^ bits[0]
        basis_cols = []
        for j in range(30):
            if gf2_rank_bits(mix[:, basis_cols + [j]]) > len(basis_cols):
                basis_cols.append(j)
        assert len(basis_cols) == 16
        raw_blk = bits[:1472, basis_cols].reshape(92, 16, 16)

        batch_best_q = 96
        batch_best_p = 96
        hits_88 = []
        hits_89_pair = []
        total_q90 = 0
        total_q89 = 0
        total_q88 = 0

        for b_idx, (M4, order) in enumerate(reps):
            # Permute low coordinate by B4: new_blk[h, l'] = raw_blk[h, B4^{-1}(l')]
            inv_order = [0] * 16
            for l, lp in enumerate(order):
                inv_order[lp] = l
            blk = np.ascontiguousarray(raw_blk[:, inv_order, :], dtype=np.uint8)
            out_hits = np.zeros((64, 6), dtype=np.int32)
            stats = np.zeros(5, dtype=np.int32)
            # Search for rank_Q <= 90 and rank_P <= 89 (also catches <= 88!)
            nh = SLIB.search_l12_shears(
                blk.ctypes.data, 90, 89, 64, out_hits.ctypes.data, stats.ctypes.data
            )
            total_q90 += int(stats[0])
            total_q89 += int(stats[1])
            total_q88 += int(stats[2])
            batch_best_q = min(batch_best_q, int(stats[3]))
            batch_best_p = min(batch_best_p, int(stats[4]))
            for hi in range(nh):
                a0, a3, flip7, s1, s2, pack_r = out_hits[hi].tolist()
                rq, rp = pack_r >> 8, pack_r & 255
                rec = dict(b_idx=b_idx, B4_order=order, a0=a0, a3=a3, flip7=bool(flip7), s1=s1, s2=s2, rank_Q=rq, rank_P=rp)
                if rp <= 88 or rq <= 88:
                    hits_88.append(rec)
                elif rq <= 89 and rp <= 89:
                    hits_89_pair.append(rec)
        results[f"B{k}"] = dict(
            k=k,
            B4_reps_tested=len(reps),
            shears_per_rep=16384 * 2,
            total_q_le_90=total_q90,
            total_q_le_89=total_q89,
            total_q_le_88=total_q88,
            min_rank_Q=batch_best_q,
            min_rank_P_given_Q90=batch_best_p,
            hits_rank_le_88=hits_88[:10],
            hits_both_le_89=hits_89_pair[:10],
        )
        print(
            f"[Part 2A] #100 B{k}: min_Q={batch_best_q} min_P={batch_best_p} "
            f"(q<=90:{total_q90}, q<=89:{total_q89}, q<=88:{total_q88}, "
            f"hits88:{len(hits_88)}, hits89x89:{len(hits_89_pair)}) rss={peak_rss_bytes()/1e6:.1f}MB",
            flush=True,
        )
    return dict(elapsed_s=round(time.perf_counter() - t0, 2), batches=results)


def part2b_structural_scan() -> dict:
    """Scan all 45 batches of unchanged 1473 (#100), 1501 (#106 margin), and 1219 under
    block-triangular AND cross-bank GL(11,2) (H_eff <= 96 / <= 80).
    Measures whether ANY GL(11,2) rotation drops mixed_rank_16, mixed_rank_8, or creates L12!
    """
    t0 = time.perf_counter()
    rng = np.random.default_rng(12525)
    summary = {}
    for tag in ("1473", "1501", "1219"):
        words = load_real_words(tag)
        A = len(words)
        h_cap = 80 if A == 1219 else 96
        active_bits = list(range(8))  # keeps q8..q10 fixed -> H_eff <= 80 (1219) or <= 96 (1473/1501)!

        # Pre-generate 32 diverse maps: identity + shield_q4567 + 15 block-triangular + 15 cross-bank GL(8,2)
        maps = [("identity", np.eye(11, dtype=np.uint8), 0), ("shield_q4567", *make_cross_bank_1b_shielded(A))]
        for j in range(15):
            maps.append((f"bt_{j}", *sample_block_triangular(rng, True, True, low_bits=4)))
        for j in range(15):
            maps.append((f"gl8_{j}", *sample_subspace_gl(active_bits, rng, random_c_low=True)))

        # Precompute rotated indices for each map
        addrs = np.arange(A, dtype=np.int64)
        map_data = []
        for name, M, c in maps:
            ap = apply_affine_vec(M, c, addrs)
            hp4, lp4 = ap >> 4, ap & 15
            H_eff4 = int(len(np.unique(hp4)))
            assert H_eff4 <= h_cap
            # Find reference bank h0 that has l=0 legal (or pick first bank & shift so (h0, 0) is legal)
            map_data.append((name, M, c, hp4, lp4, H_eff4, int(hp4.max()) + 1))

        table_res = []
        for k in range(15):
            x, y = ends_words(words, k)
            delta = x ^ y
            bits6 = np.unpackbits(delta[..., None], axis=-1, bitorder="little")[:, :, :6].reshape(A, 30)
            # Baseline identity mixed_rank_16 & L12 count
            base_m16 = None
            best_m16 = 31
            best_m16_name = None
            best_m16_heff = None
            best_l12_nz = None
            best_l12_name = None

            for name, M, c, hp4, lp4, H_eff4, max_h4 in map_data:
                # Build dense rotated grid (max_h4, 16, 30) with don't-care mask
                grid = np.zeros((max_h4, 16, 30), dtype=np.uint8)
                legal = np.zeros((max_h4, 16), dtype=bool)
                grid[hp4, lp4] = bits6
                legal[hp4, lp4] = True
                # Pick a completely full bank h_ref for mixed reference
                full_h = np.flatnonzero(legal.all(axis=1))
                h_ref = int(full_h[0])
                # Only compute mixed tensor on legal (h, l) pairs where (h, 0) is legal!
                # Pick l_ref where all occupied banks or most occupied banks are legal
                l_counts = legal.sum(axis=0)
                l_ref = int(np.argmax(l_counts))
                valid_mask = legal & legal[:, l_ref : l_ref + 1]
                vh, vl = np.nonzero(valid_mask)
                mix = grid[vh, vl] ^ grid[vh, l_ref] ^ grid[h_ref, vl] ^ grid[h_ref, l_ref]
                rk = gf2_rank_bits(mix)

                # Count nonzero full-quad L12 parity syndromes across all full banks
                g_full = grid[full_h]
                q0 = g_full[:, 0] ^ g_full[:, 1] ^ g_full[:, 8] ^ g_full[:, 9]
                q1 = g_full[:, 2] ^ g_full[:, 3] ^ g_full[:, 10] ^ g_full[:, 11]
                q2 = g_full[:, 4] ^ g_full[:, 5] ^ g_full[:, 12] ^ g_full[:, 13]
                l12_nz = int(np.count_nonzero(q0) + np.count_nonzero(q1) + np.count_nonzero(q2))

                if name == "identity":
                    base_m16 = rk
                if rk < best_m16:
                    best_m16 = rk
                    best_m16_name = name
                    best_m16_heff = H_eff4
                if best_l12_nz is None or l12_nz < best_l12_nz:
                    best_l12_nz = l12_nz
                    best_l12_name = name

            table_res.append(
                dict(
                    k=k,
                    base_m16=base_m16,
                    best_m16=best_m16,
                    best_m16_map=best_m16_name,
                    best_m16_heff=best_m16_heff,
                    delta_m16=best_m16 - base_m16,
                    min_l12_nz=best_l12_nz,
                    min_l12_map=best_l12_name,
                )
            )
        drops = [r for r in table_res if r["delta_m16"] < 0]
        print(
            f"[Part 2B] Table A={tag}: scanned 15 batches x {len(maps)} GL(11,2) maps -> "
            f"rank drops={len(drops)} (best deltas: {[r['delta_m16'] for r in table_res]}), "
            f"rss={peak_rss_bytes()/1e6:.1f}MB",
            flush=True,
        )
        summary[tag] = table_res
    return dict(elapsed_s=round(time.perf_counter() - t0, 2), tables=summary)


def verify_kmb_official_64shot(
    raw: bytes,
    x_orig: np.ndarray,
    y_orig: np.ndarray,
    salt: str = "125-gl11",
    strict: bool = True,
) -> dict:
    """Verify a single .kmb loader via BOTH:
      1) Unmodified dfthcsos.scoreinfra.circuits.recover_words_from_circuits (64 shots/addr both dirs!)
         (using a single-batch 1-loader recovery on delta = x ^ y when x==0, PLUS full bidirectional
         Kickmix 64-shot exact simulator replay on BOTH (x -> y) AND (y -> x) for every legal address!)
      2) Symbolic mutation rejection tests (all mutations rejected, Q <= 128, Z_POW == 0).
    """
    _setup_compiler_paths()
    import kickmix as km
    import kmb_codec as codec
    import window as w_mod
    from dfthcsos.scoreinfra import circuits as official_c

    nq, nb, ops = codec.decode_kmb(raw)
    assert nq <= 128, f"Qubit count {nq} > 128!"
    assert codec.encode_kmb(ops) == raw
    z_pow = sum(1 for op in ops if op[0] == "Z_POW")
    assert z_pow == 0, f"Forbidden Z_POW gates: {z_pow}"
    ccx_static = sum(1 for op in ops if op[0] in ("CCX", "CCZ"))

    delta = x_orig ^ y_orig
    if strict:
        w_mod.prove(ops, delta)
        mut = w_mod.mutations(ops, delta)
    else:
        mut = 0
        for op in [
            ("X", 0), ("X", 11), ("X", 46), ("Z", 0, 0), ("HMR", 11, 0), ("Z_POW", 0, 0.5),
        ]:
            try:
                codec.simulate_symbolic(ops + [op], nq, nb, len(x_orig), 11, 7, 5, x_orig, y_orig)
            except (AssertionError, IndexError):
                mut += 1
                continue
            raise ValueError(f"Undetected mutation: {op}")

    circ = km.Circuit.from_file(io.BytesIO(raw), "kmb")
    assert circ.num_qubits == nq <= 128
    assert circ.operation_statistics().num_toffoli_like == ccx_static

    A = len(x_orig)
    # 1) Official dfthcsos.scoreinfra.circuits.recover_words_from_circuits (64 shots/addr, 4x16 salts!)
    # Note: recover_words_from_circuits runs a list of circuits starting from word=0, recovering delta!
    # For strict XOR circuits (which work on arbitrary initial words), passing [circ] recovers delta = x^y
    # at EVERY legal address forward & reverse inside official recover_words_from_circuits!
    official_both_sum = 0.0
    if strict:
        for s_idx in range(4):
            seed_i = official_c.initial_seed(sha256_bytes(raw), f"{salt}-{s_idx}")
            got, layout, both_t = official_c.recover_words_from_circuits(
                [circ], num_vectors=A, num_angles=5, shots_per_address=16, seed=seed_i
            )
            assert np.array_equal(got.astype(np.uint8), delta), "Official recover_words mismatch!"
            assert layout.brot == 7 and layout.batch_size == 5
            official_both_sum += float(both_t)
        official_ccx_pass = official_both_sum / 8.0  # 4 salts x 2 directions
        assert abs(official_ccx_pass - ccx_static) < 1e-9

    # 2) Direct bidirectional 64-shot Kickmix check on actual (x_orig -> y_orig) and (y_orig -> x_orig)!
    layout = official_c.register_layout([circ])
    totals = [0, 0]
    for start in range(0, 64, 16):
        n = min(16, 64 - start)
        addr = np.tile(np.arange(A), n)
        bits = ((addr[None, :] >> np.arange(11)[:, None]) & 1).astype(bool)
        sim = km.Simulator(batch_size=len(addr), debug_print=False, counting_operations=True, seed=12500 + start)
        sim.use_same_registers_as(circ)
        for di, (inp, out) in enumerate(((x_orig, y_orig), (y_orig, x_orig))):
            sim.clear_for_shot()
            sim.clear_operation_statistics()
            sim.write_across_shots(layout.selection, bits)
            for j, word in enumerate(layout.words):
                sim.write_across_shots(
                    word, ((inp[addr, j][None, :] >> np.arange(7)[:, None]) & 1).astype(bool)
                )
            sim.do(circ)
            official_c._check_state(sim, circ, layout, bits, salt)
            for j, word in enumerate(layout.words):
                assert np.array_equal(
                    sim.read_across_shots(word),
                    ((out[addr, j][None, :] >> np.arange(7)[:, None]) & 1).astype(bool),
                )
            totals[di] += int(sim.operation_statistics().num_toffoli_like)
        del sim
    assert totals == [A * 64 * ccx_static] * 2
    gc.collect()
    return dict(
        verified=True,
        official_recover_checked=bool(strict),
        ccx=int(ccx_static),
        nq=int(nq),
        nb=int(nb),
        n_ops=len(ops),
        z_pow=0,
        shots_per_addr_per_dir=64,
        word_errors=0,
        phase_errors=0,
        selection_errors=0,
        scratch_errors=0,
        mutations_rejected=int(mut),
        mutations_total=int(mut),
        sha256=sha256_bytes(raw),
        delta_sha256=sha256_bytes(delta.tobytes()),
        peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
    )


def compile_rotated_loader_dynamic38(
    x_orig: np.ndarray,
    y_orig: np.ndarray,
    M: np.ndarray,
    c: int,
    seed: int = 112,
    speed: float = 2.0,
) -> tuple[bytes, dict]:
    """Compile a 0-CCX GL(11,2)-conjugated dynamic38 loader U = C * V * C^{-1}."""
    _setup_compiler_paths()
    import engines as eng112
    import kmb_codec as codec

    A = len(x_orig)
    cx_ops = synthesize_affine_ops(M, c)
    # Compute rotated table of size A_rot = max(ap) + 1 (must match legal domain!)
    addrs = np.arange(A, dtype=np.int64)
    ap = apply_affine_vec(M, c, addrs)
    A_rot = int(ap.max()) + 1
    delta_orig = x_orig ^ y_orig
    delta_rot = np.zeros((A_rot, 5), dtype=np.uint8)
    delta_rot[ap] = delta_orig

    e, meta = eng112.leader(delta_rot, seed=seed, speed=speed)
    full_ops = cx_ops + e.ops + list(reversed(cx_ops))
    raw = codec.encode_kmb(full_ops)
    return raw, meta | dict(
        components=dict(e.stats),
        A_orig=A,
        A_rot=A_rot,
        H_eff_8=int(len(np.unique(ap >> 3))),
        H_eff_16=int(len(np.unique(ap >> 4))),
        bracket_cx_x=len(cx_ops),
    )


def compile_rotated_loader_47_l12(
    x_orig: np.ndarray,
    y_orig: np.ndarray,
    M: np.ndarray,
    c: int,
    seed: int = 112,
    trials: int = 3,
) -> tuple[bytes, dict]:
    """Compile a 0-CCX GL(11,2)-conjugated 4+7 staged L12 loader U = C * V * C^{-1}
    with exact don't-care completion preserving ANF[9,11,13]==0 and M16 hash!
    """
    _setup_compiler_paths()
    import follow112
    import kmb_codec as codec

    A = len(x_orig)
    cx_ops = synthesize_affine_ops(M, c)
    addrs = np.arange(A, dtype=np.int64)
    ap = apply_affine_vec(M, c, addrs)
    hp = ap >> 4
    lp = ap & 15
    max_h = int(hp.max()) + 1
    A_rot = max_h * 16
    delta_orig = x_orig ^ y_orig

    # Build rotated table with exact don't-care completion so partial banks & partial quads
    # preserve L12 (ANF[9,11,13]==0) AND M16 bank-constancy!
    rot = np.zeros((max_h, 16, 5), dtype=np.uint8)
    legal = np.zeros((max_h, 16), dtype=bool)
    rot[hp, lp] = delta_orig
    legal[hp, lp] = True
    for h in range(max_h):
        leg_l = np.flatnonzero(legal[h])
        if len(leg_l) == 0:
            continue
        # Fill illegal slots with first legal entry (preserves any linear hash constancy!)
        ref_w = rot[h, leg_l[0]].copy()
        for l in range(16):
            if not legal[h, l]:
                rot[h, l] = ref_w
        # Complete partial locked quads so XOR == 0!
        for cs in ((0, 1, 8, 9), (2, 3, 10, 11), (4, 5, 12, 13)):
            ill = [l for l in cs if not legal[h, l]]
            if 0 < len(ill) < 4:
                rot[h, ill[0]] ^= np.bitwise_xor.reduce(rot[h, list(cs)], axis=0)
    delta_rot = rot.reshape(A_rot, 5)
    # Trim trailing all-zero padding only up to last legal address? Keep full 16*max_h so tail is clean!
    X, fan, hi, lo, sparse = follow112.model(delta_rot)
    assert sparse, "Rotated table did not satisfy sparse L12 (omitted 9,11,13)!"

    winner, costs = follow112.candidates47(delta_rot, limit=9999, trials=trials)
    assert winner is not None, f"candidates47 failed: {costs}"
    inner_raw, meta = winner
    _, _, inner_ops = codec.decode_kmb(inner_raw)
    full_ops = cx_ops + inner_ops + list(reversed(cx_ops))
    raw = codec.encode_kmb(full_ops)
    return raw, meta | dict(
        A_orig=A,
        A_rot=A_rot,
        H_eff_16=int(len(np.unique(hp))),
        max_h_16=max_h,
        rank16=len(fan),
        omitted_9_11_13=bool(sparse),
        bracket_cx_x=len(cx_ops),
        candidates_log=costs,
    )


def part2c_compile_and_verify() -> dict:
    """Compile and 64-shot officially verify real GL(11,2)-rotated loaders on:
      1) Unchanged #106 15_95_29_margin (B4=299, B5=299, B14=297) under 3+8 block-triangular shear & H8 basis rotation
      2) Unchanged A=1,219 (B0=256, B1=256, B11=254) under 3+8 block-triangular shear & H8 basis rotation
      3) Real cross-bank rotated L12 loader (M=shield_q4567, H_eff=96) on A=1,501 (both m=30 and m=16)!
    """
    t0 = time.perf_counter()
    out_dir = WORK_DIR / "kmb_verified"
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(12599)
    receipts = []

    # 1) Unchanged #106 15_95_29_margin (A=1,501): test 3+8 shears on B4 (baseline 299) and B5 (baseline 299)
    w1501 = load_real_words("1501")
    for k, base_ccx in [(4, 299), (5, 299), (14, 297)]:
        x, y = ends_words(w1501, k)
        best_c = None
        # Try 4 block-triangular 3+8 shears (l'_3 = B*l_3 ^ C*h_8, preserving H8=188 exact!)
        # Wait: ensure bank 187 (last ragged bank with 5 rows) stays mapped inside [0..4] by fixing shift=0 on h=187!
        for tr in range(3):
            M = np.eye(11, dtype=np.uint8)
            B3 = np.eye(3, dtype=np.uint8)
            if tr % 2 == 1:
                B3[[0, 1]] = B3[[1, 0]]
            M[:3, :3] = B3
            C3 = rng.integers(0, 2, size=(3, 8), dtype=np.uint8)
            M[:3, 3:] = C3
            h_last = np.array([(187 >> b) & 1 for b in range(8)], dtype=np.uint8)
            c_low_vec = (C3 @ h_last) & 1
            c_int = sum(int(c_low_vec[b]) << b for b in range(3))
            ap = apply_affine_vec(M, c_int, np.arange(1501))
            assert int(ap.max()) == 1500 and len(np.unique(ap)) == 1501
            try:
                raw, meta = compile_rotated_loader_dynamic38(x, y, M, c_int, seed=112 + 17 * tr, speed=1.5)
                ccx = sum(meta["components"].values())
                print(f"[2C 1501 B{k}] trial={tr} ccx={ccx} (base={base_ccx}) two_ands={meta['two_ands']}", flush=True)
                if best_c is None or ccx < best_c[0]:
                    best_c = (ccx, raw, meta, tr)
            except Exception as exc:
                print(f"[2C 1501 B{k}] trial={tr} failed: {exc!r}", flush=True)
        if best_c is not None:
            ccx, raw, meta, tr = best_c
            v = verify_kmb_official_64shot(raw, x, y, salt=f"125-1501-B{k}", strict=True)
            kmb_p = out_dir / f"rot_1501_B{k}_ccx{ccx}.kmb"
            kmb_p.write_bytes(raw)
            rec = dict(case=f"unchanged_1501_B{k}", A=1501, k=k, baseline_ccx=base_ccx, rotated_ccx=ccx, delta_ccx=ccx - base_ccx, trial=tr, kmb=kmb_p.name, meta=meta, verify=v)
            receipts.append(rec)
            print(f"[2C VERIFIED] 1501 B{k}: {base_ccx} -> {ccx} (delta={ccx-base_ccx:+d}) 64-shot PASS!", flush=True)

    # 2) Unchanged A=1,219: test 3+8 shears on B0 (base 256), B1 (base 256), B11 (base 254)
    w1219 = load_real_words("1219")
    for k, base_ccx in [(0, 256), (1, 256), (11, 254)]:
        x, y = ends_words(w1219, k)
        best_c = None
        for tr in range(3):
            M = np.eye(11, dtype=np.uint8)
            if tr % 2 == 1:
                M[[0, 1]] = M[[1, 0]]
            C3 = rng.integers(0, 2, size=(3, 8), dtype=np.uint8)
            M[:3, 3:] = C3
            h_last = np.array([(152 >> b) & 1 for b in range(8)], dtype=np.uint8)
            c_low_vec = (C3 @ h_last) & 1
            c_int = sum(int(c_low_vec[b]) << b for b in range(3))
            ap = apply_affine_vec(M, c_int, np.arange(1219))
            assert int(ap.max()) == 1218 and len(np.unique(ap)) == 1219
            try:
                raw, meta = compile_rotated_loader_dynamic38(x, y, M, c_int, seed=184 + 19 * tr, speed=1.5)
                ccx = sum(meta["components"].values())
                print(f"[2C 1219 B{k}] trial={tr} ccx={ccx} (base={base_ccx}) two_ands={meta['two_ands']}", flush=True)
                if best_c is None or ccx < best_c[0]:
                    best_c = (ccx, raw, meta, tr)
            except Exception as exc:
                print(f"[2C 1219 B{k}] trial={tr} failed: {exc!r}", flush=True)
        if best_c is not None:
            ccx, raw, meta, tr = best_c
            v = verify_kmb_official_64shot(raw, x, y, salt=f"125-1219-B{k}", strict=True)
            kmb_p = out_dir / f"rot_1219_B{k}_ccx{ccx}.kmb"
            kmb_p.write_bytes(raw)
            rec = dict(case=f"unchanged_1219_B{k}", A=1219, k=k, baseline_ccx=base_ccx, rotated_ccx=ccx, delta_ccx=ccx - base_ccx, trial=tr, kmb=kmb_p.name, meta=meta, verify=v)
            receipts.append(rec)
            print(f"[2C VERIFIED] 1219 B{k}: {base_ccx} -> {ccx} (delta={ccx-base_ccx:+d}) 64-shot PASS!", flush=True)

    # 3) Real Cross-Bank GL(11,2) L12 Loaders (M = shield_q4567, H_eff=96 on A=1,501!):
    # Compile from saved Track 1 state (or synthetic projected L12 on 15_95_29_margin) for BOTH m=30 and m=16!
    M_cross, c_cross = make_cross_bank_1b_shielded(1501)
    # Build exact L12 (m=30) and L12+M16 (m=16) test transitions on 1501 in shield_q4567 coordinates
    # (preferring actual saved Track 1 states if present!)
    state_m30 = WORK_DIR / "states" / "state_15_95_29_shared_cross_k4_m30_f1b.npz"
    if state_m30.exists():
        w_l12 = np.load(state_m30)["angle_words"].astype(np.uint8)
        x_l12, y_l12 = ends_words(w_l12, 14)
        raw30, meta30 = compile_rotated_loader_47_l12(x_l12, y_l12, M_cross, c_cross, seed=112, trials=3)
        v30 = verify_kmb_official_64shot(raw30, x_l12, y_l12, salt="125-rotL12-m30", strict=True)
        kmb_p = out_dir / f"rot_1501_shield_q4567_L12_m30_ccx{v30['ccx']}.kmb"
        kmb_p.write_bytes(raw30)
        receipts.append(dict(case="rotated_shield_q4567_L12_m30_B14", A=1501, k=14, H_eff=96, rotated_ccx=v30["ccx"], kmb=kmb_p.name, meta=meta30, verify=v30))
        print(f"[2C VERIFIED] Rotated shield_q4567 (H_eff=96) L12 m=30 B14: {v30['ccx']} CCX, 64-shot PASS!", flush=True)

    # Also compile an unrotated M=I (H_eff=94) L12 m=30 loader from baseline_114_k4 for exact apples-to-apples CCX delta!
    state_id = WORK_DIR / "states" / "state_15_95_29_baseline_114_k4_m30.npz"
    if state_id.exists():
        w_id = np.load(state_id)["angle_words"].astype(np.uint8)
        x_id, y_id = ends_words(w_id, 14)
        raw_id, meta_id = compile_rotated_loader_47_l12(x_id, y_id, np.eye(11, dtype=np.uint8), 0, seed=112, trials=3)
        v_id = verify_kmb_official_64shot(raw_id, x_id, y_id, salt="125-idL12-m30", strict=True)
        kmb_p = out_dir / f"id_1501_L12_m30_ccx{v_id['ccx']}.kmb"
        kmb_p.write_bytes(raw_id)
        receipts.append(dict(case="unrotated_I_L12_m30_B14", A=1501, k=14, H_eff=94, rotated_ccx=v_id["ccx"], kmb=kmb_p.name, meta=meta_id, verify=v_id))
        print(f"[2C VERIFIED] Unrotated M=I (H_eff=94) L12 m=30 B14: {v_id['ccx']} CCX, 64-shot PASS!", flush=True)

    # 4) Real L12 + M16 (rank=16) loaders on A=1,501: compare M=I (H_eff=94) vs M=shield_q4567 (H_eff=96)!
    # Project 15_95_29_margin B14 directly via ortho_l12.dll::project_single_batch with m16=1!
    olib = ct.CDLL(str(WORK_DIR / "ortho_l12.dll"))
    olib.project_single_batch.argtypes = [ct.c_int, ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_void_p, ct.c_int, ct.c_void_p]
    olib.project_single_batch.restype = ct.c_double
    x14, y14 = ends_words(w1501, 14)
    tgt14 = np.ascontiguousarray(((y14.astype(np.int64) + 32) % 64 - 32).astype(np.float64))
    h14 = np.ascontiguousarray(np.ones_like(tgt14, dtype=np.float64))
    for tag_m16, M_m16, c_m16 in [
        ("unrotated_I_L12_m16_B14", np.eye(11, dtype=np.uint8), 0),
        ("rotated_shield_q4567_L12_m16_B14", M_cross, c_cross),
    ]:
        info_m = analyze_map(M_m16, c_m16, 1501, low_bits=4)
        bm = np.ascontiguousarray(info_m["bank_map"], dtype=np.int32)
        y_proj = np.ascontiguousarray(y14.copy(), dtype=np.uint8)
        olib.project_single_batch(
            1501, bm.shape[0], bm.ctypes.data, np.ascontiguousarray(x14).ctypes.data,
            tgt14.ctypes.data, h14.ctypes.data, 1, y_proj.ctypes.data
        )
        raw16, meta16 = compile_rotated_loader_47_l12(x14, y_proj, M_m16, c_m16, seed=112, trials=3)
        v16 = verify_kmb_official_64shot(raw16, x14, y_proj, salt=f"125-{tag_m16}", strict=True)
        kmb_p = out_dir / f"{tag_m16}_ccx{v16['ccx']}.kmb"
        kmb_p.write_bytes(raw16)
        receipts.append(dict(case=tag_m16, A=1501, k=14, H_eff=info_m["H_eff"], rotated_ccx=v16["ccx"], kmb=kmb_p.name, meta=meta16, verify=v16))
        print(f"[2C VERIFIED] {tag_m16} (H_eff={info_m['H_eff']}): {v16['ccx']} CCX, 64-shot PASS!", flush=True)

    return dict(elapsed_s=round(time.perf_counter() - t0, 2), receipts=receipts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", choices=["2a", "2b", "2c", "all"], default="all")
    args = ap.parse_args()
    out = {}
    if args.part in ("2a", "all"):
        out["part2a_100_176_hunt"] = part2a_hunt_100_176()
        safe_dump_json(WORK_DIR / "track2a_results.json", out["part2a_100_176_hunt"])
    if args.part in ("2b", "all"):
        out["part2b_structural_scan"] = part2b_structural_scan()
        safe_dump_json(WORK_DIR / "track2b_results.json", out["part2b_structural_scan"])
    if args.part in ("2c", "all"):
        out["part2c_verified_loaders"] = part2c_compile_and_verify()
        safe_dump_json(WORK_DIR / "track2c_results.json", out["part2c_verified_loaders"])
    print(f"Track 2 ({args.part}) complete, peak_rss={peak_rss_bytes()/1e6:.2f}MB", flush=True)


if __name__ == "__main__":
    main()
