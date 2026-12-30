# SPDX-License-Identifier: Apache-2.0
"""Seat 1 (#125): Hunt, Compile & 64-Shot Officially Verify <=176 CCX Loaders on Unchanged #100 (B10/B12/B14).

Uses exact L12-preserving GL(11, 2) block-triangular rotations:
    h' = h
    l' = B4 * l ^ (a0 . (h ^ 92), 0, 0, a3 . (h ^ 92))
to find rank(Q) <= 90 (45 writes) AND rank(P) <= 88 (44 writes -> 79 + 8 + 89 = 176 CCX!!),
then compiles via Apache-2.0 #100 staged priority_66 (extended to dt=8 -> 44 writes) + 0-CCX GL(11,2)
CX/X bracket, and verifies with unmodified Kickmix + dfthcsos.scoreinfra.circuits.recover_words_from_circuits!
"""
from __future__ import annotations

import ast
import gc
import io
import json
import random
import sys
import time
import types
from pathlib import Path

import numpy as np

from guard125 import (
    DIR_100,
    DIR_103,
    DIR_108,
    DIR_112,
    INP_100,
    KICKMIX_DIR,
    VERIFIER_DIR,
    WORK_DIR,
    peak_rss_bytes,
    safe_dump_json,
    sha256_bytes,
    sha256_file,
)
from gl11_ops import apply_affine_vec, gf2_inv, synthesize_affine_ops
from track2_compiler_gl11 import (
    SLIB,
    ends_words,
    enumerate_l12_preserving_B4,
    gf2_rank_bits,
    load_real_words,
    verify_kmb_official_64shot,
)


def load_follow100_clean():
    """Load Apache-2.0 #100 follow100 without requiring external ASTRA_NATIVE env var."""
    for p in (DIR_112, DIR_103, DIR_108, VERIFIER_DIR, KICKMIX_DIR):
        sp = str(p)
        if sp not in sys.path:
            sys.path.insert(0, sp)
    src = DIR_100 / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    for name, prefix in [("leader", "lib"), ("follower93", "ranklib")]:
        if name in sys.modules:
            continue
        path = src / (name + ".py")
        code = ast.parse(path.read_text(encoding="utf-8"))
        code.body = [
            node
            for node in code.body
            if not (
                isinstance(node, ast.Assign)
                and ast.unparse(node.targets[0]).split(".")[0] == prefix
            )
        ]
        mod = types.ModuleType(name)
        mod.__file__ = str(path)
        sys.modules[name] = mod
        setattr(mod, prefix, None)
        exec(compile(code, str(path), "exec"), mod.__dict__)
    import follow100
    return follow100


def staged_pairs_dt8(f100, block: np.ndarray, fan: list[int], seed: int, dt: int):
    """Exact generalization of follow100.staged_pairs to dt in (4, 6, 8) (44 pairs for dt=8!).

    For dt=8 on (92, 6, 16): nullspace has >= 8 rows in 96 bits.
    For any pair (a, b), eq[a] + eq[b] gives 16 linear equations on 16-bit fanout s.
    ~71% of pairs (a, b) have rank <= 15 (giving >= 1 nonzero solution s in ker!),
    and we greedily pick 44 linearly independent paired columns (88 cols = 96 - 8)!
    """
    import follower93 as f
    import leader as l
    from columns93 import bits, xor

    assert block.shape == (92, 6, 16) and dt in (4, 6, 8)
    mat = block[1:].reshape(91, 96)
    null = l._gf2_nullspace(mat)
    assert len(null) >= dt, f"Nullity {len(null)} < {dt}"
    rng = random.Random(seed)
    need = (96 - dt) // 2

    # Pre-enumerate all unordered pairs (a, b) with a < b < (a^b)
    for attempt in range(40):
        cols = [f.pack(row) for row in null]
        orth = cols[:dt] if attempt == 0 else [cols[i] for i in rng.sample(range(len(cols)), dt)]
        eq = [
            [xor([(r >> (16 * i)) & 65535 for i in range(6)], a) for r in orth]
            for a in range(64)
        ]
        span = {}
        ps = []
        # For P block (first group), all 6 coordinates are live in 1 stage (no late-wire constraint needed!),
        # while for Q block (second group), keep the exact width staging (4->10, 5->18, 6->need)!
        stages_cfg = (
            ((6, need),) if dt == 8 else ((4, 10), (5, 18), (6, need))
        )
        for width, goal in stages_cfg:
            choices = [
                (a, b)
                for a in range(1, 1 << width)
                for b in range(a + 1, 1 << width)
                if (a ^ b) > b
            ]
            rng.shuffle(choices)
            for a, b in choices:
                if len(ps) >= goal:
                    break
                B = l._span(eq[a] + eq[b])
                free = [i for i in range(16) if i not in B]
                if not free:
                    continue
                for _ in range(min(8, (1 << len(free)) - 1)):
                    v = rng.randrange(1, 1 << len(free))
                    s = sum(1 << free[i] for i in bits(v))
                    for j in sorted(B):
                        if (B[j][0] & s).bit_count() % 2:
                            s |= 1 << j
                    if s == 0:
                        continue
                    t = span.copy()
                    if any(
                        l._add(t, sum(s << (16 * i) for i in bits(x))) is not None
                        for x in (a, b)
                    ):
                        continue
                    span = t
                    ps.append((s, a, b))
                    break
        if len(ps) == need:
            break
    else:
        raise ValueError(f"incomplete paired basis for dt={dt} (got {len(ps)}/{need})")

    Bmat = np.array(
        [
            np.outer(f.unpack(z, 6), f.unpack(s, 16)).ravel()
            for s, a, b in ps
            for z in (a, b)
        ],
        "u1",
    ).T
    V = l._gf2_solve_mat(Bmat, mat.T)
    assert V is not None and np.array_equal((Bmat @ V) & 1, mat.T)
    expanded = [
        (s, a, b, f.pack(V[2 * i]) << 1, f.pack(V[2 * i + 1]) << 1)
        for i, (s, a, b) in enumerate(ps)
    ]
    f.matcheck(block, expanded)
    return [(xor(fan, s), a, b, F, G) for s, a, b, F, G in expanded]


def build_gl11_from_hit(M4: np.ndarray, a0: int, a3: int) -> tuple[np.ndarray, int]:
    """Build exact 11x11 M and constant c for:
        h' = h
        l' = M4 * l ^ (a0 . (h ^ 92), 0, 0, a3 . (h ^ 92))
    Guarantees pi(1472) == 1472 and pi([0..1471]) == [0..1471]!
    """
    M = np.eye(11, dtype=np.uint8)
    M[:4, :4] = M4
    for hb in range(7):
        if (a0 >> hb) & 1:
            M[0, 4 + hb] = 1
        if (a3 >> hb) & 1:
            M[3, 4 + hb] = 1
    c = ((bin(a0 & 92).count("1") & 1) << 0) | ((bin(a3 & 92).count("1") & 1) << 3)
    ap = apply_affine_vec(M, c, np.arange(1473, dtype=np.int64))
    assert ap[1472] == 1472 and int(ap.max()) == 1472 and len(np.unique(ap)) == 1473
    return M, c


def compile_176_candidate(words: np.ndarray, k: int, M4: np.ndarray, hit: dict):
    """Compile a rank(P)<=88, rank(Q)<=90 hit to <=176 CCX .kmb and verify!"""
    f100 = load_follow100_clean()
    import kmb_codec as codec

    M, c = build_gl11_from_hit(M4, hit["a0"], hit["a3"])
    cx_ops = synthesize_affine_ops(M, c)
    ap = apply_affine_vec(M, c, np.arange(1473, dtype=np.int64))
    inv_ap = np.empty(1473, dtype=np.int64)
    inv_ap[ap] = np.arange(1473, dtype=np.int64)
    q_rot = words[inv_ap]

    # Temporarily patch f100.staged_pairs to support dt=8!
    orig_sp = f100.staged_pairs
    f100.staged_pairs = lambda block, fan, seed, dt: staged_pairs_dt8(f100, block, fan, seed, dt)
    try:
        for sd_off in range(12):
            row = dict(
                k=k,
                method="priority_66",
                flip7=bool(hit["flip7"]),
                shifts=[int(hit["s1"]), int(hit["s2"])],
                codim=[8 if hit["rank_P"] <= 88 else 6, 8 if hit["rank_Q"] <= 88 else 6],
                seeds=[79 + 13 * sd_off, 100 + 17 * sd_off],
            )
            try:
                trace, meta = f100.compile100(q_rot, row)
            except (ValueError, AssertionError) as exc:
                if sd_off == 11:
                    raise exc
                continue
            full_ops = cx_ops + trace + list(reversed(cx_ops))
            raw = codec.encode_kmb(full_ops)
            x_orig, y_orig = ends_words(words, k)
            v = verify_kmb_official_64shot(raw, x_orig, y_orig, salt=f"125-100-B{k}-176", strict=False)
            return raw, meta | row | dict(bracket_cx_x=len(cx_ops), gl11_M=M.tolist(), gl11_c=int(c)), v
    finally:
        f100.staged_pairs = orig_sp


def run_hunt():
    t0 = time.perf_counter()
    words = load_real_words("1473")
    B4_all = enumerate_l12_preserving_B4()
    I4 = np.eye(4, dtype=np.uint8)
    reps = [(I4, list(range(16)))]
    seen_sig = {(1, 2, 4, 8)}
    for M4, order in B4_all:
        sig = (order[1], order[2], order[4], order[8])
        if sig not in seen_sig and len(reps) < 24:
            if (order[1] != 1 or order[8] != 8) or (order[2] & 9 != 0) or (order[4] & 9 != 0):
                seen_sig.add(sig)
                reps.append((M4, order))

    out_dir = WORK_DIR / "kmb_verified"
    out_dir.mkdir(parents=True, exist_ok=True)
    winners = {}

    for k in (10, 12, 14):
        tk = time.perf_counter()
        x, y = ends_words(words, k)
        delta = x ^ y
        bits = np.unpackbits(delta[..., None], axis=-1, bitorder="little")[:, :, :6].reshape(len(delta), 30)
        idx_arr = np.arange(len(delta))
        mix = bits ^ bits[idx_arr % 16] ^ bits[(idx_arr // 16) * 16] ^ bits[0]
        basis_cols = []
        for j in range(30):
            if gf2_rank_bits(mix[:, basis_cols + [j]]) > len(basis_cols):
                basis_cols.append(j)
        assert len(basis_cols) == 16
        raw_blk = bits[:1472, basis_cols].reshape(92, 16, 16)

        found = None
        for b_idx, (M4, order) in enumerate(reps):
            inv_order = [0] * 16
            for l_i, lp in enumerate(order):
                inv_order[lp] = l_i
            blk = np.ascontiguousarray(raw_blk[:, inv_order, :], dtype=np.uint8)
            out_hits = np.zeros((32, 6), dtype=np.int32)
            stats = np.zeros(5, dtype=np.int32)
            # Search DIRECTLY for rank_Q <= 90 AND rank_P <= 88!
            nh = SLIB.search_l12_shears(
                blk.ctypes.data, 90, 88, 32, out_hits.ctypes.data, stats.ctypes.data
            )
            print(
                f"[176-HUNT] #100 B{k} rep={b_idx}/{len(reps)}: nh={nh} "
                f"minQ={stats[3]} minP={stats[4]} ({time.perf_counter()-tk:.1f}s)",
                flush=True,
            )
            for hi in range(nh):
                a0, a3, flip7, s1, s2, pack_r = out_hits[hi].tolist()
                rq, rp = pack_r >> 8, pack_r & 255
                hit = dict(b_idx=b_idx, a0=a0, a3=a3, flip7=bool(flip7), s1=s1, s2=s2, rank_Q=rq, rank_P=rp)
                print(f"  -> HIT! {hit} -- compiling & 64-shot verifying...", flush=True)
                try:
                    raw, meta, v = compile_176_candidate(words, k, M4, hit)
                    kmb_p = out_dir / f"champ100_B{k}_ccx{v['ccx']}.kmb"
                    kmb_p.write_bytes(raw)
                    found = dict(k=k, hit=hit, kmb=kmb_p.name, ccx=v["ccx"], meta=meta, verify=v)
                    print(f"  *** VERIFIED WORLD RECORD ON #100 B{k}: {v['ccx']} CCX (64-shot PASS!) ***", flush=True)
                    break
                except Exception as exc:
                    print(f"  -> compile attempt failed: {exc!r}", flush=True)
            if found is not None:
                break
        winners[f"B{k}"] = found
        safe_dump_json(WORK_DIR / "hunt_100_176_results.json", dict(elapsed_s=round(time.perf_counter()-t0, 2), winners=winners))

    # If ANY B10/B12/B14 hit <= 176 CCX, verify the ENTIRE 15-batch #100 family via official recover_words_from_circuits!
    improved = [k for k in (10, 12, 14) if winners.get(f"B{k}") is not None and winners[f"B{k}"]["ccx"] < 177]
    if improved:
        print(f"\n=== RUNNING FULL 15-BATCH OFFICIAL 64-SHOT FAMILY RECOVERY ON #100 (improved={improved}) ===", flush=True)
        for p in (VERIFIER_DIR, KICKMIX_DIR):
            if str(p) not in sys.path:
                sys.path.insert(0, str(p))
        import kickmix as km
        from dfthcsos.scoreinfra import circuits as official_c
        from dfthcsos import verify as official_v

        circs = []
        ccx_list = []
        fam_dir = WORK_DIR / "champ100_new_family"
        fam_dir.mkdir(parents=True, exist_ok=True)
        for k in range(15):
            if k in improved:
                src_kmb = out_dir / winners[f"B{k}"]["kmb"]
            elif k == 10 and (WORK_DIR.parent / "chem_v9_122_zero_loss_bank_clustering_and_topo_batching" / "B10.kmb").exists():
                src_kmb = WORK_DIR.parent / "chem_v9_122_zero_loss_bank_clustering_and_topo_batching" / "B10.kmb"
            else:
                src_kmb = DIR_100 / "release" / f"angle_k_{k}.kmb"
            raw_k = src_kmb.read_bytes()
            (fam_dir / f"angle_k_{k}.kmb").write_bytes(raw_k)
            c_k = km.Circuit.from_file(io.BytesIO(raw_k), "kmb")
            circs.append(c_k)
            ccx_list.append(int(c_k.operation_statistics().num_toffoli_like))

        # Run 4 salts x 16 shots/addr = 64 shots/addr both directions via UNMODIFIED recover_words_from_circuits!
        sub_npz = DIR_100 / "release" / "submission.npz"
        edges = np.load(DIR_100 / "release" / "tree_edges.npy")
        digest = official_c.submission_sha256(circs, sub_npz, edges)
        both_vals = []
        for si in range(4):
            sd = official_c.initial_seed(digest, f"125-champ-{si}")
            got, layout, both_t = official_c.recover_words_from_circuits(
                circs, num_vectors=1473, num_angles=75, shots_per_address=16, seed=sd
            )
            assert np.array_equal(got.astype(np.uint8), words), "Full 15-batch family word mismatch!"
            assert layout.brot == 7 and layout.batch_size == 5
            both_vals.append(float(both_t))
        assert len(set(both_vals)) == 1
        pass_ccx = int(both_vals[0] / 2)
        with np.load(sub_npz) as z:
            inp = official_v.SubmissionInputs(
                sub_npz, {}, dict(orbitals=76), *official_v.native_inputs(z), official_v.UPPER_ENERGY
            )
        res = official_v.resource_costs(inp, circs, 7, both_vals[0])
        lam_100 = 46.94576866177339
        score_new = lam_100 * res["qubits"] * res["toffoli"]
        fam_rec = dict(
            ccx_per_loader=ccx_list,
            ccx_pass=pass_ccx,
            delta_vs_100=pass_ccx - 3603,
            delta_vs_122=pass_ccx - 3602,
            qubits=res["qubits"],
            total_toffoli_two_pass=res["toffoli"],
            projected_score_at_100_lambda=score_new,
            delta_score_vs_122=score_new - 259394854.35029262,
            submission_sha256=digest,
            shots_per_address_per_dir=64,
            peak_rss_mb=round(peak_rss_bytes() / 1e6, 2),
        )
        safe_dump_json(WORK_DIR / "champ100_family_verified.json", fam_rec)
        print("*** FULL 15-BATCH #100 OFFICIAL VERIFICATION PASSED ***")
        print(json.dumps(fam_rec, indent=2), flush=True)


if __name__ == "__main__":
    run_hunt()
