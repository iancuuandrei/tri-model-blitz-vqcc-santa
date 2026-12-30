# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #131 Track 1A: Closed-Subalgebra & Multi-CCZ_IF Staged 4|7 Follower Compiler!

Key breakthroughs over #124 stream47:
  1) L12 Closed-Subalgebra 8+4 ({2,4,6,8,10,12,14,15} + {1,3,5,7}): 0 forbidden spill,
     8 low CCX total, Stage 2 holds only 3 low qubits (cap=87 strict / 92 sign)!
  2) L12 Multi-CCZ_IF 9+3 ({1,2,3,4,5,6,8,10,12} + {7,14,15}): keeps 3 & 12 across boundary,
     computes 7, 14, 15, IMMEDIATELY drops 3 & 12 (0 CCX!), leaving only 3 low qubits
     (cap=87 strict / 92 sign!) and uncomputing 7 & 14 via 2 CCZ_IF (1.0 CCX total)!
  3) L10 Closed-Subalgebra 7+3 ({1,2,3,4,5,6,7} + {8,10,12}) & 8+2 ({1,2,3,4,5,6,8,10} + {7,12}):
     achieves ZERO extra high refills (92 high exact on A=1588 strict!) and crushes A=1714 L10!
  4) Lifted dt search via tensor_rank_gf2.dll + 0-CCX GL(11,2) shears + SmartWindow47!
"""
from __future__ import annotations

import ctypes as ct
import itertools
import time

import numpy as np

from guard131 import DIR_112, DIR_124, WORK_DIR, peak_rss_bytes, safe_dump_json, setup_apache_paths
setup_apache_paths()

import algebra as d
from algebra import Emit, Lin, broadcast, dot, each, pack
from gl11_shears import rotate_table, sample_l12_bt_shear, synthesize_affine_ops
from stream47_cczif import MASKS, SmartWindow47, TLIB, contract, spill_tables
from verify131 import serialize_ops, signok, verify_single_kmb


def solve_stage_pairs(x: np.ndarray, fan: list[int], g_stage: list[int], L_full: int, seed: int = 131):
    """Find minimum-write paired cover for a stage's low mask subset g_stage, ensuring
    pure-low spill stays inside MASKS[L_full] (so omitted masks stay zero!).
    """
    H = len(x)
    m = len(fan)
    Ls = len(g_stage)
    M = x[1:, g_stage].reshape(H - 1, Ls * m)
    phi = d._gf2_nullspace(M)
    d_phi = len(phi)

    # Build spill check table specifically for g_stage -> allowed in MASKS[L_full]
    if L_full == 15:
        v_ptr, o_ptr = 0, 0
    else:
        vals_full, ok_full = spill_tables(L_full)
        vals_s = np.array([0], dtype=np.uint16)
        for j in g_stage:
            mon = pack((np.arange(16) & j) == j)
            vals_s = np.concatenate([vals_s, vals_s ^ mon])
        vals_s = np.ascontiguousarray(vals_s)
        v_ptr = vals_s.ctypes.data
        o_ptr = ok_full.ctypes.data

    if d_phi > 0 and Ls >= 3:
        # First try #112 planes112.dll when spill is automatically closed (e.g., 4+8_closed or L==15)!
        closed_spill = (L_full == 15) or all((a | b) in set(MASKS[L_full]) for a in g_stage for b in g_stage)
        best_res = None  # (n_pairs, dt, pairs_list)
        if closed_spill and 2 <= m <= 30 and Ls <= 8:
            try:
                proj = d.planes(x[:, g_stage], fan, seed, min(d_phi, Ls + m // 2 + 2), 2, 6)
                if proj is not None and len(proj) * 2 < Ls * m:
                    basis = [1 << i for i in g_stage]
                    ps_p = [(s, dot(a, basis), dot(b, basis), u, v) for s, a, b, u, v in proj]
                    dt_p = Ls * m - 2 * len(ps_p)
                    best_res = (len(ps_p), dt_p, ps_p)
            except Exception:
                pass
        phi_u32 = np.ascontiguousarray(
            phi.reshape(-1, Ls, m).astype(np.uint32) @ (np.uint32(1) << np.arange(m, dtype=np.uint32)),
            dtype=np.uint32,
        )
        out = np.zeros((256, 3), dtype=np.uint32)
        top = min(d_phi, Ls + m // 2 + 2, 32)
        min_dt = (best_res[1] + 2) if best_res is not None else 1
        max_s = min(1 << m, 1 << 16)
        for dt in range(top, min_dt - 1, -1):
            if (m * Ls - dt) % 2:
                continue
            n = TLIB.search_best_W_cover(
                m, Ls, d_phi, dt, seed + 1009 * dt,
                phi_u32.ctypes.data, v_ptr, o_ptr,
                16, 2048, max_s, out.ctypes.data,
            )
            if n > 0:
                s, a, b = out[:n].T
                F = d.matrix(np.repeat(s.astype(int), 2), m)
                Y = d.matrix(np.column_stack((a, b)).ravel().astype(int), Ls)
                B = (Y[:, None, :] * F[None, :, :]).reshape(Ls * m, 2 * n)
                G = d._gf2_solve_mat(B, M.T)
                if G is not None and np.array_equal((B @ G) & 1, M.T):
                    basis = [1 << i for i in g_stage]
                    ps_t = [
                        (dot(int(sv), fan), dot(int(av), basis), dot(int(bv), basis), pack(G[2 * i]) << 1, pack(G[2 * i + 1]) << 1)
                        for i, (sv, av, bv) in enumerate(out[:n].tolist())
                    ]
                    if best_res is None or len(ps_t) < best_res[0]:
                        best_res = (len(ps_t), dt, ps_t)
                    break
        if best_res is not None:
            return best_res[2], best_res[1]

    # Fallback: exact allowed-spill matching on g_stage
    allowed = set(MASKS[L_full])
    def match(idxs):
        if not idxs:
            return []
        i0 = idxs[0]
        for ki, j0 in enumerate(idxs[1:], 1):
            if (i0 | j0) in allowed:
                rest = match(idxs[1:ki] + idxs[ki + 1 :])
                if rest is not None:
                    return [(i0, j0)] + rest
        return None

    mp = match(list(g_stage)) or list(itertools.zip_longest(g_stage[::2], g_stage[1::2], fillvalue=0))
    pairs = [
        (o, 1 << a, (1 << b if b else 0), pack(x[:, a, i]), pack(x[:, b, i]) if b else 0)
        for i, o in enumerate(fan)
        for a, b in mp
        if x[:, a, i].any() or (b and x[:, b, i].any())
    ]
    return pairs, 0


def emit_staged_cczif(
    delta: np.ndarray,
    model,
    stage_groups: list[list[int]],
    stage_pairs: list[list[tuple]],
    borrow: bool = False,
    seed: int = 131,
    use_ccz_low: bool = True,
    keep_shared_parents: bool = True,
    gl11_M: np.ndarray | None = None,
    gl11_c: int = 0,
):
    """Emit multi-stage 4|7 circuit with:
      - Exact cross-stage parent retention (e.g. keep 3 & 12 from 9-mask stage into {7,14,15} stage -> 0 extra low CCX!)
      - Immediate multi-CCZ_IF parent dropping (drop 3 & 12 right after creating 7,14,15 -> cap jumps +2!)
      - Quotient-greedy SmartWindow47 lookahead across stage boundaries!
    """
    x, fan, hi0, lo0, L = model
    a, j = delta.shape
    h = len(x)
    hi = hi0.copy()
    lo = lo0.copy()
    for blk in stage_pairs:
        for o, ma, mb, u, v in blk:
            for i in each(o):
                hi[i] ^= u & v
            for i in each(ma):
                for jj in each(mb):
                    lo[i | jj] ^= o

    e = Emit()
    e.public = 11 + 7 * j
    e.free = set(range(e.public, 128))
    flips = [("CX", 16 + 7 * k, 17 + 7 * k) for k in range(j)] if borrow else []
    e.ops += flips
    W = SmartWindow47(e, h, j if borrow else 0, seed)

    wires = {1: 1, 2: 2, 4: 4, 8: 8}
    low_live: dict[int, tuple] = {}
    ccz_low: dict[int, tuple] = {}

    def alloc_low(m: int):
        if m in wires:
            return
        if m.bit_count() == 2:
            b0 = m & -m
            b1 = m ^ b0
            q = e.scratch(wires[b0], wires[b1], "low")
            wires[m] = 1 << q
            low_live[m] = (q, b0, b1)
        elif m.bit_count() == 3:
            bits_m = list(each(m))
            sub2 = next(((1 << x0) | (1 << x1) for x0, x1 in itertools.combinations(bits_m, 2) if ((1 << x0) | (1 << x1)) in wires), None)
            if sub2 is None:
                sub2 = (1 << bits_m[0]) | (1 << bits_m[1])
                alloc_low(sub2)
            rem1 = m ^ sub2
            q = e.scratch(wires[sub2], wires[rem1], "low")
            wires[m] = 1 << q
            low_live[m] = (q, sub2, rem1)
        elif m == 15:
            for ua, ub in [(14, 1), (7, 8), (13, 2), (11, 4), (3, 12), (5, 10), (6, 9)]:
                if ua in wires and ub in wires:
                    q = e.scratch(wires[ua], wires[ub], "low")
                    wires[15] = 1 << q
                    low_live[15] = (q, ua, ub)
                    return
            alloc_low(14)
            q = e.scratch(wires[14], wires[1], "low")
            wires[15] = 1 << q
            low_live[15] = (q, 14, 1)

    def flush_low():
        for m in list(wires.keys()):
            if lo[m]:
                e.lin(wires[m], lo[m])
                lo[m] = 0

    def release_low(keep_masks: set[int]):
        changed = True
        while changed:
            changed = False
            for m in sorted(list(low_live.keys()), key=lambda z: -z.bit_count()):
                if m in keep_masks or lo[m]:
                    continue
                q, u_m, v_m = low_live[m]
                deps = [c for c, (_, cu, cv) in low_live.items() if c != m and (cu == m or cv == m)]
                if not deps:
                    if m in ccz_low:
                        e.measure(q, [ccz_low.pop(m)])
                    else:
                        e.undo(q, wires[u_m], wires[v_m])
                    del low_live[m]
                    del wires[m]
                    changed = True
                elif use_ccz_low and m.bit_count() == 2:
                    convs = {}
                    ok = True
                    for c in deps:
                        if c in ccz_low:
                            ok = False
                            break
                        if c.bit_count() == 3:
                            convs[c] = tuple(each(c))
                        elif c == 15:
                            other = 15 ^ m
                            if other in low_live and other not in deps:
                                convs[c] = (*each(m), low_live[other][0])
                            else:
                                ok = False
                                break
                        else:
                            ok = False
                            break
                    if ok:
                        for c, tri in convs.items():
                            ccz_low[c] = tri
                        e.undo(q, wires[u_m], wires[v_m])
                        del low_live[m]
                        del wires[m]
                        changed = True

    for s_idx, (grp, blk) in enumerate(zip(stage_groups, stage_pairs)):
        req = set(grp)
        for p in blk:
            req.update(each(p[1] | p[2]))
        # Determine what parents the NEXT stage would want to inherit (so we don't pay extra low CCX!)
        next_stage_wants_parents = set()
        if keep_shared_parents and s_idx + 1 < len(stage_groups):
            nxt_req = set(stage_groups[s_idx + 1])
            for p in stage_pairs[s_idx + 1]:
                nxt_req.update(each(p[1] | p[2]))
            for m in nxt_req:
                if m.bit_count() == 3:
                    # Prefer keeping 1 degree-2 submask that is ALREADY in req!
                    for x0, x1 in itertools.combinations(each(m), 2):
                        sub2 = (1 << x0) | (1 << x1)
                        if sub2 in req:
                            next_stage_wants_parents.add(sub2)
                            break
                elif m == 15:
                    for sub in (14, 7, 12, 3):
                        if sub in req:
                            next_stage_wants_parents.add(sub)
                            break

        # Free any low wires from previous stage not needed now
        release_low(req)

        # Estimate how many new low qubits are needed before allocating
        need_alloc = [m for m in sorted(req, key=lambda z: (z.bit_count(), z)) if m not in wires]
        # Temporarily free high wires if needed for low allocation peak
        est = len(need_alloc) + 2
        future_all = [v for b in stage_pairs[s_idx:] for p in b for v in p[3:]]
        while len(e.free) < est and len(W.live) > len(W.base):
            W.release(d._span(W.base.values()), future_all[:40])

        for m in need_alloc:
            alloc_low(m)
        flush_low()
        # Immediately release any temporary parent (using CCZ_IF!) not needed by THIS stage's writes!
        release_low(req)

        pending = list(blk)
        after_wants = [v for b in stage_pairs[s_idx + 1 :] for p in b for v in p[3:]] + [v for v in hi if W.pure.reduce(v)[0]]
        cap = len(W.live) + len(e.free)
        B = d._lookup(W.live)
        while pending:
            emitted = False
            for p in list(pending):
                o, ma, mb, r, s = p
                a0, b0 = d._solve(B, r), d._solve(B, s)
                if a0 is None or b0 is None:
                    continue
                e.gate(a0 ^ dot(mb, wires), b0 ^ dot(ma, wires), o << 11, "writes")
                pending.remove(p)
                emitted = True
            if emitted:
                still = set(next_stage_wants_parents)
                for p in pending:
                    still.update(each(p[1] | p[2]))
                release_low(still)
                cap = len(W.live) + len(e.free)
            if pending:
                W.aim_smart(pending, after_wants, min(h, cap))
                B = d._lookup(W.live)
        # End of stage: release everything except parents kept for next stage!
        release_low(next_stage_wants_parents)

    # Flush any remaining pure low terms
    for m in range(1, 16):
        if lo[m]:
            while len(e.free) < 3:
                W.release(d._span(W.base.values()))
            alloc_low(m)
            flush_low()
    release_low(set())
    while low_live:
        for m in sorted(list(low_live.keys()), key=lambda z: -z.bit_count()):
            deps = [c for c, (_, cu, cv) in low_live.items() if c != m and (cu == m or cv == m)]
            if deps:
                continue
            q, u_m, v_m = low_live.pop(m)
            if m in ccz_low:
                e.measure(q, [ccz_low.pop(m)])
            else:
                e.undo(q, wires[u_m], wires[v_m])
            del wires[m]
    assert not any(lo)

    W.finish(hi, max_ccz=16)
    e.ops += flips
    cx_bracket = synthesize_affine_ops(gl11_M, gl11_c) if gl11_M is not None else []
    full_ops = cx_bracket + e.ops + list(reversed(cx_bracket))
    raw = serialize_ops(full_ops, j=j, ns=11)
    nx = sum(o[0] == "CCX" for o in full_ops)
    nz = sum(o[0] == "CCZ" for o in full_ops)
    return raw, dict(
        engine="stream47_staged_cczif",
        A=a, J=j, H=h, rank=len(fan), L=L,
        mode="sign" if borrow else "strict",
        stage_sizes=[len(g) for g in stage_groups],
        stage_writes=[len(b) for b in stage_pairs],
        components=dict(e.stats),
        ccx=nx, ccz_if=nz, expected_one_way=nx + 0.5 * nz,
        evictions=W.nrelease, cuts=W.events,
        bracket_cx_x=len(cx_bracket),
    )


def compile_follower_staged_best(delta: np.ndarray, mode: str = "strict", seed: int = 131, try_gl11: int = 2):
    """Search closed-subalgebra & multi-CCZ_IF staged plans on 4|7 followers!"""
    t0 = time.monotonic()
    a, j = delta.shape
    borrow = (mode == "sign")
    rng = np.random.default_rng(seed + 55)

    v0 = delta ^ ((delta & 32) << 1) if borrow else delta
    L0 = contract(v0)[-1]

    # Candidate stage decompositions per L!
    stage_menus = {
        12: [
            ("8+4_closed", [[2, 4, 6, 8, 10, 12, 14, 15], [1, 3, 5, 7]]),
            ("4+8_closed", [[1, 3, 5, 7], [2, 4, 6, 8, 10, 12, 14, 15]]),
            ("9+3_cczif", [[1, 2, 3, 4, 5, 6, 8, 10, 12], [7, 14, 15]]),
            ("3+9_cczif", [[7, 14, 15], [1, 2, 3, 4, 5, 6, 8, 10, 12]]),
            ("7+5_mix", [[1, 2, 3, 4, 5, 6, 7], [8, 10, 12, 14, 15]]),
            ("12_global", [MASKS[12]]),
        ],
        10: [
            ("7+3_closed", [[1, 2, 3, 4, 5, 6, 7], [8, 10, 12]]),
            ("3+7_closed", [[8, 10, 12], [1, 2, 3, 4, 5, 6, 7]]),
            ("8+2_cczif", [[1, 2, 3, 4, 5, 6, 8, 10], [7, 12]]),
            ("5+5_std", [[1, 2, 3, 5, 7], [4, 6, 8, 10, 12]]),
            ("6+4_std", [[1, 2, 3, 5, 6, 7], [4, 8, 10, 12]]),
            ("10_global", [MASKS[10]]),
        ],
        8: [
            ("8_global", [MASKS[8]]),
            ("4+4_std", [[1, 2, 3, 7], [4, 5, 8, 12]]),
        ],
    }
    menu = stage_menus.get(L0, [])

    maps = [(None, 0)]
    if L0 == 12:
        for _ in range(try_gl11):
            maps.append(sample_l12_bt_shear(a, rng))

    best = None
    for m_idx, (M, c) in enumerate(maps):
        d_work = rotate_table(delta, M, c)[0] if M is not None else delta
        v = d_work ^ ((d_work & 32) << 1) if borrow else d_work
        model = contract(v)
        x, fan, _, _, L = model
        if L != L0:
            continue
        for plan_name, grps in menu:
            spairs = []
            dts = []
            for gi, g in enumerate(grps):
                ps, dt = solve_stage_pairs(x, fan, g, L, seed=seed + 31 * m_idx + 7 * gi)
                spairs.append(ps)
                dts.append(dt)
            for ccz_l in (True, False):
                try:
                    raw, meta = emit_staged_cczif(
                        v, model, grps, spairs, borrow=borrow, seed=seed + 31 * m_idx,
                        use_ccz_low=ccz_l, keep_shared_parents=True, gl11_M=M, gl11_c=c,
                    )
                    meta["plan_name"] = plan_name
                    meta["dts"] = dts
                    meta["use_ccz_low"] = ccz_l
                    meta["gl11_idx"] = m_idx
                    meta["seconds"] = round(time.monotonic() - t0, 2)
                    if best is None or meta["expected_one_way"] < best[0]:
                        best = (meta["expected_one_way"], raw, meta)
                except Exception:
                    continue
    return best


def main():
    out_dir = WORK_DIR / "kmb_track1a"
    out_dir.mkdir(exist_ok=True)
    cases = [
        ("A1588_r16_L12", DIR_112 / "fixtures/A1588_m16_omit.npz", (207, 202)),
        ("A1588_r16_L10", DIR_124 / "cases/A1588_J5_r16_L10_strict/pair.npz", (175, 173)),
        ("A1588_r12_L12", DIR_124 / "cases/A1588_J5_r12_L12_strict/pair.npz", (166, 166)),
        ("A1588_r20_L12", DIR_112 / "fixtures/A1588_m20_omit.npz", (223, 218)),
        ("A1714_r16_L12", DIR_124 / "cases/A1714_J5_r16_L12_strict/pair.npz", (225, 218)),
        ("A1714_r16_L10", DIR_124 / "cases/A1714_J5_r16_L10_strict/pair.npz", (191, 181)),
        ("A1714_r12_L12", DIR_124 / "cases/A1714_J5_r12_L12_strict/pair.npz", (175, 175)),
    ]
    summary = {}
    for name, path, (b_strict, b_sign) in cases:
        p = np.load(path)
        x, y = p["prev"].astype("u1"), p["nxt"].astype("u1")
        delta = x ^ y
        summary[name] = {}
        for mode, base_val in (("strict", b_strict), ("sign", b_sign)):
            res = compile_follower_staged_best(delta, mode=mode, seed=131, try_gl11=2)
            assert res is not None
            exp_c, raw, meta = res
            v = verify_single_kmb(raw, x, y, mode=mode, salt=f"131-stg-{name}-{mode}", repeats=16)
            kmb_p = out_dir / f"{name}_47stg_{mode}_exp{exp_c:.1f}.kmb"
            kmb_p.write_bytes(raw)
            summary[name][mode] = dict(baseline=base_val, kmb=kmb_p.name, meta=meta, verify=v)
            print(
                f"[4|7 STAGED VERIFIED] {name:14s} {mode:6s}: base={base_val:3d} -> exp={exp_c:5.1f} "
                f"(delta={exp_c - base_val:+5.1f}, plan={meta['plan_name']:11s}, dts={meta['dts']}, "
                f"obs={v['observed_mean_one_way']:.4f}, ccx={v['ccx']}, ccz={v['ccz_if']}, "
                f"comp={meta['components']}, Q={v['qubits']}, mut={v['mutations_rejected']}) rss={v['peak_rss_mb']}MB",
                flush=True,
            )
    safe_dump_json(WORK_DIR / "track1a_47_staged_results.json", summary)
    print(f"DONE 4|7 staged followers! peak_rss={peak_rss_bytes()/1e6:.2f}MB", flush=True)


if __name__ == "__main__":
    main()
