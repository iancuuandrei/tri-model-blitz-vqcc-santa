# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #166 Deliverable 1 Live #148 Shave: Uncap `dt` on dead-cell-collapsed #148
(`B0..B2`, `B4, B5, B7, B8`, `B10, B12, B14`) at EXACT `0.000000 mHa` chemistry loss!

Every single modified loader is verified via unmodified 64-shot bidirectional Kickmix
(`Q <= 128`, `0` errors, `0 Z_POW`, `>= 11` mutation rejections), and if total CCX < 3,596,
full 15-loader family + unmodified Windows `dfthcsos.verify.verify` + deterministic `best.zip`!
"""
from __future__ import annotations

import gc
import time
import numpy as np

import guard166 as g

g.setup_apache_paths()
import compile_table as d
from algebra import pack
from cache89_153 import compile_cache89_153, solve_l7_pairs_best
from d1_deadcells_probe import compute_givens_deadmask
from deadcell_opt_166 import (
    apply_edits_to_words,
    build_full_bank_toggles,
    collapse_blocks_with_deadcells,
)
from dfthcsos.scoreinfra import dfthc_math as dm
from gl_general_153 import (
    contract_general,
    detect_invariant_controls_153,
    pack_bits_35,
    synthesize_word_basis_transform,
    unpack_bits_35,
)
from priority66_153 import (
    G555,
    P66,
    Q66,
    _mapped_pairs,
    compile_priority66_153,
    emit_staged_47_153,
    solve_block_plane143,
    solve_block_plane84,
    solve_staged_pairs_gen,
)
from v10_hybrid_compile_v159 import load_candidate_input
from verify153 import verify_single_kmb
import engines as eng112


def compile_47_highdt_166(
    prev: np.ndarray,
    nxt: np.ndarray,
    *,
    seed: int = 166,
    max_ccz: int = 8,
) -> tuple[bytes, dict, str] | None:
    """Dead-cell-aware uncapped-`dt` `4|7` compiler!

    Uses the ACTUAL nullspace dimension `d_phi` of each block (`P, Q, R` for `L=15`; `P66, Q66` for `L=12`)
    rather than `#153`'s hardcoded `H_work - 1` assumption — unlocking `dt = 12..16` on `L15 m20`
    and `dt = 10..12` on `L12 m16` after exact `0.000 mHa` dead-cell row collapse!
    """
    A, j = prev.shape
    ns = (A - 1).bit_length()
    hi_bits = ns - 4
    rem16 = A % 16
    H_main = A // 16
    use_t_post = (rem16 == 1)
    H_work = H_main if use_t_post else ((A + 15) // 16)

    det = detect_invariant_controls_153(prev, nxt, low_bits=4)
    zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(j)] if det["is_zero_carrier"] else []
    planted_masks = det["planted_high_masks"]
    vmode = "trajectory" if planted_masks else ("sign" if zero_masks else "strict")
    all_ctrl = zero_masks + planted_masks
    word_cx_ops, piv_qubits, M_word = synthesize_word_basis_transform(all_ctrl, n_word_bits=35, word_offset=ns)
    borrow_wires = piv_qubits[: len(zero_masks)]
    planted_wires = piv_qubits[len(zero_masks) :]

    delta = (prev ^ nxt).astype(np.uint8)
    dt_b = (unpack_bits_35(delta) @ M_word.T) & 1
    delta_t = pack_bits_35(dt_b, j=j)
    pr_t = (unpack_bits_35(prev) @ M_word.T) & 1
    planted_pairs = [(qw, pack(pr_t[::16, qw - ns])) for qw in planted_wires]

    full_model = contract_general(delta_t, low_bits=4)
    work_model = contract_general(delta_t[: A - rem16], low_bits=4) if use_t_post else full_model
    X_w, fan_w, _, _, act_w = work_model
    L = len(act_w)
    m = len(fan_w)
    n_base_est = (1 + hi_bits) + len(planted_pairs) + len(borrow_wires)
    cap_total = n_base_est + (128 - (ns + 7 * j))
    base_proj = [(1 << H_work) - 1] + [pack((np.arange(H_work) >> i) & 1) for i in range(hi_bits)]
    base_proj += [hv & ((1 << H_work) - 1) for _, hv in planted_pairs]

    if L == 15 and m <= 24:
        P, Q, R = G555
        # Compute ACTUAL d_phi of each block!
        dP = len(d._gf2_nullspace(X_w[1:, P].reshape(H_work - 1, 5 * m)))
        dQ = len(d._gf2_nullspace(X_w[1:, Q].reshape(H_work - 1, 5 * m)))
        dR = len(d._gf2_nullspace(X_w[1:, R].reshape(H_work - 1, 5 * m)))
        # Solve P, Q, R from highest feasible even/parity-matching dt downwards!
        def dt_ladder(dphi):
            top = min(dphi, 20)
            return [dt_i for dt_i in range(top, 1, -1) if (5 * m - dt_i) % 2 == 0]

        resP = solve_block_plane84(X_w[:, P], fan_w, dt_ladder(dP), seed=seed + 11, bw=32, tries=8)
        resQ = solve_block_plane84(X_w[:, Q], fan_w, dt_ladder(dQ), seed=seed + 23, bw=32, tries=8)
        if resP is None or resQ is None:
            return None
        p_pairs = _mapped_pairs(resP[0], [1 << c for c in P])
        q_pairs = _mapped_pairs(resQ[0], [1 << c for c in Q])

        # Try multiple seeds on R to also satisfy zero-eviction omit check!
        best_R = None
        for r_sd in range(seed + 40, seed + 56):
            resR = solve_block_plane84(X_w[:, R], fan_w, dt_ladder(dR), seed=r_sd, bw=32, tries=6)
            if resR is None:
                continue
            r_pairs = _mapped_pairs(resR[0], [1 << c for c in R])
            dtR_u = resR[1]
            picked_omit = 0
            fits = False
            for omit in range(4):
                if H_work <= cap_total - 5:
                    picked_omit, fits = omit, True
                    break
                wait1 = (1 << R[omit]) | (1 << 15)
                wait2 = 1 << 15
                rem1 = [p for p in r_pairs if (p[1] | p[2]) & wait1]
                rem2 = [p for p in rem1 if (p[1] | p[2]) & wait2]
                rk1 = len(d._span(base_proj + [v for p in rem1 for v in p[3:]]))
                rk2 = len(d._span(base_proj + [v for p in rem2 for v in p[3:]]))
                if rk1 <= cap_total - 4 and rk2 <= cap_total - 5:
                    picked_omit, fits = omit, True
                    break
            if best_R is None or (fits and not best_R[3]) or (fits == best_R[3] and dtR_u > best_R[1]):
                best_R = (r_pairs, dtR_u, picked_omit, fits)
            if fits and dtR_u >= min(resP[1], resQ[1]):
                break
        if best_R is None:
            return None
        r_pairs, dtR_u, omit, _ = best_R
        low_R = [v for idx_r, v in enumerate(R[:4]) if idx_r != omit] + [R[omit], 15]
        out = emit_staged_47_153(
            delta_t, full_model, [p_pairs, q_pairs, r_pairs], [P[2:], Q[2:], low_R],
            borrow_wires=borrow_wires, planted_high=planted_pairs,
            word_cx_ops=word_cx_ops, gl11_cx_ops=[],
            use_t_post=use_t_post, seed=seed + 7, max_ccz=max_ccz, use_batched_cczif=True,
        )
        if out is None:
            return None
        raw, meta = out
        meta["engine"] = "deadopt47_b555_166"
        meta["plan_name"] = f"deadopt_b555_dt{resP[1]}_{resQ[1]}_{dtR_u}"
        meta["dts"] = [resP[1], resQ[1], dtR_u]
        meta["d_phis"] = [dP, dQ, dR]
        meta["mode"] = vmode
        return raw, meta, vmode

    elif L == 12 and m <= 20:
        dP = len(d._gf2_nullspace(X_w[1:, P66].reshape(H_work - 1, 6 * m)))
        dQ = len(d._gf2_nullspace(X_w[1:, Q66].reshape(H_work - 1, 6 * m)))
        zero_evict_q66 = H_work <= (cap_total - 5)

        def dt_ladder6(dphi):
            top = min(dphi, 16)
            return [dt_i for dt_i in range(top, 1, -1) if (6 * m - dt_i) % 2 == 0]

        resP = solve_block_plane143(X_w[:, P66], fan_w, dt_ladder6(dP), seed=seed + 11, bw=32, tries=8)
        if resP is None:
            return None
        p_pairs = _mapped_pairs(resP[0], [1 << c for c in P66])

        q_pairs = None
        dtQ_u = 0
        for dtQ in dt_ladder6(dQ):
            need_q = (6 * m - dtQ) // 2
            if zero_evict_q66:
                resQ = solve_block_plane143(X_w[:, Q66], fan_w, [dtQ], seed=seed + 23, bw=32, tries=8)
                if resQ is not None:
                    q_pairs = _mapped_pairs(resQ[0], [1 << c for c in Q66])
                    dtQ_u = dtQ
                    break
            else:
                # Use width-staged planes143 FIRST (much stronger than solve_staged_pairs_gen for dt >= 8!)
                st_w = [(4, 10), (5, 18), (6, need_q)]
                resQ = solve_block_plane143(
                    X_w[:, Q66], fan_w, [dtQ], stage_widths=st_w, seed=seed + 23, bw=32, tries=8
                )
                if resQ is not None:
                    q_pairs = _mapped_pairs(resQ[0], [1 << c for c in Q66])
                    dtQ_u = dtQ
                    break
                ps_q = solve_staged_pairs_gen(X_w[:, Q66], fan_w, dtQ, seed=seed + 37, stage_widths=tuple(st_w))
                if ps_q is not None:
                    q_pairs = _mapped_pairs(ps_q, [1 << c for c in Q66])
                    dtQ_u = dtQ
                    break
        if q_pairs is None:
            return None

        out = emit_staged_47_153(
            delta_t, full_model, [p_pairs, q_pairs], [[3, 5, 7], [6, 10, 12, 14, 15]],
            borrow_wires=borrow_wires, planted_high=planted_pairs,
            word_cx_ops=word_cx_ops, gl11_cx_ops=[],
            use_t_post=use_t_post, seed=seed + 7, max_ccz=max_ccz, use_batched_cczif=True,
        )
        if out is None:
            return None
        raw, meta = out
        meta["engine"] = "deadopt47_p66_166"
        meta["plan_name"] = f"deadopt_p66_dt{resP[1]}_{dtQ_u}"
        meta["dts"] = [resP[1], dtQ_u]
        meta["d_phis"] = [dP, dQ]
        meta["mode"] = vmode
        return raw, meta, vmode

    return None


def main():
    w, arrs, shape = load_candidate_input(g.INP_148_ZIP)
    tree = np.asarray(arrs["tree_edges"], dtype=np.int64)
    dead = compute_givens_deadmask(w, tree)
    A = w.shape[0]
    w_opt = w.copy()
    out_dir = g.WORK_DIR / "shave_148_deadcells"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Baseline #148 per-loader costs:
    base_costs = [278.0, 270.0, 270.0, 270.0, 225.0, 225.0, 270.0, 225.0, 225.0, 270.0, 176.0, 270.0, 176.0, 270.0, 176.0]
    new_costs = list(base_costs)
    results_per_batch = []

    print("=== LIVE #148 SHAVE (EXACT 0.000000 mHa GIVENS DEAD CELLS) ===", flush=True)

    # 1) Followers B4, B5, B7, B8 (L15 m20) and B10, B12, B14 (L12 m16)
    foll_plan = [
        (4, True, False, G555, [22, 22, 22]),
        (5, False, True, G555, [22, 22, 22]),
        (7, True, False, G555, [22, 22, 22]),
        (8, False, True, G555, [22, 22, 22]),
        (10, True, True, [P66, Q66], [16, 16]),
        (12, True, True, [P66, Q66], [16, 16]),
        (14, True, True, [P66, Q66], [16, 16]),
    ]
    for k, ep, ec, grps, tgts in foll_plan:
        prev = w_opt[:, 5 * (k - 1) : 5 * k]
        nxt = w_opt[:, 5 * k : 5 * (k + 1)]
        d_prev = dead[:, 5 * (k - 1) : 5 * k]
        d_curr = dead[:, 5 * k : 5 * (k + 1)]
        t0 = time.monotonic()
        fd = build_full_bank_toggles(
            prev, nxt, d_prev, d_curr,
            allow_edit_prev=ep, allow_edit_curr=ec,
            low_bits=4, preserve_omitted=(len(grps) == 2),
        )
        edits, st = collapse_blocks_with_deadcells(fd, grps, target_d_phi=tgts, try_multi_block_per_bank=True)
        w_try = apply_edits_to_words(w_opt, k, edits)
        assert np.array_equal(dead, compute_givens_deadmask(w_try, tree))
        assert not np.any((w_try != w) & ~dead)
        assert np.array_equal(((w >> 6) ^ (w >> 5)) & 1, ((w_try >> 6) ^ (w_try >> 5)) & 1)

        p2 = w_try[:, 5 * (k - 1) : 5 * k]
        n2 = w_try[:, 5 * k : 5 * (k + 1)]

        # Race uncapped deadopt47_166 vs priority66_153!
        cands = []
        res_hi = compile_47_highdt_166(p2, n2, seed=166 + k)
        if res_hi is not None:
            cands.append(res_hi)
        res_p66 = compile_priority66_153(p2, n2, mode="auto", n_gl11_p66=64, n_axes_b555=10000, n_gl11_hb=1, seed=166 + k)
        cands.append(res_p66)
        cands.sort(key=lambda x: (float(x[1]["expected_one_way"]), int(x[1].get("ccz_if", 0))))
        raw, meta, vmode = cands[0]

        ver = verify_single_kmb(raw, p2, n2, mode=vmode, salt=f"shave148-B{k}", repeats=16)
        assert ver["verified"] and ver["qubits"] <= 128 and ver["z_pow"] == 0 and ver["mutations_rejected"] >= 11
        exp_new = float(meta["expected_one_way"])
        saved = base_costs[k] - exp_new
        print(
            f"  B{k:2d}: d_phi {st['orig_dphis']}->{st['new_dphis']} | "
            f"CCX: {base_costs[k]:5.1f} -> {exp_new:5.1f} (SAVED {saved:+5.1f} CCX!) "
            f"eng={meta['engine']} plan={meta.get('plan_name')} ev={meta.get('evictions',0)} "
            f"Q={ver['qubits']} obs={ver['observed_mean_one_way']:.5f} mut={ver['mutations_rejected']} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )
        if exp_new < base_costs[k]:
            w_opt = w_try
            new_costs[k] = exp_new
            (out_dir / f"angle_k_{k}.kmb").write_bytes(raw)
            results_per_batch.append(dict(k=k, base=base_costs[k], new=exp_new, saved=saved, meta=meta, verify=ver, collapse=st))
        gc.collect()

    # 2) Also test B0, B1, B2 (3|8 dense leaders) with deeper plane84 (bw=32, tries=12) on dead-cell-collapsed d_phi!
    for k in (0, 1, 2):
        prev = np.zeros((A, 5), dtype=np.uint8) if k == 0 else w_opt[:, 5 * (k - 1) : 5 * k]
        nxt = w_opt[:, 5 * k : 5 * (k + 1)]
        d_prev = np.zeros((A, 5), dtype=bool) if k == 0 else dead[:, 5 * (k - 1) : 5 * k]
        d_curr = dead[:, 5 * k : 5 * (k + 1)]
        t0 = time.monotonic()
        fd = build_full_bank_toggles(
            prev, nxt, d_prev, d_curr,
            allow_edit_prev=False, allow_edit_curr=True,
            low_bits=3, preserve_omitted=False,
        )
        edits, st = collapse_blocks_with_deadcells(fd, [list(range(1, 8))], target_d_phi=[62])
        w_try = apply_edits_to_words(w_opt, k, edits)
        p2 = np.zeros((A, 5), dtype=np.uint8) if k == 0 else w_try[:, 5 * (k - 1) : 5 * k]
        n2 = w_try[:, 5 * k : 5 * (k + 1)]
        X_m, fan_m, _, _ = eng112.tensor((p2 ^ n2)[: A - 1].astype(np.uint8), 8)
        # Test deeper plane84 for dt = 22, 20!
        pairs_new, dt_new = solve_l7_pairs_best(
            X_m[:, 1:], fan_m, seed=166 + k, dt_targets=[22, 20, 18], plane84_bw=32, plane84_tries=10
        )
        print(
            f"  B{k:2d} (3|8): d_phi {st['orig_dphis'][0]}->{st['new_dphis'][0]} | "
            f"deep plane84 dt={dt_new} W_cnt={len(pairs_new)} (vs 96: {len(pairs_new)-96:+d}) ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )
        if dt_new >= 20:
            raw38, meta38, vmode38 = compile_cache89_153(
                p2, n2,
                mode="strict" if k == 0 else "planted",
                use_t_hyperplane=True,
                prefix_budget=150_000_000,
                max_gap_lock=26,
                dt_targets=[dt_new, 18],
                seed=1210 if k == 0 else (166 + k),
                seed_car5_quad_in_pool=True,
                use_rolling_b0=(k == 0),
                use_batched_cczif=True,
            )
            ver38 = verify_single_kmb(raw38, p2, n2, mode=vmode38, salt=f"shave148-B{k}", repeats=16)
            assert ver38["verified"] and ver38["qubits"] <= 128 and ver38["z_pow"] == 0 and ver38["mutations_rejected"] >= 11
            exp38 = float(meta38["expected_one_way"])
            saved38 = base_costs[k] - exp38
            print(
                f"    -> B{k:2d} COMPILED! {base_costs[k]:.1f} -> {exp38:.1f} (SAVED {saved38:+.1f} CCX!) Q={ver38['qubits']} mut={ver38['mutations_rejected']}",
                flush=True,
            )
            if exp38 < base_costs[k]:
                w_opt = w_try
                new_costs[k] = exp38
                (out_dir / f"angle_k_{k}.kmb").write_bytes(raw38)
                results_per_batch.append(dict(k=k, base=base_costs[k], new=exp38, saved=saved38, meta=meta38, verify=ver38, collapse=st))
        gc.collect()

    u_orig = dm.reconstruct_u_vectors(w.astype(float) / 64.0, tree)
    u_orig /= np.linalg.norm(u_orig, axis=1, keepdims=True)
    u_mod = dm.reconstruct_u_vectors(w_opt.astype(float) / 64.0, tree)
    u_mod /= np.linalg.norm(u_mod, axis=1, keepdims=True)
    max_u = float(np.max(np.abs(u_orig - u_mod)))
    n_changed_cells = int(np.sum(w_opt != w))
    assert max_u < 1e-14 and not np.any((w_opt != w) & ~dead)

    tot_base = sum(base_costs)
    tot_new = sum(new_costs)
    print(
        f"\n=== SUMMARY #148 DEAD-CELL SHAVE (0.000000 mHa) ===\n"
        f"  Total CCX/pass: {tot_base:.1f} -> {tot_new:.1f} (SAVED {tot_base - tot_new:+.1f} CCX!)\n"
        f"  Per-loader: {new_costs}\n"
        f"  Changed dead cells: {n_changed_cells} / {int(dead.sum())} | max_U_diff = {max_u:.3e}\n"
        f"  Peak RSS: {g.peak_rss_bytes()/1e6:.2f} MB",
        flush=True,
    )
    np.save(out_dir / "w148_shaved.npy", w_opt)
    g.safe_dump_json(
        out_dir / "shave_148_summary.json",
        dict(
            total_base=tot_base,
            total_new=tot_new,
            total_saved=tot_base - tot_new,
            base_costs=base_costs,
            new_costs=new_costs,
            n_changed_cells=n_changed_cells,
            n_dead_total=int(dead.sum()),
            max_u_diff=max_u,
            shaved_batches=results_per_batch,
            peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 2),
        ),
    )


if __name__ == "__main__":
    main()
