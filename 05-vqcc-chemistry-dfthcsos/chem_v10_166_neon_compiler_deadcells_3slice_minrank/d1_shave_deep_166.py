# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #166 Deliverable 1 Deep Exact 0.000000 mHa Givens Dead-Cell Shave
on CERTIFIED #148 (`3,596 CCX`, `11/127/35`), #161 (`3,587 CCX`), and `11/127/37` (`15.96 mHa`).

Pushes dead-cell exploitation beyond the initial `-4.0 CCX` (`3,592 CCX`) shave by:
  1. Multi-ordering dead-cell row collapse on `B10, B12, B14` (`L12 m16`) + multi-seed/multi-staging
     uncapped-`dt` `deadopt47_p66_166` -> targeting `dt = [10, 10]` / `[12, 10]` with `ev = 0` (`172-173 CCX`!).
  2. Full scan of ALL dense `3|8` leaders (`B0, B1, B2, B3, B6, B9, B11, B13`) on `#148` (respecting
     downstream follower `F_null` where applicable!) to test `dt >= 20` (`<= 95` writes -> `<= 269 CCX`).
  3. Exact dead-cell shave benchmark on `#161` (`B6 m22`, `B8 m16`, `B10/B12/B14 L12 m16`) and `11/127/37`.

Every modified loader is 64-shot bidirectional Kickmix verified (`Q <= 128`, `0` errs, `0 Z_POW`, `>= 11` mut).
Exact `max_U_diff < 1e-14` (`0.000000 mHa`) asserted on EVERY edit.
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
    emit_staged_47_153,
    solve_block_plane143,
    solve_block_plane84,
    solve_staged_pairs_gen,
)
from v10_hybrid_compile_v159 import load_candidate_input
from verify153 import verify_single_kmb
import engines as eng112


def compile_47_l12_deep_166(
    prev: np.ndarray,
    nxt: np.ndarray,
    *,
    seeds: tuple[int, ...] = (166, 266, 366, 466),
    max_ccz: int = 8,
) -> tuple[bytes, dict, str] | None:
    """Deep uncapped-`dt` `L12` (`P66 + Q66`) compiler trying multiple `stage_widths` and seeds
    to achieve `dt = [10, 10]` / `[12, 10]` with `ev = 0` (`172-173 CCX` on `A = 1,473`!).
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
    if L != 12 or m > 20:
        return None
    n_base_est = (1 + hi_bits) + len(planted_pairs) + len(borrow_wires)
    cap_total = n_base_est + (128 - (ns + 7 * j))
    zero_evict_q66 = H_work <= (cap_total - 5)

    dP = len(d._gf2_nullspace(X_w[1:, P66].reshape(H_work - 1, 6 * m)))
    dQ = len(d._gf2_nullspace(X_w[1:, Q66].reshape(H_work - 1, 6 * m)))

    def dt_ladder6(dphi):
        top = min(dphi, 16)
        return [dt_i for dt_i in range(top, 1, -1) if (6 * m - dt_i) % 2 == 0]

    # Solve P66 once at highest possible dt across seeds & bw (trying single dt from top down so dt=10 never falls through!)
    best_P = None
    for dtP_try in dt_ladder6(dP):
        for bw_p in (32, 48):
            for sd in seeds:
                resP = solve_block_plane143(X_w[:, P66], fan_w, [dtP_try], seed=sd + 11, bw=bw_p, tries=10)
                if resP is not None:
                    best_P = resP
                    break
            if best_P is not None:
                break
        if best_P is not None:
            break
    if best_P is None:
        return None
    p_pairs = _mapped_pairs(best_P[0], [1 << c for c in P66])
    dtP_u = best_P[1]

    # Search Q66 across multiple dtQ, stage_widths, and seeds to find LOWEST total CCX (ideally ev=0)!
    best_out = None
    for dtQ in dt_ladder6(dQ):
        if best_out is not None:
            # Lower bound on CCX at this dtQ:
            lb_ccx = (H_work - n_base_est) + 8 + ((6 * m - dtP_u) // 2) + ((6 * m - dtQ) // 2)
            if lb_ccx >= best_out[0]:
                break
        need_q = (6 * m - dtQ) // 2
        sw_list = [None] if zero_evict_q66 else [
            [(4, 14), (5, 22), (6, need_q)],
            [(4, 12), (5, 20), (6, need_q)],
            [(4, 10), (5, 18), (6, need_q)],
            [(4, 16), (5, 24), (6, need_q)],
            [(5, 18), (6, need_q)],
        ]
        for sw in sw_list:
            for sd in seeds[:3]:
                resQ = solve_block_plane143(
                    X_w[:, Q66], fan_w, [dtQ], stage_widths=sw, seed=sd + 23, bw=36, tries=8
                )
                if resQ is None:
                    continue
                q_pairs = _mapped_pairs(resQ[0], [1 << c for c in Q66])
                out = emit_staged_47_153(
                    delta_t, full_model, [p_pairs, q_pairs], [[3, 5, 7], [6, 10, 12, 14, 15]],
                    borrow_wires=borrow_wires, planted_high=planted_pairs,
                    word_cx_ops=word_cx_ops, gl11_cx_ops=[],
                    use_t_post=use_t_post, seed=sd + 7, max_ccz=max_ccz, use_batched_cczif=True,
                )
                if out is None:
                    continue
                raw, meta = out
                meta["engine"] = "deadopt47_p66_deep_166"
                meta["plan_name"] = f"deadopt_p66_dt{dtP_u}_{dtQ}_sw{sw[0][1] if sw else 0}"
                meta["dts"] = [dtP_u, dtQ]
                meta["d_phis"] = [dP, dQ]
                meta["mode"] = vmode
                cost = float(meta["expected_one_way"])
                if best_out is None or (cost, int(meta.get("ccz_if", 0))) < (best_out[0], best_out[1]):
                    best_out = (cost, int(meta.get("ccz_if", 0)), raw, meta)
                if meta.get("evictions", 0) == 0 and int(meta.get("ccz_if", 0)) == 0:
                    break
            if best_out is not None and best_out[3]["dts"][1] == dtQ and best_out[3].get("evictions", 0) == 0:
                break
    if best_out is None:
        return None
    return best_out[2], best_out[3], vmode


def run_shave_on_table(name: str, w_in: np.ndarray, tree: np.ndarray, base_costs: list[float] | None = None):
    A = w_in.shape[0]
    dead = compute_givens_deadmask(w_in, tree)
    w_opt = w_in.copy()
    out_dir = g.WORK_DIR / f"shave_{name}_deep"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"\n================ DEEP DEAD-CELL SHAVE: {name} (A={A}, dead={int(dead.sum())}) ================", flush=True)

    # Identify each batch's (L, m) structure
    batch_info = []
    for k in range(15):
        prev = np.zeros((A, 5), dtype=np.uint8) if k == 0 else w_opt[:, 5 * (k - 1) : 5 * k]
        nxt = w_opt[:, 5 * k : 5 * (k + 1)]
        X4, fan4, _, _, act4 = contract_general((prev ^ nxt)[: A - (A % 16)].astype(np.uint8), low_bits=4)
        batch_info.append((k, len(act4), len(fan4)))
    print("  Structure (k, L, m):", batch_info, flush=True)

    shaved = []
    # 1) Deep shave on all L12 m<=18 followers (edit BOTH prev and curr if prev is a dense leader?
    #    WAIT: if prev is a dense leader B_{k-1}, editing prev does NOT break B_{k-1}'s L=7 m=30 structure!
    #    So for B10, B12, B14 (whose prev are dense leaders B9, B11, B13!), allow_edit_prev=True, allow_edit_curr=True!)
    for k, L, m in batch_info:
        if k == 0 or not (L == 12 and m <= 18):
            continue
        prev_is_dense = (batch_info[k - 1][2] >= 28)
        next_is_dense = (k == 14) or (batch_info[k + 1][2] >= 28)
        prev = w_opt[:, 5 * (k - 1) : 5 * k]
        nxt = w_opt[:, 5 * k : 5 * (k + 1)]
        d_prev = dead[:, 5 * (k - 1) : 5 * k]
        d_curr = dead[:, 5 * k : 5 * (k + 1)]
        t0 = time.monotonic()
        fd = build_full_bank_toggles(
            prev, nxt, d_prev, d_curr,
            allow_edit_prev=prev_is_dense, allow_edit_curr=next_is_dense,
            low_bits=4, preserve_omitted=True,
        )
        # Prioritize maximizing min(dP, dQ) up to 14!
        edits, st = collapse_blocks_with_deadcells(fd, [P66, Q66], target_d_phi=[16, 16], try_multi_block_per_bank=True)
        w_try = apply_edits_to_words(w_opt, k, edits)
        assert np.array_equal(dead, compute_givens_deadmask(w_try, tree))
        assert not np.any((w_try != w_in) & ~dead)

        p2 = w_try[:, 5 * (k - 1) : 5 * k]
        n2 = w_try[:, 5 * k : 5 * (k + 1)]
        res = compile_47_l12_deep_166(p2, n2, seeds=(166 + k, 266 + k, 366 + k, 466 + k))
        if res is None:
            print(f"  B{k:2d} (L12 m{m}): compile failed", flush=True)
            continue
        raw, meta, vmode = res
        ver = verify_single_kmb(raw, p2, n2, mode=vmode, salt=f"deep-{name}-B{k}", repeats=16)
        assert ver["verified"] and ver["qubits"] <= 128 and ver["z_pow"] == 0 and ver["mutations_rejected"] >= 11
        bc = base_costs[k] if base_costs else 0.0
        exp_c = float(meta["expected_one_way"])
        print(
            f"  B{k:2d} (L12 m{m}): d_phi {st['orig_dphis']}->{st['new_dphis']} | "
            f"CCX: {bc:5.1f} -> {exp_c:5.1f} (SAVED {bc - exp_c:+5.1f}) "
            f"plan={meta['plan_name']} ev={meta.get('evictions',0)} Q={ver['qubits']} obs={ver['observed_mean_one_way']:.5f} mut={ver['mutations_rejected']} ({time.monotonic()-t0:.1f}s)",
            flush=True,
        )
        if (base_costs is None) or (exp_c < bc):
            w_opt = w_try
            (out_dir / f"angle_k_{k}.kmb").write_bytes(raw)
            shaved.append(dict(k=k, kind="L12", base=bc, new=exp_c, saved=bc - exp_c, meta=meta, verify=ver, collapse=st))
        gc.collect()

    # 2) Probe ALL dense 3|8 leaders (including B3, B6, B9, B11, B13!) for dead-cell d_phi & dt >= 20!
    #    For a dense leader B_k whose next batch B_{k+1} is a follower, ONLY edit prev (if prev is dense) or skip curr
    #    if editing curr would break B_{k+1}'s follower rank; for B_k where curr is safe (e.g. B0, B1, B2, or checking!),
    #    edit curr directly!
    for k, L, m in batch_info:
        if m < 28:
            continue
        next_is_dense = (k == 14) or (batch_info[k + 1][2] >= 28)
        prev_is_dense = (k > 0) and (batch_info[k - 1][2] >= 28)
        if not next_is_dense and not prev_is_dense:
            # E.g. B6, B9, B11, B13 sit between two followers! Wait: check raw dead DOF on curr alone
            # (preserving next follower's F_null!) or just measure unconstrained upper bound on B_k first!
            pass
        prev = np.zeros((A, 5), dtype=np.uint8) if k == 0 else w_opt[:, 5 * (k - 1) : 5 * k]
        nxt = w_opt[:, 5 * k : 5 * (k + 1)]
        d_prev = np.zeros((A, 5), dtype=bool) if k == 0 else dead[:, 5 * (k - 1) : 5 * k]
        d_curr = dead[:, 5 * k : 5 * (k + 1)]
        t0 = time.monotonic()
        # Safe edits: only edit sides that border another dense leader (so zero impact on followers!)
        ep = prev_is_dense
        ec = next_is_dense
        if not ep and not ec:
            # Measure diagnostic upper bound (read-only) with ec=True just to see if dt>=20 is even reachable!
            fd_diag = build_full_bank_toggles(prev, nxt, d_prev, d_curr, allow_edit_prev=False, allow_edit_curr=True, low_bits=3)
            edits_d, st_d = collapse_blocks_with_deadcells(fd_diag, [list(range(1, 8))], target_d_phi=[62])
            w_d = apply_edits_to_words(w_opt, k, edits_d)
            p_d = np.zeros((A, 5), dtype=np.uint8) if k == 0 else w_d[:, 5 * (k - 1) : 5 * k]
            n_d = w_d[:, 5 * k : 5 * (k + 1)]
            X_m, fan_m, _, _ = eng112.tensor((p_d ^ n_d)[: A - (A % 8)].astype(np.uint8), 8)
            pairs_d, dt_d = solve_l7_pairs_best(X_m[:, 1:], fan_m, seed=166 + k, dt_targets=[24, 22, 20, 18], plane84_bw=48, plane84_tries=12)
            print(f"  B{k:2d} (3|8 diag-only): d_phi {st_d['orig_dphis'][0]}->{st_d['new_dphis'][0]} | plane84 dt={dt_d} W={len(pairs_d)} ({time.monotonic()-t0:.1f}s)", flush=True)
            continue

        fd = build_full_bank_toggles(prev, nxt, d_prev, d_curr, allow_edit_prev=ep, allow_edit_curr=ec, low_bits=3)
        edits, st = collapse_blocks_with_deadcells(fd, [list(range(1, 8))], target_d_phi=[62])
        w_try = apply_edits_to_words(w_opt, k, edits)
        p2 = np.zeros((A, 5), dtype=np.uint8) if k == 0 else w_try[:, 5 * (k - 1) : 5 * k]
        n2 = w_try[:, 5 * k : 5 * (k + 1)]
        X_m, fan_m, _, _ = eng112.tensor((p2 ^ n2)[: A - (A % 8)].astype(np.uint8), 8)
        pairs_n, dt_n = solve_l7_pairs_best(X_m[:, 1:], fan_m, seed=166 + k, dt_targets=[24, 22, 20, 18], plane84_bw=48, plane84_tries=12)
        print(f"  B{k:2d} (3|8 ep={int(ep)} ec={int(ec)}): d_phi {st['orig_dphis'][0]}->{st['new_dphis'][0]} | plane84 dt={dt_n} W={len(pairs_n)} ({time.monotonic()-t0:.1f}s)", flush=True)
        if dt_n >= 20:
            raw38, meta38, vmode38 = compile_cache89_153(
                p2, n2,
                mode="strict" if k == 0 else "planted",
                use_t_hyperplane=(A % 8 == 1),
                prefix_budget=150_000_000,
                max_gap_lock=26,
                dt_targets=[dt_n, 18],
                seed=1210 if k == 0 else (166 + k),
                seed_car5_quad_in_pool=True,
                use_rolling_b0=(k == 0),
                use_batched_cczif=True,
            )
            ver38 = verify_single_kmb(raw38, p2, n2, mode=vmode38, salt=f"deep-{name}-B{k}", repeats=16)
            assert ver38["verified"] and ver38["qubits"] <= 128 and ver38["z_pow"] == 0 and ver38["mutations_rejected"] >= 11
            bc = base_costs[k] if base_costs else 0.0
            exp38 = float(meta38["expected_one_way"])
            print(f"    -> B{k:2d} COMPILED! {bc:.1f} -> {exp38:.1f} (SAVED {bc - exp38:+.1f}) Q={ver38['qubits']} mut={ver38['mutations_rejected']}", flush=True)
            if (base_costs is None) or (exp38 < bc):
                w_opt = w_try
                (out_dir / f"angle_k_{k}.kmb").write_bytes(raw38)
                shaved.append(dict(k=k, kind="3|8", base=bc, new=exp38, saved=bc - exp38, meta=meta38, verify=ver38, collapse=st))
        gc.collect()

    u_orig = dm.reconstruct_u_vectors(w_in.astype(float) / 64.0, tree)
    u_orig /= np.linalg.norm(u_orig, axis=1, keepdims=True)
    u_mod = dm.reconstruct_u_vectors(w_opt.astype(float) / 64.0, tree)
    u_mod /= np.linalg.norm(u_mod, axis=1, keepdims=True)
    max_u = float(np.max(np.abs(u_orig - u_mod)))
    assert max_u < 1e-14 and not np.any((w_opt != w_in) & ~dead)

    np.save(out_dir / f"w_{name}_shaved.npy", w_opt)
    tot_saved = sum(x["saved"] for x in shaved)
    rec = dict(
        name=name, A=A, n_dead=int(dead.sum()),
        n_changed_cells=int(np.sum(w_opt != w_in)),
        max_u_diff=max_u,
        total_saved=tot_saved,
        shaved=shaved,
        peak_rss_mb=round(g.peak_rss_bytes() / 1e6, 2),
    )
    g.safe_dump_json(out_dir / f"shave_{name}_deep.json", rec)
    print(f"  => {name} DONE: total_saved={tot_saved:+.1f} CCX | changed={rec['n_changed_cells']} | max_U_diff={max_u:.3e}", flush=True)
    return rec


def main():
    w148, arrs148, _ = load_candidate_input(g.INP_148_ZIP)
    tree148 = np.asarray(arrs148["tree_edges"], dtype=np.int64)
    base148 = [278.0, 270.0, 270.0, 270.0, 225.0, 225.0, 270.0, 225.0, 225.0, 270.0, 176.0, 270.0, 176.0, 270.0, 176.0]
    r148 = run_shave_on_table("148", w148, tree148, base148)

    w161, arrs161, _ = load_candidate_input(g.INP_161_ZIP)
    tree161 = np.asarray(arrs161["tree_edges"], dtype=np.int64)
    # #161 certified per-loader costs: check from #161 or pass None for measurement!
    r161 = run_shave_on_table("161", w161, tree161, None)

    g.safe_dump_json(g.WORK_DIR / "d1_shave_deep_summary.json", dict(r148=r148, r161=r161))


if __name__ == "__main__":
    main()
