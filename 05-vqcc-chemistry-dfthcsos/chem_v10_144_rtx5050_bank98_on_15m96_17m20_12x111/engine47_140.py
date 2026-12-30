# SPDX-License-Identifier: Apache-2.0
"""V10-TITAN #140 Flagship 4|7 Compiler Engine for B=95 / B=111 / B=127 & General A (engine47_140.py).

Upgrades #136 `engine47_v10.py` with:
  1) Exact 0-CCX Joint High-Bank & Low-Bit GL(11,2) Bijections (`sample_joint_gl11_b95`)
     covering A in {1311, 1406, 1408, 1473, 1501, 1588, 1714}!
  2) Tuned stage menus for H_16 <= 94 (enabling 15_global / 14_global / 13_global / 12_global
     at higher ranks when H_16 <= 88 where 0 evictions occur even with all low qubits live!).
  3) Safe T-Hyperplane Lift: tries exact quadratic terminal lift when A % 16 != 0 and
     automatically compares against full-H when T-lift is overdetermined (rem16 >= 13) or A % 16 == 0!
  4) Higher subspace budget (`n_subspaces=32`) and full Planted Pure-High + General k_zero borrowing!
"""
from __future__ import annotations

import itertools
import time

import numpy as np

from guard140 import peak_rss_bytes, setup_apache_paths

setup_apache_paths()
from engine47_v10 import (
    CANONICAL_MASKS,
    Window136,
    emit_47_v10_global_lazy,
    emit_47_v10_plan,
    solve_stage_pairs_v10,
    stage_menu_for_masks,
)
from gl11_shears import rotate_table, synthesize_affine_ops
from t_hyperplane_140 import (
    contract_general,
    detect_invariant_controls,
    pack_bits_35,
    sample_joint_gl11_b95,
    solve_exact_terminal_lift,
    synthesize_word_basis_transform,
    unpack_bits_35,
)


def stage_menu_140(active_masks: list[int], rank_m: int = 30, H: int = 94) -> list[tuple[str, list[list[int]]]]:
    """Extended stage menu leveraging zero-eviction global plans when H <= 88."""
    menu = stage_menu_for_masks(active_masks, rank_m=rank_m)
    names = {nm for nm, _ in menu}
    aset = set(active_masks)
    if aset == set(CANONICAL_MASKS[15]):
        if H <= 90 and rank_m <= 22 and "15_global" not in names:
            menu.append(("15_global", [list(range(1, 16))]))
        if rank_m <= 24 and "10+5_deg" not in names:
            menu.append(("10+5_deg", [[1, 2, 4, 8, 3, 5, 6, 9, 10, 12], [7, 11, 13, 14, 15]]))
    elif aset == set(CANONICAL_MASKS[12]):
        if rank_m <= 22 and "12_global" not in names:
            menu.append(("12_global", [CANONICAL_MASKS[12]]))
    elif aset == set(CANONICAL_MASKS[13]):
        if rank_m <= 22 and "13_global" not in names:
            menu.append(("13_global", [CANONICAL_MASKS[13]]))
    elif aset == set(CANONICAL_MASKS[14]):
        if rank_m <= 22 and "14_global" not in names:
            menu.append(("14_global", [CANONICAL_MASKS[14]]))
    return menu


def compile_47_140(
    prev: np.ndarray,
    nxt: np.ndarray,
    *,
    mode: str = "auto",          # "auto" | "strict" | "sign" | "zero_mask" | "planted"
    use_t_hyperplane: bool = True,
    use_planted_high: bool = True,
    max_borrow_zero: int = 10,
    n_gl11: int = 2,
    n_subspaces: int = 32,
    max_ccz: int = 8,
    seed: int = 140,
    plans_filter: list[str] | None = None,
) -> tuple[bytes, dict, str]:
    """Race ALL V10-140 4|7 strategies for transition (prev -> nxt), returning (raw_kmb, meta, vmode)."""
    t0 = time.monotonic()
    a, j = prev.shape
    delta = (prev ^ nxt).astype(np.uint8)
    det = detect_invariant_controls(prev, nxt, low_bits=4)

    zero_masks: list[int] = []
    planted_masks: list[int] = []
    planted_vecs: list[int] = []

    if mode == "strict":
        vmode = "strict"
    elif mode == "sign":
        assert det["is_zero_carrier"], "mode='sign' requires b6==b5 on both endpoints"
        zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(j)]
        vmode = "sign"
    elif mode == "zero_mask":
        zero_masks = det["invariant_zero_masks"][:max_borrow_zero]
        vmode = "zero_mask" if len(zero_masks) > j else ("sign" if det["is_zero_carrier"] else "strict")
    elif mode == "planted":
        if det["is_zero_carrier"]:
            zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(j)]
        elif det["invariant_zero_masks"]:
            zero_masks = det["invariant_zero_masks"][:max_borrow_zero]
        planted_masks = det["planted_high_masks"]
        planted_vecs = det["planted_high_vecs"]
        vmode = "trajectory" if planted_masks else ("sign" if det["is_zero_carrier"] else "strict")
    else:  # auto
        if use_planted_high and det["planted_high_masks"]:
            zero_masks = (
                [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(j)]
                if det["is_zero_carrier"]
                else det["invariant_zero_masks"][:max_borrow_zero]
            )
            planted_masks = det["planted_high_masks"]
            planted_vecs = det["planted_high_vecs"]
            vmode = "trajectory"
        elif len(det["invariant_zero_masks"]) > j and not np.any(prev):
            zero_masks = det["invariant_zero_masks"][:max_borrow_zero]
            vmode = "zero_mask"
        elif det["is_zero_carrier"]:
            zero_masks = [(1 << (7 * k + 5)) | (1 << (7 * k + 6)) for k in range(j)]
            vmode = "sign"
        else:
            vmode = "strict"

    all_ctrl_masks = zero_masks + planted_masks
    word_cx_ops, piv_qubits, M_word = synthesize_word_basis_transform(
        all_ctrl_masks, n_word_bits=7 * j, word_offset=11
    )
    borrow_wires = piv_qubits[: len(zero_masks)]
    planted_wires = piv_qubits[len(zero_masks) :]

    d_bits = unpack_bits_35(delta)
    dt_bits = (d_bits @ M_word.T) & 1
    delta_t_base = pack_bits_35(dt_bits, j=j)
    base_model = contract_general(delta_t_base, low_bits=4)
    active0 = base_model[4]
    L0 = len(active0)
    is_l12 = set(active0) == set(CANONICAL_MASKS[12])
    is_l15 = set(active0) == set(CANONICAL_MASKS[15])

    rng = np.random.default_rng(seed + 47140)
    shears: list[tuple[np.ndarray | None, int]] = [(None, 0)]
    if n_gl11 > 0 and (is_l15 or is_l12):
        for _ in range(n_gl11):
            shears.append(
                sample_joint_gl11_b95(
                    a, low_bits=4, rng=rng, preserve_l12=is_l12, allow_high_perm=(not planted_masks)
                )
            )

    best = None  # (expected_one_way, raw, meta)

    for si, (M_gl, c_gl) in enumerate(shears):
        gl_cx = synthesize_affine_ops(M_gl, c_gl) if M_gl is not None else []
        if M_gl is not None:
            delta_t, _ = rotate_table(delta_t_base, M_gl, c_gl)
            p_vecs = planted_vecs
        else:
            delta_t = delta_t_base
            p_vecs = planted_vecs

        full_model = contract_general(delta_t, low_bits=4)
        x_full, fan_full, _, _, active = full_model
        if len(active) != L0:
            continue
        H_cur = len(x_full)
        allowed_tuple = tuple(active)
        menu = stage_menu_140(active, rank_m=len(fan_full), H=H_cur)
        if plans_filter is not None:
            menu = [(pn, grps) for pn, grps in menu if pn in plans_filter]
        if si > 0:
            menu = menu[:2]

        planted_pairs = list(zip(planted_wires, p_vecs))
        rem = a % 16
        # Only attempt 4|7 T-lift when (rem - 1) * rank_m < H_steer (otherwise guaranteed overdetermined!)
        H_steer = a // 16
        can_try_t = (
            use_t_hyperplane
            and rem > 0
            and (rem - 1) * len(fan_full) + 8 + len(p_vecs) < H_steer
        )
        if can_try_t:
            main_model = contract_general(delta_t[: a - rem], low_bits=4)
            x_main, fan_main, _, _, active_main = main_model
            can_try_t = set(active_main) <= set(allowed_tuple)

        for plan_name, grps in menu:
            stage_variants = []

            if can_try_t:
                st_m, dt_m = [], []
                for gi, gs in enumerate(grps):
                    ps, dt = solve_stage_pairs_v10(
                        x_main, fan_main, gs, allowed_tuple,
                        seed=seed + 37 * gi + 101 * si,
                        n_subspaces=n_subspaces,
                    )
                    st_m.append(ps)
                    dt_m.append(dt)
                lift_res = solve_exact_terminal_lift(
                    delta_t, st_m, low_bits=4, extra_base_vecs=p_vecs if p_vecs else None
                )
                if lift_res is not None:
                    t_mask_l, st_lifted = lift_res
                    stage_variants.append((t_mask_l, st_lifted, dt_m, "T"))

            if not stage_variants:
                st_f, dt_f = [], []
                for gi, gs in enumerate(grps):
                    ps, dt = solve_stage_pairs_v10(
                        x_full, fan_full, gs, allowed_tuple,
                        seed=seed + 37 * gi + 101 * si,
                        n_subspaces=n_subspaces,
                    )
                    st_f.append(ps)
                    dt_f.append(dt)
                stage_variants.append((None, st_f, dt_f, "full"))

            n_st = len(grps)
            if si == 0 and n_st <= 3:
                perms = list(itertools.permutations(range(n_st)))
            else:
                perms = [tuple(range(n_st))] if n_st == 1 else [tuple(range(n_st)), tuple(reversed(range(n_st)))]

            for t_mask_v, stages, dts, vtag in stage_variants:
                if len(grps) == 1 and len(active) >= 10:
                    for ccz_l in (True, False):
                        try:
                            raw_lz, meta_lz = emit_47_v10_global_lazy(
                                delta_t, full_model, stages[0],
                                t_mask=t_mask_v,
                                borrow_wires=borrow_wires,
                                planted_high=planted_pairs,
                                word_cx_ops=word_cx_ops,
                                gl11_cx_ops=gl_cx,
                                seed=seed + 19 * si,
                                use_ccz_low=ccz_l,
                                max_ccz=max_ccz,
                            )
                            meta_lz["engine"] = "engine47_140_lazy"
                            meta_lz["plan_name"] = f"{plan_name}_lazy{'C' if ccz_l else ''}_{vtag}"
                            meta_lz["dts"] = dts
                            meta_lz["gl11_idx"] = si
                            meta_lz["zero_rels"] = zero_masks
                            meta_lz["mode"] = vmode
                            meta_lz["seconds"] = round(time.monotonic() - t0, 2)
                            meta_lz["peak_rss_mb"] = round(peak_rss_bytes() / 1e6, 2)
                            if best is None or meta_lz["expected_one_way"] < best[0]:
                                best = (meta_lz["expected_one_way"], raw_lz, meta_lz)
                        except Exception:
                            continue
                for perm in perms:
                    try:
                        raw, meta = emit_47_v10_plan(
                            delta_t, full_model, grps, stages,
                            t_mask=t_mask_v,
                            borrow_wires=borrow_wires,
                            planted_high=planted_pairs,
                            word_cx_ops=word_cx_ops,
                            gl11_cx_ops=gl_cx,
                            seed=seed + 19 * si,
                            max_ccz=max_ccz,
                            perm=perm,
                        )
                        meta["engine"] = "engine47_140"
                        meta["plan_name"] = f"{plan_name}_{vtag}_p{''.join(map(str, perm))}"
                        meta["dts"] = dts
                        meta["gl11_idx"] = si
                        meta["zero_rels"] = zero_masks
                        meta["mode"] = vmode
                        meta["seconds"] = round(time.monotonic() - t0, 2)
                        meta["peak_rss_mb"] = round(peak_rss_bytes() / 1e6, 2)
                        if best is None or meta["expected_one_way"] < best[0]:
                            best = (meta["expected_one_way"], raw, meta)
                    except Exception:
                        continue

    assert best is not None, f"engine47_140 failed for A={a} L={L0} mode={vmode}"
    return best[1], best[2], vmode
