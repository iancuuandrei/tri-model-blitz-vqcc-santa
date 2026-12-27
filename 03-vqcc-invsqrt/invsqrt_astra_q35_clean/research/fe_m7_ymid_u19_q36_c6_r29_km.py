#!/usr/bin/env python3
"""
M4-R29 — Silicon-Emit `u19_t12_r13` (~738.2 T_dyn) & `u19_t09_r14` (~729.9 T_dyn) @ strict Q_peak = 36, C_out = 6
+ Full 3,133,449-Input 3-Stage Exact Oracle Audit (`FE -> XOR(1<<18) -> H1(d_r302+0) -> BM`).

Exports: `emit_fe_m7_u19_r29_fwd`, `emit_fe_m7_u19_r29_undo`, `sim_fe_m7_u19_r29_vec`.
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True

OUT_DIR = Path("/working_dir/c_a7e4522f1be7ed6c")
M1_DIR = Path("/working_dir/c_5f5f94d9e9a632b8")
H1_DIR = Path("/working_dir/c_514f9d656469ee23")
M6R20_DIR = Path("/working_dir/c_994da14f94ac2f11")
REPO = Path(
    "/working_dir/c_eeb3fe67791b7bc5/artifacts/file_generation/ttl=63d/"
    "intermediate/t15_cleanslate_work/T15_CLEANSLATE_INVSQRT_DEEP_EXPLORE"
)
R320_DIR = REPO / "work" / "t18v4_r64_slot2b_bm_kc0_c7_p2"
R317_DIR = REPO / "work" / "t18v4_r61_slot6g_tail_kc0_100t"
for _p in (
    OUT_DIR,
    Path("/working_dir/c_1ca09482ee34849e"),
    Path("/working_dir/c_6a1a9a159b56b372"),
    Path("/working_dir/c_760ce995ea10b113"),
    H1_DIR, M1_DIR, M6R20_DIR, R320_DIR, R317_DIR, REPO,
    Path("/home/spark/.cache/sub02_bin/kickmix_shim_exec"),
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import fe_m6_ymid_archA_full_r10 as r10  # noqa: E402
from fe_m6_ymid_l26_d21_l25 import _read_op_stats  # noqa: E402
import fe_m7_ymid_u19_q36_c6_km as m21  # noqa: E402
import fe_m7_ymid_u19_q36_c6_r13_km as m23  # noqa: E402
import fe_m7_ymid_u19_q36_c6_r11_km as m24  # noqa: E402
import fe_m7_ymid_u19_q36_c6_r28_km as m28  # noqa: E402
import h1_m7_ymid_u18_full_km as h1_m23  # noqa: E402
import h1_m7_u19_r13_5_c6_nowrap_km as h1_nw  # noqa: E402

km, r71 = r10._load_km()
r100 = r71.r100
os.chdir(str(REPO))
import bm_end_m7_u19_q36_fixed as bm_fx  # noqa: E402
import bm_end_m7_ymid_u19_odd257_q36_opt_km as bm_opt  # noqa: E402

DeferredHMRCompiler = bm_fx.DeferredHMRCompiler
sim_fe_m7_u19_r29_vec = m28.sim_fe_m7_u19_r28_vec


def _div1_r09_fwd(cb, r100_mod, stream1, v7, anc_div1, sc, *, sh1=6, d1=17, k_sc=6, r_tap1=9):
    if r_tap1 != 9:
        return m24.emit_div1_r11_fwd(cb, r100_mod, stream1, v7, anc_div1, sc, sh1=sh1, d1=d1, k_sc=k_sc, r_tap1=r_tap1)
    L1 = len(stream1); n_rem = L1 - d1 - 1
    s15_qs, s15_const = m23._compute_s15_xor_bits(r100_mod, stream1, v7, sh1, d1, k_sc, r_tap1)
    plan: List[Tuple] = []
    clean_floor = sh1
    s15_retired = False

    for r in range(d1):
        sign_q = stream1[L1 - 1 - r]
        lo, hi, addend, cin_spec = r100_mod._row_addend_specs_bt(r, sh1, k_sc, k_sc, r_tap1, d1, v7, stream1)
        win = list(stream1[lo : hi + 2])

        if r == d1 - 1:
            avail_clean = list(anc_div1)
            r100_mod._emit_carry_only_top(cb, win, addend, cin_spec, sign_q, avail_clean, sc)
            plan.append(("carry_only", win, addend, cin_spec, sign_q, avail_clean))
            continue
        if r == 2:
            avail_clean = list(stream1[:clean_floor]) + list(anc_div1)
            sub_win, sub_add, sub_cin = win[3:], addend[3:], ("inv_w", sign_q)
            slices, debts, skip0 = r100_mod._emit_gen_add_sliced_v4_fwd(cb, sub_win, sub_add, sub_cin, sign_q, avail_clean, sc, has_top_carry=True)
            cb.x(win[0]); cb.x(win[1]); clean_floor = lo
            plan.append(("r2_vanish", win, sub_win, sub_add, sub_cin, sign_q, avail_clean, slices, debts, skip0))
            continue
        if r == 3:
            cb.x(win[2]); cb.x(win[3])
            avail_clean = list(stream1[:clean_floor]) + [win[2], win[3]] + list(anc_div1)
            sub_win, sub_add, sub_cin = win[4:], addend[4:], addend[3]
            slices, debts, skip0 = r100_mod._emit_gen_add_sliced_v4_fwd(cb, sub_win, sub_add, sub_cin, sign_q, avail_clean, sc, has_top_carry=True)
            cb.x(win[2]); cb.cx(sign_q, win[3]); r100_mod._apply_xor_spec(cb, addend[3], win[3]); cb.x(win[0]); cb.x(win[1]); clean_floor = lo
            plan.append(("r3_vanish_v4", win, addend[3], sub_win, sub_add, sub_cin, sign_q, avail_clean, slices, debts, skip0))
            continue
        if r == 4:
            s17, s18 = stream1[17], stream1[18]; anc0 = anc_div1[0]
            cb.x(win[2]); cb.x(win[3]); cb.x(win[4])
            r100_mod._emit_maj3_affine_into_zero(cb, sign_q, (), 1, addend[4], addend[3], win[4])
            cb.cx(sign_q, win[5]); cb.x(win[5])
            _, d5_info, fl5, fq5 = r100_mod._carry_out_gen(cb, addend[5], win[5], ("w", win[4]), anc0, is_top=False)
            cb.x(win[5]); cb.cx(sign_q, win[5]); cb.x(win[5]); cb.cx(s17, win[5]); cb.cx(s18, win[5])
            avail_clean = list(stream1[:clean_floor]) + [win[2], win[3], win[5]] + list(anc_div1[1:])
            sub_win, sub_add, sub_cin = win[6:], addend[6:], ("w", anc0)
            slices, debts, skip0 = r100_mod._emit_gen_add_sliced_v4_fwd(cb, sub_win, sub_add, sub_cin, sign_q, avail_clean, sc, has_top_carry=True)
            cb.cx(s18, win[5]); cb.cx(s17, win[5]); cb.x(win[5]); cb.cx(sign_q, win[5]); cb.x(win[5])
            r100_mod._drop_carry_gen(cb, addend[5], ("w", win[4]), d5_info, fl5, fq5, sc)
            r100_mod._apply_xor_spec(cb, addend[5], win[5]); cb.cx(win[4], win[5]); cb.x(win[5]); cb.cx(sign_q, win[5])
            r100_mod._drop_maj3_affine_to_zero(cb, sign_q, (), 1, addend[4], addend[3], win[4], sc)
            b4_q, _ = r100_mod._spec_parts(addend[4]); c4_q, _ = r100_mod._spec_parts(addend[3])
            cb.x(win[4]); cb.cx(b4_q, win[4]); cb.cx(c4_q, win[4]); cb.x(win[2]); cb.cx(sign_q, win[3]); r100_mod._apply_xor_spec(cb, addend[3], win[3])
            cb.x(win[0]); cb.x(win[1]); clean_floor = lo
            plan.append(("r4_j45_z1_fold", win, addend[3], addend[4], addend[5], s17, s18, anc0, sub_win, sub_add, sub_cin, sign_q, avail_clean, slices, debts, skip0))
            continue
        if r == 5:
            s16, s17, s18 = stream1[16], stream1[17], stream1[18]; anc0 = anc_div1[0]
            cb.x(win[0]); cb.x(win[1]); cb.x(win[2])
            r100_mod._emit_r5_j3_carry_into_zero(cb, win[3], addend[3], sign_q, anc0)
            cb.cx(s17, win[3]); cb.cx(s16, win[3]); cb.x(win[3]); cb.cx(sign_q, win[4]); cb.x(win[4])
            _, d4, fl4, fq4 = r100_mod._carry_out_gen(cb, addend[4], win[4], ("w", anc0), win[3], is_top=False)
            cb.x(win[4]); cb.cx(sign_q, win[4]); cb.cx(s17, win[4]); cb.cx(s18, win[4]); cb.x(win[4])
            avail_clean = [win[0], win[1], win[2], win[4]] + list(anc_div1[1:])
            sub_win, sub_add, sub_cin = win[5:], addend[5:], ("w", win[3])
            slices, debts, skip0 = r100_mod._emit_gen_add_sliced_v4_fwd(cb, sub_win, sub_add, sub_cin, sign_q, avail_clean, sc, has_top_carry=True)
            cb.x(win[4]); cb.cx(s18, win[4]); cb.cx(s17, win[4]); cb.cx(sign_q, win[4]); cb.x(win[4])
            r100_mod._drop_carry_gen(cb, addend[4], ("w", anc0), d4, fl4, fq4, sc)
            r100_mod._apply_xor_spec(cb, addend[4], win[4]); cb.cx(anc0, win[4]); cb.x(win[4]); cb.cx(sign_q, win[4])
            cb.x(win[3]); cb.cx(s16, win[3]); cb.cx(s17, win[3])
            r100_mod._drop_r5_j3_carry_to_zero(cb, win[3], addend[3], sign_q, anc0, sc)
            r100_mod._apply_xor_spec(cb, addend[3], win[3]); cb.cx(sign_q, win[3])
            cb.x(win[1]); cb.cx(sign_q, win[1]); r100_mod._apply_xor_spec(cb, addend[1], win[1])
            cb.x(win[2]); cb.cx(sign_q, win[2]); r100_mod._apply_xor_spec(cb, addend[2], win[2])
            clean_floor = 0
            plan.append(("r5_k6_j34_fold", win, addend[1], addend[2], addend[3], addend[4], s16, s17, s18, anc0, sub_win, sub_add, sub_cin, sign_q, avail_clean, slices, debts, skip0))
            continue
        if r == 6:
            s15, s16, s17, s18 = stream1[15], stream1[16], stream1[17], stream1[18]; anc0 = anc_div1[0]
            r100_mod._emit_maj3_inv_into_zero(cb, sign_q, s16, s15, win[0])
            cb.cx(sign_q, win[1]); cb.x(win[1])
            _, d1_info, fl1, fq1 = r100_mod._carry_out_gen(cb, addend[1], win[1], ("w", win[0]), anc0, is_top=False)
            cb.x(win[1]); cb.cx(sign_q, win[1]); cb.cx(s16, win[1]); cb.cx(s15, win[1])
            cb.cx(sign_q, win[2]); cb.x(win[2])
            _, d2_info, fl2, fq2 = r100_mod._carry_out_gen(cb, addend[2], win[2], ("w", anc0), win[1], is_top=False)
            cb.x(win[2]); cb.cx(sign_q, win[2]); cb.cx(s17, win[2]); cb.cx(s15, win[2])
            cb.cx(sign_q, win[3]); cb.x(win[3])
            _, d3_info, fl3, fq3 = r100_mod._carry_out_gen(cb, addend[3], win[3], ("w", win[1]), win[2], is_top=False)
            cb.x(win[3]); cb.cx(sign_q, win[3]); cb.cx(s18, win[3]); cb.cx(s17, win[3]); cb.cx(s16, win[3]); cb.cx(s15, win[3])
            avail_clean = [win[3]] + list(anc_div1[1:])
            sub_win, sub_add, sub_cin = win[4:], addend[4:], ("w", win[2])
            slices, debts, skip0 = r100_mod._emit_gen_add_sliced_v4_fwd(cb, sub_win, sub_add, sub_cin, sign_q, avail_clean, sc, has_top_carry=True)
            cb.cx(s15, win[3]); cb.cx(s16, win[3]); cb.cx(s17, win[3]); cb.cx(s18, win[3]); cb.cx(sign_q, win[3]); cb.x(win[3])
            r100_mod._drop_carry_gen(cb, addend[3], ("w", win[1]), d3_info, fl3, fq3, sc)
            r100_mod._apply_xor_spec(cb, addend[3], win[3]); cb.cx(win[1], win[3]); cb.x(win[3]); cb.cx(sign_q, win[3])
            cb.cx(s15, win[2]); cb.cx(s17, win[2]); cb.cx(sign_q, win[2]); cb.x(win[2])
            r100_mod._drop_carry_gen(cb, addend[2], ("w", anc0), d2_info, fl2, fq2, sc)
            r100_mod._apply_xor_spec(cb, addend[2], win[2]); cb.cx(anc0, win[2]); cb.x(win[2]); cb.cx(sign_q, win[2])
            cb.cx(s15, win[1]); cb.cx(s16, win[1]); cb.cx(sign_q, win[1]); cb.x(win[1])
            r100_mod._drop_carry_gen(cb, addend[1], ("w", win[0]), d1_info, fl1, fq1, sc)
            r100_mod._apply_xor_spec(cb, addend[1], win[1]); cb.cx(win[0], win[1]); cb.x(win[1]); cb.cx(sign_q, win[1])
            r100_mod._drop_maj3_inv_to_zero(cb, sign_q, s16, s15, win[0], sc)
            cb.cx(s16, win[0]); cb.cx(s15, win[0]); clean_floor = 0
            plan.append(("r6_k6_j0123_fold", win, addend[1], addend[2], addend[3], s15, s16, s17, s18, anc0, sub_win, sub_add, sub_cin, sign_q, avail_clean, slices, debts, skip0))
            cb.cx(s16, s15); cb.cx(stream1[0], s15); s15_retired = True
            plan.append(("retire_s15_after_r6", stream1[0], s16, s15))
            continue
        if 7 <= r <= 14:
            assert s15_retired
            avail_clean = [stream1[15]] + list(anc_div1)
            slices, debts, skip0 = r100_mod._emit_gen_add_sliced_v4_fwd(cb, win, addend, cin_spec, sign_q, avail_clean, sc, has_top_carry=True)
            plan.append(("sliced_v4", r, win, addend, cin_spec, sign_q, avail_clean, slices, debts, skip0))
            if r == 14:
                if s15_const:
                    cb.x(stream1[15])
                for qv in s15_qs:
                    if qv is not stream1[16]:
                        cb.cx(qv, stream1[15])
                cb.cx(stream1[0], stream1[15])
                s15_retired = False
                plan.append(("restore_s15_after_r14", stream1[0], s15_qs, s15_const, stream1[15]))
            continue

        avail_clean = list(stream1[: min(lo, clean_floor)]) + list(anc_div1)
        clean_floor = min(clean_floor, lo)
        slices, debts, skip0 = r100_mod._emit_gen_add_sliced_v4_fwd(cb, win, addend, cin_spec, sign_q, avail_clean, sc, has_top_carry=True)
        plan.append(("sliced_v4", r, win, addend, cin_spec, sign_q, avail_clean, slices, debts, skip0))

    assert not s15_retired
    b_rem = list(cb.alloc_bits(n_rem))
    for k in range(n_rem):
        cb.hmr(stream1[k], b_rem[k])
    return {
        "plan": plan, "b_rem": b_rem, "n_rem": n_rem,
        "last_carry_only": (plan[-1][0] == "carry_only"),
        "stream1": list(stream1), "v7": list(v7), "anc_div1": list(anc_div1),
        "sh1": sh1, "d1": d1, "k_sc": k_sc, "r_tap1": r_tap1,
    }


def _div2_row_specs_r29(r: int, d2: int, tap2: int, v7: Sequence[Any], stream2: Sequence[Any], r_tap2: int):
    if r_tap2 == 13 and r == 13:
        return 1, [("w", v7[3]), ("w", v7[4]), ("w", v7[5]), ("w", v7[6]), 1], ("w", v7[2]), 5
    if r_tap2 == 13 and r in (14, 15, 16, 17):
        return m28._div2_row_specs_r28(r, d2, tap2, v7, stream2, 14)
    return m28._div2_row_specs_r28(r, d2, tap2, v7, stream2, r_tap2)


def _div2_r13_fwd(cb, stream2, v7, anc_div2, sc, *, r_tap2: int = 13, enable_v13_folds: bool = True):
    if r_tap2 != 13:
        return m28.emit_div2_r14_fwd(cb, stream2, v7, anc_div2, sc, r_tap2=r_tap2, enable_v13_folds=enable_v13_folds)
    d2, tap2, sh2 = 18, 7, 2; L2 = len(stream2); top2 = L2 - 1
    plan = []; clean_floor = sh2; win0_is_one = False; win1_is_one = False
    for r in range(18):
        sign_q = stream2[top2 - r]
        lo, addend, cin_spec, _ = _div2_row_specs_r29(r, d2, tap2, v7, stream2, r_tap2)
        W = len(addend); win = list(stream2[lo : lo + W + 1])
        if r == 17:
            avail_clean = list(anc_div2)
            r100._emit_carry_only_top(cb, win, addend, cin_spec, sign_q, avail_clean, sc)
            plan.append(("carry_only", r, win, addend, cin_spec, sign_q, avail_clean))
            continue
        if lo == 0 and clean_floor == 1 and win1_is_one and addend[0] == 1 and cin_spec == 0 and isinstance(addend[1], tuple) and addend[1][0] == "w":
            v0_q = addend[1][1]; cb.x(win[1]); avail_clean = [win[0], win[1]] + list(anc_div2)
            sub_win, sub_add, sub_cin = win[2:], addend[2:], ("w", v0_q)
            slices, debts, skip0 = r100._emit_gen_add_sliced_v4_fwd(cb, sub_win, sub_add, sub_cin, sign_q, avail_clean, sc, has_top_carry=True)
            cb.cx(v0_q, win[1]); cb.cx(sign_q, win[1]); cb.x(win[0])
            clean_floor = 0; win0_is_one = True; win1_is_one = False
            plan.append(("z0_z1_v0_vanish", r, win, v0_q, sub_win, sub_add, sub_cin, sign_q, avail_clean, slices, debts, skip0))
            continue
        if lo < clean_floor and addend[0] == 1 and cin_spec == 0:
            avail_clean = list(stream2[:clean_floor]) + list(anc_div2)
            sub_win, sub_add, sub_cin = win[1:], addend[1:], ("inv_w", sign_q)
            slices, debts, skip0 = r100._emit_gen_add_sliced_v4_fwd(cb, sub_win, sub_add, sub_cin, sign_q, avail_clean, sc, has_top_carry=True)
            cb.x(win[0]); clean_floor = lo
            if lo == 1: win1_is_one = True
            if lo == 0: win0_is_one = True
            plan.append(("z0_skip", r, win, sub_win, sub_add, sub_cin, sign_q, avail_clean, slices, debts, skip0))
            continue
        if lo == 0 and win0_is_one and isinstance(addend[0], tuple) and addend[0][0] == "w" and cin_spec == 1:
            v0_q = addend[0][1]; s10_q = stream2[10]; anc0 = anc_div2[0]
            cb.x(win[0]); cb.x(v0_q); cb.x(sign_q); cb.ccx(v0_q, sign_q, win[0]); cb.x(sign_q); cb.x(v0_q); cb.x(win[0])
            cb.cx(sign_q, win[1]); cb.x(win[1])
            _, d1_info, fl1, fq1 = r100._carry_out_gen(cb, addend[1], win[1], ("w", win[0]), anc0, is_top=False)
            cb.x(win[1]); cb.cx(sign_q, win[1]); cb.cx(s10_q, win[1]); cb.cx(v0_q, win[1])
            avail_clean = [win[1]] + list(anc_div2[1:])
            sub_win, sub_add, sub_cin = win[2:], addend[2:], ("w", anc0)
            slices, debts, skip0 = r100._emit_gen_add_sliced_v4_fwd(cb, sub_win, sub_add, sub_cin, sign_q, avail_clean, sc, has_top_carry=True)
            cb.cx(v0_q, win[1]); cb.cx(s10_q, win[1]); cb.cx(sign_q, win[1]); cb.x(win[1])
            r100._drop_carry_gen(cb, addend[1], ("w", win[0]), d1_info, fl1, fq1, sc)
            r100._apply_xor_spec(cb, addend[1], win[1]); cb.cx(win[0], win[1]); cb.x(win[1]); cb.cx(sign_q, win[1])
            cb.x(win[0]); cb.hmr(win[0], sc)
            with r100._cond(cb, sc):
                cb.x(v0_q); cb.x(sign_q); cb.cz(v0_q, sign_q); cb.x(sign_q); cb.x(v0_q)
            cb.cx(v0_q, win[0]); win0_is_one = False
            plan.append(("z1_v0_j1_fold", r, win, v0_q, s10_q, addend[1], anc0, sub_win, sub_add, sub_cin, sign_q, avail_clean, slices, debts, skip0))
            continue
        if enable_v13_folds and r in (12,) and (W - 1) > len(anc_div2):
            v_in = v7[r - 12]; v_out = v7[r - 11]
            cb.cx(v_in, win[0])
            r100._emit_maj3_affine_into_zero(cb, sign_q, (v_in,), 0, addend[0], cin_spec, win[0])
            avail_clean = list(anc_div2)
            sub_win, sub_add, sub_cin = win[1:], addend[1:], ("w", win[0])
            slices, debts, skip0 = r100._emit_gen_add_sliced_v4_fwd(cb, sub_win, sub_add, sub_cin, sign_q, avail_clean, sc, has_top_carry=True)
            r100._drop_maj3_affine_to_zero(cb, sign_q, (v_in,), 0, addend[0], cin_spec, win[0], sc)
            cb.cx(v_out, win[0]); win0_is_one = False; win1_is_one = False; clean_floor = 0
            plan.append(("div2_affine_j0_fold", r, win, v_in, v_out, addend[0], cin_spec, sub_win, sub_add, sub_cin, sign_q, avail_clean, slices, debts, skip0))
            continue
        if lo == 0: win0_is_one = False
        if lo <= 1: win1_is_one = False
        clean_floor = min(clean_floor, lo)
        avail_clean = list(stream2[:clean_floor]) + list(anc_div2)
        slices, debts, skip0 = r100._emit_gen_add_sliced_v4_fwd(cb, win, addend, cin_spec, sign_q, avail_clean, sc, has_top_carry=True)
        plan.append(("sliced_v4", r, win, addend, cin_spec, sign_q, avail_clean, slices, debts, skip0))
    rem2_xors = []
    for r in range(16, -1, -1):
        lo, addend, cin_spec, _ = _div2_row_specs_r29(r, d2, tap2, v7, stream2, r_tap2)
        if lo >= 1: continue
        r100._apply_xor_spec(cb, addend[0], stream2[0])
        r100._apply_xor_spec(cb, cin_spec, stream2[0])
        rem2_xors.append((addend[0], cin_spec))
    return {"plan": plan, "rem2_xors": rem2_xors, "stream2": list(stream2), "v7": list(v7), "anc_div2": list(anc_div2), "d2": d2, "tap2": tap2, "r_tap2": r_tap2}


def _div2_r13_undo(cb, meta: Dict[str, Any], sc: Any, m_q27=None) -> None:
    if meta["r_tap2"] != 13:
        m28.emit_div2_r14_undo(cb, meta, sc, m_q27=m_q27)
        return
    assert m_q27 is not None
    stream2 = meta["stream2"]; v7 = meta["v7"]; anc_div2 = list(meta["anc_div2"])
    d2, tap2, r_tap2 = meta["d2"], meta["tap2"], meta["r_tap2"]
    top2 = len(stream2) - 1
    known_const = [0, 0]
    for r in range(13):
        sign_q = stream2[top2 - r]
        lo, addend, cin_spec, _ = _div2_row_specs_r29(r, d2, tap2, v7, stream2, r_tap2)
        if lo >= 2: continue
        hi_slice = min(lo + len(addend) - 1, 1); w_slice = hi_slice - lo + 1
        win_rem = list(stream2[lo : hi_slice + 1]); add_rem = addend[:w_slice]
        if lo < 2 and known_const[lo] in (0, 1) and add_rem[0] == 1 and cin_spec == 0:
            c0 = known_const[lo]
            if w_slice == 1: cb.x(win_rem[0])
            else:
                sub_win = win_rem[1:]; sub_add = add_rem[1:]
                sub_cin = ("inv_w", sign_q) if c0 == 0 else ("w", sign_q)
                r100._apply_xor_spec(cb, sub_add[0], sub_win[0]); r100._apply_xor_spec(cb, sub_cin, sub_win[0]); cb.x(win_rem[0])
            known_const[lo] = 1 - c0
            for idx in range(lo + 1, hi_slice + 1): known_const[idx] = None
            continue
        for idx in range(lo, hi_slice + 1): known_const[idx] = None
        if w_slice == 1:
            r100._apply_xor_spec(cb, add_rem[0], win_rem[0]); r100._apply_xor_spec(cb, cin_spec, win_rem[0])
        else:
            r100._emit_mod2w_gidney_lowanc(cb, win_rem, add_rem, cin_spec, sign_q, anc_div2, sc)

    def _row2(r: int):
        lo, addend, cin_spec, _ = _div2_row_specs_r29(r, d2, tap2, v7, stream2, r_tap2)
        return stream2[top2 - r], list(stream2[lo : lo + len(addend) + 1]), addend, cin_spec

    sign13, win13, add13, cin13 = _row2(13)
    sign14, win14, add14, cin14 = _row2(14)
    sign15, win15, add15, cin15 = _row2(15)
    sign16, win16, add16, cin16 = _row2(16)
    sign17, win17, add17, cin17 = _row2(17)
    A = anc_div2
    # r=13..16 ALL have lo=1 -> pure XOR in REM2_RECON!
    for w_, a_, c_ in ((win13, add13, cin13), (win14, add14, cin14), (win15, add15, cin15), (win16, add16, cin16)):
        r100._apply_xor_spec(cb, a_[0], w_[0]); r100._apply_xor_spec(cb, c_, w_[0])
    with r100._cond(cb, m_q27): cb.z(stream2[1])
    r100._emit_carry_only_top(cb, win17, add17, cin17, sign17, A, sc)
    r100._emit_gen_add_sliced_v4_undo(cb, win16, add16, cin16, sign16, A, [1], [], False, sc, has_top_carry=True)
    r100._emit_gen_add_sliced_v4_undo(cb, win15, add15, cin15, sign15, A, [2], [], False, sc, has_top_carry=True)
    r100._emit_gen_add_sliced_v4_undo(cb, win14, add14, cin14, sign14, A, [3], [], False, sc, has_top_carry=True)
    # r=13 has W=5 (4 inner carries + 1 top carry -> slices=[4] fits A of size 4!)
    r100._emit_gen_add_sliced_v4_undo(cb, win13, add13, cin13, sign13, A, [4], [], False, sc, has_top_carry=True)
    fused_rows = {13, 14, 15, 16, 17}

    for entry in reversed(meta["plan"]):
        kind, r_idx = entry[0], entry[1]
        if r_idx in fused_rows: continue
        if kind == "carry_only":
            _, _, win, addend, cin_spec, sign_q, avail_clean = entry
            r100._emit_carry_only_top(cb, win, addend, cin_spec, sign_q, avail_clean, sc)
        elif kind == "z0_z1_v0_vanish":
            _, _, win, v0_q, sub_win, sub_add, sub_cin, sign_q, avail_clean, slices, debts, skip0 = entry
            cb.x(win[0]); cb.cx(sign_q, win[1]); cb.cx(v0_q, win[1])
            r100._emit_gen_add_sliced_v4_undo(cb, sub_win, sub_add, sub_cin, sign_q, avail_clean, slices, debts, skip0, sc, has_top_carry=True)
            cb.x(win[1])
        elif kind == "z0_skip":
            _, _, win, sub_win, sub_add, sub_cin, sign_q, avail_clean, slices, debts, skip0 = entry
            cb.x(win[0])
            r100._emit_gen_add_sliced_v4_undo(cb, sub_win, sub_add, sub_cin, sign_q, avail_clean, slices, debts, skip0, sc, has_top_carry=True)
        elif kind == "z1_v0_j1_fold":
            _, _, win, v0_q, s10_q, add1, anc0, sub_win, sub_add, sub_cin, sign_q, avail_clean, slices, debts, skip0 = entry
            cb.cx(v0_q, win[0]); cb.x(v0_q); cb.x(sign_q); cb.ccx(v0_q, sign_q, win[0]); cb.x(sign_q); cb.x(v0_q); cb.x(win[0])
            cb.cx(sign_q, win[1]); cb.x(win[1]); cb.cx(win[0], win[1]); r100._apply_xor_spec(cb, add1, win[1])
            _, d1_u, fl1_u, fq1_u = r100._carry_out_gen(cb, add1, win[1], ("w", win[0]), anc0, is_top=False)
            cb.x(win[1]); cb.cx(sign_q, win[1]); cb.cx(s10_q, win[1]); cb.cx(v0_q, win[1])
            r100._emit_gen_add_sliced_v4_undo(cb, sub_win, sub_add, sub_cin, sign_q, avail_clean, slices, debts, skip0, sc, has_top_carry=True)
            cb.cx(v0_q, win[1]); cb.cx(s10_q, win[1]); cb.cx(sign_q, win[1]); cb.x(win[1])
            r100._drop_carry_gen(cb, add1, ("w", win[0]), d1_u, fl1_u, fq1_u, sc)
            cb.x(win[1]); cb.cx(sign_q, win[1]); cb.x(win[0]); cb.hmr(win[0], sc)
            with r100._cond(cb, sc): cb.x(v0_q); cb.x(sign_q); cb.cz(v0_q, sign_q); cb.x(sign_q); cb.x(v0_q)
            cb.x(win[0])
        elif kind == "div2_affine_j0_fold":
            _, _, win, v_in, v_out, add0, cin0, sub_win, sub_add, sub_cin, sign_q, avail_clean, slices, debts, skip0 = entry
            cb.cx(v_out, win[0])
            r100._emit_maj3_affine_into_zero(cb, sign_q, (v_in,), 0, add0, cin0, win[0])
            r100._emit_gen_add_sliced_v4_undo(cb, sub_win, sub_add, sub_cin, sign_q, avail_clean, slices, debts, skip0, sc, has_top_carry=True)
            r100._drop_maj3_affine_to_zero(cb, sign_q, (v_in,), 0, add0, cin0, win[0], sc)
            cb.cx(v_in, win[0])
        elif kind == "sliced_v4":
            _, _, win, addend, cin_spec, sign_q, avail_clean, slices, debts, skip0 = entry
            r100._emit_gen_add_sliced_v4_undo(cb, win, addend, cin_spec, sign_q, avail_clean, slices, debts, skip0, sc, has_top_carry=True)


def emit_fe_m7_u19_r29_fwd(cb, r71_mod, X, s4, anc, sc, *, r_tap1: int = 12, r_tap2: int = 13, drop_q27: bool = True):
    r100_mod = r71_mod.r100
    r100_mod.emit_norm_22b_crt_s4_noswap_q36(cb, X, s4, anc[:8], sc, inverse=False)
    r100_mod.emit_root_k9_direct_top(cb, X, anc[:9], sc, B=22, K=9, inverse=False)
    v7 = list(X[15:22]); stream1 = list(anc[0:6]) + list(X[0:15]); anc_div = list(anc[6:10])
    m1 = _div1_r09_fwd(cb, r100_mod, stream1, v7, anc_div, sc, sh1=6, d1=17, k_sc=6, r_tap1=r_tap1)
    q1_raw = list(stream1[3:21])
    for q in q1_raw[:-1]: cb.x(q)
    se_w = stream1[2]; cb.cx(q1_raw[-1], se_w)
    stream2 = [stream1[0], stream1[1]] + q1_raw + [se_w]
    m2 = _div2_r13_fwd(cb, stream2, v7, anc_div, sc, r_tap2=r_tap2)
    m_q27 = None
    if drop_q27:
        m_q27 = cb.alloc_bits(1)[0]; cb.hmr(stream2[1], m_q27)
        clean_exit = [stream2[0], stream2[1]] + list(anc_div)
    else:
        clean_exit = [stream2[0]] + list(anc_div)
    return {
        "X": list(X), "s4": list(s4), "v7": v7, "anc": list(anc),
        "stream1": stream1, "stream2": stream2, "anc_div": anc_div,
        "q1_raw": q1_raw, "se_w": se_w, "u19": list(stream2[2:21]),
        "m1": m1, "m2": m2, "drop_q27": drop_q27, "m_q27": m_q27, "clean_anc_exit": clean_exit,
    }


def emit_fe_m7_u19_r29_undo(cb, r71_mod, meta, sc):
    r100_mod = r71_mod.r100
    _div2_r13_undo(cb, meta["m2"], sc, m_q27=meta["m_q27"])
    cb.cx(meta["q1_raw"][-1], meta["se_w"])
    for q in meta["q1_raw"][:-1]: cb.x(q)
    m24.emit_div1_r11_undo(cb, r100_mod, meta["m1"], sc)
    r100_mod.emit_root_k9_direct_top(cb, meta["X"], meta["anc"][:9], sc, B=22, K=9, inverse=True)
    r100_mod.emit_norm_22b_crt_s4_noswap_q36(cb, meta["X"], meta["s4"], meta["anc"][:8], sc, inverse=True)


def run_bench_and_m1(label: str, r_tap1: int, r_tap2: int, n_shots: int = 256):
    t0 = time.time(); xs = m21._make_inputs(n_shots)
    exp_s4, exp_v7, exp_u19 = sim_fe_m7_u19_r29_vec(xs, r_tap1=r_tap1, r_tap2=r_tap2)
    init = np.zeros((36, n_shots), dtype=np.uint8)
    for b in range(22): init[b, :] = (xs >> b) & 1

    # Standalone FWD
    cb_f = km.CircuitBuilder(); qs_f = cb_f.alloc_qubits(36); sc_f = cb_f.alloc_bits(1)[0]
    meta_f = emit_fe_m7_u19_r29_fwd(cb_f, r71, qs_f[:22], qs_f[22:26], qs_f[26:36], sc_f, r_tap1=r_tap1, r_tap2=r_tap2)
    sim_f = km.Simulator(batch_size=n_shots, counting_operations=True, seed=42)
    sim_f.write_across_shots(qs_f, init); sim_f.do(cb_f.finish_circuit())
    op_f = _read_op_stats(sim_f); out_f = np.asarray(sim_f.read_across_shots(qs_f), dtype=np.int64)
    q2i = {q: i for i, q in enumerate(qs_f)}
    err_s4 = int(np.sum(sum(out_f[q2i[q]] << b for b, q in enumerate(meta_f["s4"])) != exp_s4))
    err_v7 = int(np.sum(sum(out_f[q2i[q]] << b for b, q in enumerate(meta_f["v7"])) != exp_v7))
    err_u19 = int(np.sum(sum(out_f[q2i[q]] << b for b, q in enumerate(meta_f["u19"])) != exp_u19))
    err_anc_f = int(np.sum(out_f[[q2i[q] for q in meta_f["clean_anc_exit"]]] != 0))

    # Standalone RT + kmb audit
    cb_rt = km.CircuitBuilder(); qs_rt = cb_rt.alloc_qubits(36); sc_rt = cb_rt.alloc_bits(1)[0]
    meta_rt = emit_fe_m7_u19_r29_fwd(cb_rt, r71, qs_rt[:22], qs_rt[22:26], qs_rt[26:36], sc_rt, r_tap1=r_tap1, r_tap2=r_tap2)
    emit_fe_m7_u19_r29_undo(cb_rt, r71, meta_rt, sc_rt)
    circ_rt = cb_rt.finish_circuit()
    kmb_tmp = OUT_DIR / f"_tmp_{label}.kmb"; circ_rt.to_file(str(kmb_tmp))
    kmb_audit = m21._audit_kmb_text(kmb_tmp); kmb_tmp.unlink(missing_ok=True)
    sim_rt = km.Simulator(batch_size=n_shots, counting_operations=True, seed=42)
    sim_rt.write_across_shots(qs_rt, init); sim_rt.do(circ_rt)
    op_rt = _read_op_stats(sim_rt); out_rt = np.asarray(sim_rt.read_across_shots(qs_rt), dtype=np.int64)
    q2i_rt = {q: i for i, q in enumerate(qs_rt)}
    err_x = int(np.sum(sum(out_rt[q2i_rt[qs_rt[b]]] << b for b in range(22)) != xs))
    err_anc_u = int(np.sum(out_rt[22:] != 0))
    n_ph_err, max_dph = m21._check_phase(sim_rt, n_shots)

    # Full M1 contract: FE->H1->BM->BM_U->H1_U->FE_U
    comp = DeferredHMRCompiler(36); cb = comp.cb; qs = list(comp.qs); q2i_m = {q: i for i, q in enumerate(qs)}
    sc = cb.alloc_bits(1)[0]
    fe_meta = emit_fe_m7_u19_r29_fwd(cb, r71, qs[:22], qs[22:26], qs[26:36], sc, r_tap1=r_tap1, r_tap2=r_tap2)
    v7_qs, u19_qs, clean6_qs = list(fe_meta["v7"]), list(fe_meta["u19"]), list(fe_meta["clean_anc_exit"])
    u18_qs = list(u19_qs[1:19])
    h1_rec = h1_m23.emit_h1_m7_u18_fwd(cb, v7_qs, u18_qs, clean6_qs, b_sq=10, d_width=7, include_d3=True)
    cb.x(u19_qs[18]); comp.flush_all()
    rec = bm_fx.emit_bm_m7_u19_q36_fwd(comp, [q2i_m[q] for q in v7_qs], [q2i_m[q] for q in u19_qs], [q2i_m[q] for q in clean6_qs], a_init=1)
    bm_fx.emit_bm_m7_u19_q36_undo_fixed(comp, rec)
    comp.flush_all(); cb.x(u19_qs[18])
    h1_m23.emit_h1_m7_u18_undo(cb, v7_qs, u18_qs, clean6_qs, h1_rec)
    emit_fe_m7_u19_r29_undo(cb, r71, fe_meta, sc)
    circ_m, _ = comp.finish()
    init_b = init.astype(np.bool_)
    sim_m = km.Simulator(batch_size=n_shots, counting_operations=False, seed=42)
    sim_m.write_across_shots(qs, init_b); sim_m.do(circ_m)
    out_m = sim_m.read_across_shots(qs)
    m1_err_x = int(np.count_nonzero((out_m[:22] != init_b[:22]).any(axis=0)))
    m1_err_anc = int(np.count_nonzero(out_m[22:].any(axis=0)))
    m1_ph_err, m1_max_dph = m21._check_phase(sim_m, n_shots)

    f_tdyn = round(float(op_f.get("num_toffoli_like", 0) + op_f.get("num_t_like", 0)) / n_shots, 3)
    rt_tdyn = round(float(op_rt.get("num_toffoli_like", 0) + op_rt.get("num_t_like", 0)) / n_shots, 3)
    row = {
        "label": label, "n_q": 36, "r_tap1": r_tap1, "r_tap2": r_tap2,
        "C_out": len(meta_f["clean_anc_exit"]),
        "F_tdyn": f_tdyn, "U_tdyn": round(rt_tdyn - f_tdyn, 3), "RT_tdyn": rt_tdyn,
        "SWAP": op_rt.get("num_swap", 0), "R": op_rt.get("num_reset", 0),
        "kmb_sci": kmb_audit["sci_count"], "kmb_dup": kmb_audit["dup_count"],
        "err_s4": err_s4, "err_v7": err_v7, "err_u19_vec": err_u19,
        "err_anc_f": err_anc_f, "err_x": err_x, "err_anc_u": err_anc_u,
        "n_ph_err": n_ph_err, "max_dph_mod2": max_dph,
        "m1_err_x": m1_err_x, "m1_err_anc": m1_err_anc, "m1_ph_err": m1_ph_err, "m1_max_dph": m1_max_dph,
        "elapsed_s": round(time.time() - t0, 2),
    }
    print(json.dumps(row), flush=True)
    return row


def run_3stage_audit():
    print("\n=== M4-R29 Task 2: Full 3,133,449-Input 3-Stage Audit (FE -> XOR(1<<18) -> H1(d_r302+0) -> BM) ===", flush=True)
    cfgs = [
        ("u19_t12_r17", 12, 17),
        ("u19_t12_r14", 12, 14),
        ("u19_t11_r14", 11, 14),
        ("u19_t10_r14", 10, 14),
        ("u19_t12_r13", 12, 13),
        ("u19_t09_r14", 9, 14),
    ]
    h1_orac = h1_nw.h1_orac
    stats = {
        lbl: {
            "h1_wraps": 0, "h1_underflows": 0, "bm_flr_lt_2p25": 0, "bm_vec_lt_2p25": 0,
            "w26_err_max": 0, "w26_err_sq": 0.0, "w26_err_hist": {},
            "n": 0, "w26_abs_samples": [],
        }
        for lbl, _, _ in cfgs
    }
    two25 = 1 << 25
    t0 = time.time()
    for lo in range(4, 3_133_453, 400_000):
        xs = np.arange(lo, min(lo + 400_000, 3_133_453), dtype=np.int64)
        _, v7_ref, u19_ref = sim_fe_m7_u19_r29_vec(xs, r_tap1=99, r_tap2=99)
        u19_ref_x = u19_ref ^ (1 << 18)
        u19_ref_h1 = h1_nw.sim_h1_m7_u19_nowrap_vec(u19_ref_x)
        w26_ideal = bm_opt.w26_m7_u19_floor(v7_ref, u19_ref_h1, offset_binary=True)

        for lbl, rt1, rt2 in cfgs:
            _, v7, u19 = sim_fe_m7_u19_r29_vec(xs, r_tap1=rt1, r_tap2=rt2)
            u19_x = u19 ^ (1 << 18)
            sgn = (u19_x >> 18) & 1
            u18 = u19_x & 0x3FFFF
            hi10 = (u18 >> 8) & 1023
            d_val = h1_orac.compute_d_r302(sgn, hi10, "sp2_chmaj_v2")
            tot = u18 + d_val
            s = stats[lbl]
            s["h1_wraps"] += int(np.sum(tot >= (1 << 18)))
            s["h1_underflows"] += int(np.sum(tot < 0))
            u19_h1 = (sgn << 18) | (tot & 0x3FFFF)
            w26_flr = bm_opt.w26_m7_u19_floor(v7, u19_h1, offset_binary=True)
            s["bm_flr_lt_2p25"] += int(np.sum(w26_flr < two25))
            w26_vec = bm_opt.sim_bm_m7_u19_vec(v7, u19_h1, offset_binary=True)
            s["bm_vec_lt_2p25"] += int(np.sum(w26_vec < two25))
            err = np.abs(w26_vec - w26_ideal)
            s["w26_err_max"] = max(s["w26_err_max"], int(err.max()))
            s["w26_err_sq"] += float(np.sum(err.astype(np.float64) ** 2))
            vals, cnts = np.unique(err, return_counts=True)
            for v, c in zip(vals.tolist(), cnts.tolist()):
                s["w26_err_hist"][v] = s["w26_err_hist"].get(v, 0) + int(c)
            s["n"] += len(xs)
        print(f"  chunk {lo}..{min(lo+400_000, 3_133_453)-1} done ({time.time()-t0:.1f}s)", flush=True)

    rows = []
    for lbl, rt1, rt2 in cfgs:
        s = stats[lbl]
        n = s["n"]
        # Exact 99.99% quantile from histogram
        target_idx = int(np.ceil(0.9999 * n))
        cum = 0
        q9999 = 0
        for k in sorted(s["w26_err_hist"].keys()):
            cum += s["w26_err_hist"][k]
            if cum >= target_idx:
                q9999 = k
                break
        rec = {
            "label": lbl, "r_tap1": rt1, "r_tap2": rt2, "n_inputs": n,
            "n_h1_wraps": s["h1_wraps"],
            "n_h1_underflows": s["h1_underflows"],
            "n_bm_flr_lt_2p25": s["bm_flr_lt_2p25"],
            "n_bm_vec_lt_2p25": s["bm_vec_lt_2p25"],
            "w26_err_max": s["w26_err_max"],
            "w26_err_rms": round(float(np.sqrt(s["w26_err_sq"] / n)), 6),
            "w26_err_q9999": q9999,
        }
        print("AUDIT3:", json.dumps(rec), flush=True)
        rows.append(rec)
    return rows


def main():
    print("=== M4-R29 Task 1: Silicon-Emit & Full M1-Contract Verify u19_t12_r13 & u19_t09_r14 ===", flush=True)
    runs = [
        run_bench_and_m1("u19_t12_r13", 12, 13),
        run_bench_and_m1("u19_t09_r14", 9, 14),
    ]
    audit3 = run_3stage_audit()
    summary = {
        "mission": "M4-R29",
        "script": "fe_m7_ymid_u19_q36_c6_r29_km.py",
        "runs": runs,
        "audit_3stage_3m": audit3,
    }
    (OUT_DIR / "summary_m4_r29_r13_t09_and_3stage_audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("Saved summary_m4_r29_r13_t09_and_3stage_audit.json", flush=True)


if __name__ == "__main__":
    main()
