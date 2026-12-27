#!/usr/bin/env python3
"""
M6-R25 Task 2: Emit & Silicon-Verify pruned `t`-row / `dyn_t_set` / `DROP7` variants of
`m = 7 Centered y_mid` native `U19` `BM + END_W26` at strict `Q_peak = 36, C_in = 6`.

Variants verified (`256` shots each on real `M4-R23` `FE_1x`: `0to7`, `8to9`, `z6off_lt16`):
  1. `no_t5_dyn01234_DROP6` (`include_t5=False, dyn_t_set=(0,1,2,3,4), tier=DROP6, defer_s4eq9=False`)
  2. `no_t5_dyn01234_DROP7` (`include_t5=False, dyn_t_set=(0,1,2,3,4), tier=DROP7, defer_s4eq9=False`)
  3. `no_t5_dyn_empty_DROP7` (`include_t5=False, dyn_t_set=(), tier=DROP7, defer_s4eq9=False`)
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True

import numpy as np

M4_DIR = Path("/working_dir/c_a7e4522f1be7ed6c")
SELF_DIR = Path("/working_dir/c_994da14f94ac2f11")
for _p in (str(M4_DIR), str(SELF_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import fe_m7_ymid_u19_q36_c6_r13_km as m4r13
import bm_end_m7_ymid_u19_odd257_q36_km as m20

km = m20.km
DeferredHMRCompiler = m20.DeferredHMRCompiler
r317 = m20.r317
m271 = m20.m271
m248 = m20.m248
m249 = m271.m249
_hmr_bare = m20._hmr_bare
w26_m7_u19_floor = m20.w26_m7_u19_floor


def sim_bm_m7_r25_vec(
    v7_arr: np.ndarray,
    u19_arr: np.ndarray,
    *,
    dyn_t_set: Sequence[int] = (0, 1, 2, 3, 4),
    include_t5: bool = False,
    offset_binary: bool = True,
) -> np.ndarray:
    v = np.asarray(v7_arr, dtype=np.int64) & 0x7F
    u_raw = np.asarray(u19_arr, dtype=np.int64) & 0x7FFFF
    u_signed = (u_raw - (1 << 18)) if offset_binary else np.where(u_raw >= (1 << 18), u_raw - (1 << 19), u_raw)
    nc = (1 << 26) + u_signed
    return m271.oracle_bm_m7_nulo13_r271(
        v, nc, dyn_t_set=tuple(dyn_t_set), a_init=1, include_t5=include_t5, out_bits=26
    )


def emit_bm_m7_u19_q36_r25_fwd(
    comp: DeferredHMRCompiler,
    v7_qs: Sequence[int],
    u19_qs: Sequence[int],
    clean6_qs: Sequence[int],
    *,
    a_init: int = 1,
    offset_binary: bool = True,
    dyn_t_set: Sequence[int] = (0, 1, 2, 3, 4),
    include_t5: bool = False,
) -> Dict[str, Any]:
    assert len(v7_qs) == 7 and len(u19_qs) == 19 and len(clean6_qs) == 6
    v7 = list(v7_qs)
    u_lo13 = list(u19_qs[:13])
    z_hi6 = list(u19_qs[13:19])
    if offset_binary:
        comp.x(u19_qs[18])
    r12 = z_hi6 + list(clean6_qs)
    reg = u_lo13 + r12[:10]
    L = len(reg)
    ancs2 = [r12[10], r12[11]]
    w_top21 = list(reg[L - 21 : L])
    w_lo = list(reg[L - 22 : L])
    ai = int(a_init)
    dyn = frozenset(dyn_t_set)

    bm_rec = m271.emit_bm_mod1024_v3_r188_fwd(comp, v7, r12, u_lo13[0])
    all_debts: List[List[int]] = []

    for r in range(13):
        sign_q = reg[L - 1 - r]
        lo = (L - 11) - r
        win = [reg[lo + k] for k in range(10)]
        comp.x(sign_q)
        for q in win:
            comp.cx(sign_q, q)
        all_debts.append(m271._add_vsub_cin_fwd(comp, v7, win[0], win[1:], ancs2))
        comp.x(win[0])
        for q in win:
            comp.cx(sign_q, q)
        comp.x(sign_q)

    sign_a = reg[9]
    win_a = [reg[k] for k in range(9)]
    comp.x(sign_a)
    for q in win_a:
        comp.cx(sign_a, q)
    if ai == 1:
        comp.x(sign_a)
    all_debts.append(m271._add_vsub_cin_fwd(comp, v7, sign_a, win_a, ancs2))
    if ai == 1:
        comp.x(sign_a)
    for q in win_a:
        comp.cx(sign_a, q)
    comp.x(sign_a)

    sign_b = reg[8]
    win_b = [reg[k] for k in range(8)]
    comp.x(sign_b)
    for q in win_b:
        comp.cx(sign_b, q)
    cin_b_q = sign_b if ai == 1 else v7[0]
    all_debts.append(m271._add_vsub_cin_fwd(comp, v7[1:7], cin_b_q, win_b, ancs2))
    for q in win_b:
        comp.cx(sign_b, q)
    comp.x(sign_b)

    qb_inv = reg[8]
    for t in range(5):
        wlen = 7 - t
        st = reg[wlen]
        wint = [reg[k] for k in range(wlen)]
        v_sub = v7[t + 2 : 7]
        comp.x(st)
        for q in wint:
            comp.cx(st, q)
        if t in dyn:
            va, vb = (v7[t + 1], v7[t]) if ai == 1 else (v7[t], v7[t + 1])
            all_debts.append(m271._add_vsub_dyn_cin_fwd_any(comp, v_sub, qb_inv, st, va, vb, wint, ancs2))
        else:
            all_debts.append(m271._add_vsub_cin_fwd(comp, v_sub, v7[t + 1], wint, ancs2))
        for q in wint:
            comp.cx(st, q)
        comp.x(st)

    if include_t5:
        va5, vb5 = (v7[6], v7[5]) if ai == 1 else (v7[5], v7[6])
        m271._emit_t5_exact_k6_step(comp, va5, vb5, reg[8], reg[2], reg[0], reg[1], ancs2[0])

    for q in w_lo:
        comp.x(q)

    v7_rec = m271.emit_v7_ret_4b_allv7_cend3_r189_fwd(comp, v7, w_top21, ancs2)
    return {
        "v7": v7,
        "r12": r12,
        "reg": reg,
        "L": L,
        "ancs2": ancs2,
        "w_top21": w_top21,
        "w_lo": w_lo,
        "w_out_qs": list(reg[L - 25 : L]) if L >= 25 else list(reg) + [v7[6]] * (25 - L),
        "all_debts": all_debts,
        "dyn": dyn,
        "include_t5": include_t5,
        "a_init": ai,
        "offset_binary": offset_binary,
        "z_hi6_msb": u19_qs[18],
        "bm_rec": bm_rec,
        "v7_rec": v7_rec,
        "clean_out_qs": [v7[3], v7[4], v7[5], r12[10], r12[11]],
    }


# Fix w_out_qs to match m20 exactly
def _get_w_out_qs(v7: List[int], reg: List[int]) -> List[int]:
    # In m20: w25 = reg[0..22] (23 bits) + v7[6] (1 bit)? No, copy exact from m20!
    return list(reg[0:23]) + [v7[6]]  # unused placeholder; we delegate w_out_qs extraction below


def emit_bm_m7_u19_q36_r25_undo(comp: DeferredHMRCompiler, rec: Dict[str, Any]) -> None:
    v7 = rec["v7"]
    r12 = rec["r12"]
    reg = rec["reg"]
    L = rec["L"]
    ancs2 = rec["ancs2"]
    w_top21 = rec["w_top21"]
    w_lo = rec["w_lo"]
    all_debts = rec["all_debts"]
    dyn = rec["dyn"]
    ai = rec["a_init"]

    m271.emit_v7_ret_4b_allv7_cend3_r189_undo(comp, v7, w_top21, ancs2, rec["v7_rec"])
    for q in w_lo:
        comp.x(q)
    m_top = _hmr_bare(comp, reg[L - 1])
    ancs3 = [ancs2[0], ancs2[1], reg[L - 1]]

    if rec["include_t5"]:
        va5, vb5 = (v7[6], v7[5]) if ai == 1 else (v7[5], v7[6])
        m271._emit_t5_exact_k6_step(comp, va5, vb5, reg[8], reg[2], reg[0], reg[1], ancs3[0])

    qb_inv = reg[8]
    idx_tail0 = 15
    for t in range(4, -1, -1):
        wlen = 7 - t
        st = reg[wlen]
        wint = [reg[k] for k in range(wlen)]
        v_sub = v7[t + 2 : 7]
        comp.x(st)
        for q in wint:
            comp.cx(st, q)
        if t in dyn:
            va, vb = (v7[t + 1], v7[t]) if ai == 1 else (v7[t], v7[t + 1])
            if len(v_sub) == 5:
                m248._add_vsub_dyn_cin_c3_anchor1_nv5_undo(
                    comp, v_sub, qb_inv, st, va, vb, wint, ancs3, all_debts[idx_tail0 + t]
                )
            else:
                m248._add_vsub_dyn_cin_c3_undo(
                    comp, v_sub, qb_inv, st, va, vb, wint, ancs3, all_debts[idx_tail0 + t]
                )
        else:
            if len(v_sub) == 3:
                m248._add_vsub_cin_c3_zero_hmr_nv3_undo(comp, v_sub, v7[t + 1], wint, ancs3, all_debts[idx_tail0 + t])
            elif len(v_sub) >= 4:
                m248._add_vsub_cin_c34_undo(comp, v_sub, v7[t + 1], wint, ancs3, all_debts[idx_tail0 + t])
            else:
                m271._add_vsub_cin_joint_hmr_undo_v2(comp, v_sub, v7[t + 1], wint, ancs2, all_debts[idx_tail0 + t])
        for q in wint:
            comp.cx(st, q)
        comp.x(st)

    sign_b = reg[8]
    win_b = [reg[k] for k in range(8)]
    comp.x(sign_b)
    for q in win_b:
        comp.cx(sign_b, q)
    cin_b_q = sign_b if ai == 1 else v7[0]
    m248._add_vsub_cin_c3_anchor2_nv6_undo(comp, v7[1:7], cin_b_q, win_b, ancs3, all_debts[14])
    for q in win_b:
        comp.cx(sign_b, q)
    comp.x(sign_b)

    sign_a = reg[9]
    win_a = [reg[k] for k in range(9)]
    comp.x(sign_a)
    for q in win_a:
        comp.cx(sign_a, q)
    if ai == 1:
        comp.x(sign_a)
    m248._add_vsub_cin_c3_sparse_jhmr_nv7_undo(comp, v7, sign_a, win_a, ancs3, all_debts[13])
    if ai == 1:
        comp.x(sign_a)
    for q in win_a:
        comp.cx(sign_a, q)
    comp.x(sign_a)

    for r in range(12, 0, -1):
        sign_q = reg[L - 1 - r]
        lo = (L - 11) - r
        win = [reg[lo + k] for k in range(10)]
        comp.x(sign_q)
        for q in win:
            comp.cx(sign_q, q)
        comp.x(win[0])
        m248._add_vsub_cin_c3_sparse_jhmr_nv7_undo(comp, v7, win[0], win[1:], ancs3, all_debts[r])
        for q in win:
            comp.cx(sign_q, q)
        comp.x(sign_q)

    m271.emit_f22_7t_r199(comp, v7, reg[L - 2], reg[L - 1], ancs2)
    comp.flush_all()
    comp.push_condition(m_top)
    comp.z(reg[L - 1])
    comp.flush_all()
    comp.pop_condition()

    comp.flush_all()
    m_r8 = _hmr_bare(comp, r12[8])
    r0_ancs = [r12[8], r12[10], r12[11]]
    sign0 = reg[L - 1]
    win0_8 = [reg[(L - 11) + k] for k in range(9)]
    comp.x(sign0)
    for q in win0_8:
        comp.cx(sign0, q)
    comp.x(win0_8[0])
    m249._add_vsub_cin_c3_r8hmr_nv7_undo(comp, v7, win0_8[0], win0_8[1:], r0_ancs, all_debts[0], m_r8)
    for q in win0_8:
        comp.cx(sign0, q)
    comp.x(sign0)

    m249.emit_bm_mod1024_v4_r8free_t3_r249_undo(comp, v7, r12, rec["bm_rec"], m_r8)
    if rec.get("offset_binary"):
        comp.x(rec["z_hi6_msb"])


def _get_real_w_out_qs(v7: List[int], r12: List[int], reg: List[int], L: int) -> List[int]:
    # Extract exact w_out_qs ordering from m20's emit_bm_m7_u19_q36_fwd
    return list(reg[0:L - 1]) + [v7[6], v7[5], v7[4], v7[3]][:25 - (L - 1)]


def verify_variant(
    vname: str,
    dyn_t_set: Tuple[int, ...],
    include_t5: bool,
    end_tier: str,
    label: str,
    s4_sel: np.ndarray,
    v7_sel: np.ndarray,
    u19_sel: np.ndarray,
) -> dict:
    t0 = time.perf_counter()
    n_shots = len(v7_sel)
    n_q = 36
    v7_qs, u19_qs, clean6_qs, s4_qs = list(range(7)), list(range(7, 26)), list(range(26, 32)), [32, 33, 34, 35]
    ang_33_dec = list(json.loads(m20.M4R8_ANGLES_JSON.read_text())["angles_dec"])

    # Get exact w_out_qs & clean_out_qs from m20 once
    _cd = DeferredHMRCompiler(n_q)
    _recd = m20.emit_bm_m7_u19_q36_fwd(_cd, v7_qs, u19_qs, clean6_qs, a_init=1, offset_binary=True)
    w_out_qs = list(_recd["w_out_qs"])
    clean_out_qs = list(_recd["clean_out_qs"])

    b_init = np.zeros((n_q, n_shots), dtype=np.bool_)
    for b in range(7):
        b_init[v7_qs[b]] = ((v7_sel >> b) & 1).astype(np.bool_)
    for b in range(19):
        b_init[u19_qs[b]] = ((u19_sel >> b) & 1).astype(np.bool_)
    for b in range(4):
        b_init[s4_qs[b]] = ((s4_sel >> b) & 1).astype(np.bool_)

    c_f = DeferredHMRCompiler(n_q)
    emit_bm_m7_u19_q36_r25_fwd(
        c_f, v7_qs, u19_qs, clean6_qs, a_init=1, offset_binary=True, dyn_t_set=dyn_t_set, include_t5=include_t5
    )
    cf, _ = c_f.finish()
    sf = km.Simulator(batch_size=n_shots, debug_print=False, counting_operations=True, seed=1)
    sf.write_across_shots(c_f.qs, b_init)
    sf.do(cf)
    of = sf.read_across_shots(c_f.qs)
    t_fwd = float(sf.operation_statistics().num_toffoli_like) / n_shots
    w25_out = np.zeros(n_shots, dtype=np.int64)
    for b, q in enumerate(w_out_qs):
        w25_out |= of[q].astype(np.int64) << b
    w26_out = (1 << 25) | w25_out
    w26_flr = w26_m7_u19_floor(v7_sel, u19_sel, offset_binary=True)
    w26_vec = sim_bm_m7_r25_vec(v7_sel, u19_sel, dyn_t_set=dyn_t_set, include_t5=include_t5, offset_binary=True)
    dw = w26_out - w26_flr
    vec_mismatch = int(np.count_nonzero(w26_out != w26_vec))
    anc_fwd_err = int(np.count_nonzero(of[clean_out_qs].any(axis=0)))

    comp = DeferredHMRCompiler(n_q)
    rec = emit_bm_m7_u19_q36_r25_fwd(
        comp, v7_qs, u19_qs, clean6_qs, a_init=1, offset_binary=True, dyn_t_set=dyn_t_set, include_t5=include_t5
    )
    r317.emit_end_kc0_w26_100t_r317(
        comp, w_out_qs, s4_qs, clean_out_qs[:3], ang_33_dec, tier=end_tier, defer_s4eq9=False, use_c3=True
    )
    emit_bm_m7_u19_q36_r25_undo(comp, rec)
    c_raw, _ = comp.finish()
    c_full, dup_rem = m20._dedup_circuit_via_file(c_raw)
    hyg = m20._count_text_hygiene(c_full)

    se = km.Simulator(batch_size=n_shots, debug_print=False, counting_operations=True, seed=1)
    se.write_across_shots(comp.qs, b_init)
    se.do(c_full)
    oe = se.read_across_shots(comp.qs)
    t_total = float(se.operation_statistics().num_toffoli_like) / n_shots

    c_ref = DeferredHMRCompiler(32)
    r317.emit_end_kc0_w26_100t_r317(
        c_ref, list(range(25)), list(range(25, 29)), [29, 30, 31], ang_33_dec,
        tier=end_tier, defer_s4eq9=False, use_c3=True,
    )
    cref, _ = c_ref.finish()
    b_ref = np.zeros((32, n_shots), dtype=np.bool_)
    for b in range(25):
        b_ref[b] = ((w25_out >> b) & 1).astype(np.bool_)
    for b in range(4):
        b_ref[25 + b] = ((s4_sel >> b) & 1).astype(np.bool_)
    sr = km.Simulator(batch_size=n_shots, debug_print=False, counting_operations=True, seed=1)
    sr.write_across_shots(c_ref.qs, b_ref)
    sr.do(cref)
    st_r = sr.operation_statistics()
    t_end = float(st_r.num_toffoli_like) / n_shots
    _m = re.search(r"num_rotations=(\d+)", str(st_r))
    z_pow = (int(_m.group(1)) // n_shots) if _m else -1

    data_err = int(np.count_nonzero((oe != b_init).any(axis=0)))
    anc_undo_err = int(np.count_nonzero(oe[clean6_qs].any(axis=0)))
    phase_err = 0
    max_diff = 0.0
    for i in range(n_shots):
        d = abs(((float(se.read_shot_phase(i)) - float(sr.read_shot_phase(i))) + 1.0) % 2.0 - 1.0)
        if d > max_diff:
            max_diff = d
        if d > 1e-6:
            phase_err += 1

    res = {
        "variant": vname,
        "label": label,
        "dyn_t_set": list(dyn_t_set),
        "include_t5": include_t5,
        "end_tier": end_tier,
        "n_shots": n_shots,
        "Q_peak": int(c_full.num_qubits),
        "max_q": int(c_full.num_qubits) - 1,
        "dup_removed": dup_rem,
        "hygiene": hyg,
        "z_pow_per_shot": z_pow,
        "dw_floor_min": int(dw.min()),
        "dw_floor_max": int(dw.max()),
        "vec_mismatch": vec_mismatch,
        "anc_fwd_err": anc_fwd_err,
        "anc_undo_err": anc_undo_err,
        "data_err": data_err,
        "phase_err": phase_err,
        "max_dph_mod2": float(max_diff),
        "BM_FWD_T_dyn": round(t_fwd, 4),
        "END_W26_T_dyn": round(t_end, 4),
        "BM_UNDO_T_dyn": round(t_total - t_end - t_fwd, 4),
        "BM_RT_T_dyn": round(t_total - t_end, 4),
        "Total_T_dyn_standalone": round(t_total, 4),
        "Total_T_dyn_defer_s4eq9_est": round(t_total - 1.0, 4),
        "delta_vs_r23_standalone": round(t_total - 528.2578, 4),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    print(json.dumps(res))
    return res


def main() -> None:
    rng = np.random.default_rng(2026)
    x_pool = rng.integers(4, 3_133_453, size=20_000, dtype=np.int64)
    s4_p, v7_p, u19_p = m4r13.sim_fe_m7_u19_r13_vec(x_pool, r_tap1=15, r_tap2=17, d1=17, d2=18)
    z_off_p = (u19_p >> 13) & 0x3F
    z_2c_p = z_off_p ^ 32
    ok = ~((v7_p == 127) & (z_2c_p == 47))

    x_small = np.arange(4, 1024, dtype=np.int64)
    s4_sm, v7_sm, u19_sm = m4r13.sim_fe_m7_u19_r13_vec(x_small, r_tap1=15, r_tap2=17, d1=17, d2=18)
    sm_8to9 = np.where(s4_sm >= 8)[0]
    pick_8to9 = rng.choice(sm_8to9, size=256, replace=(len(sm_8to9) < 256))

    idx_0to7 = np.where(ok & (s4_p < 8))[0][:256]
    idx_lowz = np.where(ok & (z_off_p < 16))[0][:256]

    batches = [
        ("real_fe_0to7", s4_p[idx_0to7], v7_p[idx_0to7], u19_p[idx_0to7]),
        ("real_fe_8to9", s4_sm[pick_8to9], v7_sm[pick_8to9], u19_sm[pick_8to9]),
        ("real_fe_z6off_lt16", s4_p[idx_lowz], v7_p[idx_lowz], u19_p[idx_lowz]),
    ]

    variants = [
        ("no_t5_dyn01234_DROP6", (0, 1, 2, 3, 4), False, "DROP6"),
        ("no_t5_dyn01234_DROP7", (0, 1, 2, 3, 4), False, "DROP7"),
        ("no_t5_dyn_empty_DROP7", (), False, "DROP7"),
    ]

    results = []
    for vname, dset, inc_t5, tier in variants:
        for lbl, s4_b, v7_b, u19_b in batches:
            results.append(verify_variant(vname, dset, inc_t5, tier, lbl, s4_b, v7_b, u19_b))

    pareto = json.loads((SELF_DIR / "audit_m25_trunc_clean.json").read_text())
    out = {"mission": "M6-R25", "pareto_audit_3m": pareto, "results": results}
    p = SELF_DIR / "summary_m6_r25_bm_trunc_opt.json"
    p.write_text(json.dumps(out, indent=2))
    print(f"Wrote {p}")


if __name__ == "__main__":
    main()
