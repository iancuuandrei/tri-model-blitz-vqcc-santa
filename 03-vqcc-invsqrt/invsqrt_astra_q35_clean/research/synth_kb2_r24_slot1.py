#!/usr/bin/env python3
"""
R24-1: Extract exact w30_pre (30 x 255) for R19-4 + H1 ch0x3cc3 (MC=0)
and synthesize exact E = 0 / 255 PRE_END_AB_KB2 separator (`kb2_specs_r24_slot1.json`)
using the fast C99 solver from `work/r18_slot1_cert_ch0xacca/` strictly single-threaded.
"""
from __future__ import annotations

import ctypes
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, Sequence

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True

REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent
R08_DIR = REPO_ROOT / "work" / "r08_slot1_stack_px110_bh1_l27340"
R10_6_DIR = REPO_ROOT / "work" / "r10_slot6_h1_undo_audit"
R12_7_DIR = REPO_ROOT / "work" / "r12_slot7_global_phasepoly_audit"
R13_5_DIR = REPO_ROOT / "work" / "r13_slot5_h1_wallace_csa"
R14_7_DIR = REPO_ROOT / "work" / "r14_slot7_s4_encoding_audit"
R17_5_DIR = REPO_ROOT / "work" / "r17_slot5_lowmc_h1_px110_search"
R18_1_DIR = REPO_ROOT / "work" / "r18_slot1_cert_ch0xacca"
R19_4_DIR = REPO_ROOT / "work" / "r19_slot4_r18_6_unlocks_tail"
R20_1_DIR = REPO_ROOT / "work" / "r20_slot1_cert_r19_4"
R23_7_DIR = REPO_ROOT / "work" / "r23_slot7_cross_stage_h1_rebudget"
SHIM_DIR = "/home/spark/.cache/sub02_bin/kickmix_shim_exec"

for _p in (
    SHIM_DIR,
    "/home/spark/.cache/sub01_bin/kickmix_shim",
    str(REPO_ROOT),
    str(REPO_ROOT / "work" / "r07_slot1_l27340_hmr_opt"),
    str(REPO_ROOT / "work" / "t18v4_r66_slot3b_e2e_60129_seam"),
    str(REPO_ROOT / "work" / "t18v4_r66_slot2b_fe_738t_normu_div1"),
    str(REPO_ROOT / "work" / "t18v4_r62_slot4d_fe_739t"),
    str(REPO_ROOT / "work" / "t18v4_r61_slot4d_fe_s43_decode"),
    str(REPO_ROOT / "work" / "t18v4_r74_slot3e_r74ae2_sub60000_h1_deep"),
    str(REPO_ROOT / "work" / "t18v4_r74_slot4e_r74ae2_preend_end_compress"),
    str(REPO_ROOT / "work" / "t18v4_r62_slot6g_prepost_14t"),
    str(REPO_ROOT / "work" / "t18v4_r29_slot6f"),
    str(R08_DIR),
    str(R10_6_DIR),
    str(R12_7_DIR),
    str(R13_5_DIR),
    str(R14_7_DIR),
    str(R17_5_DIR),
    str(R18_1_DIR),
    str(R19_4_DIR),
    str(R20_1_DIR),
    str(R23_7_DIR),
    str(OUT_DIR),
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402
import kickmix as km  # noqa: E402
import assemble_r66_e2e as asm66  # noqa: E402
import fe_738t_r322 as fe_r322  # noqa: E402
import fe_739t_r318 as fe318  # noqa: E402
import pre_post_14t_r318 as tail_14t  # noqa: E402
import verify_silicon_r19_4_div2_r17_r1v6 as d2_r19_4  # noqa: E402
import cert_h1_ch0x3cc3_r23_7 as h1_ch0x3cc3  # noqa: E402
from synth_kb2_r18_slot1 import C_SOLVER_SRC, eval_kb2, mask_to_supp_const  # noqa: E402
from fast_kb2_c_r18 import C_SPEC_A_SRC  # noqa: E402


def _emit_fe_r19_4_fwd(
    cb: km.CircuitBuilder,
    X: Sequence[Any],
    s4: Sequence[Any],
    anc_all: Sequence[Any],
    sc: Any,
) -> Dict[str, Any]:
    assert fe_r322.fe318 is fe318
    orig_div2_fwd = fe318.emit_div2_sh3_r318_fwd

    def _div2_r19_4_fwd(cb_i, stream2, v7, anc_div2, sc_i, *, px_mode="px000", r_lo2=99):
        assert r_lo2 == 99
        return d2_r19_4.emit_div2_r19_4_r17_r1v6_fwd(cb_i, stream2, v7, anc_div2, sc_i)

    fe318.emit_div2_sh3_r318_fwd = _div2_r19_4_fwd
    try:
        return fe_r322.emit_fe_738t_r322_e2e_fwd(cb, X, s4, anc_all, sc, px_mode="px000")
    finally:
        fe318.emit_div2_sh3_r318_fwd = orig_div2_fwd


def extract_w30_pre_r24_slot1() -> np.ndarray:
    t0 = time.perf_counter()
    asm63 = asm66.asm64.asm63
    import bm_kc1_phase2_r319 as bm_r319
    h1_deps = asm63.r302_asm.r299_asm.get_h1_deps()

    cb_p = km.CircuitBuilder()
    qs_p = list(cb_p.create_quantum_register(22, "x")) + list(cb_p.alloc_qubits(14))
    sc_p, bq30_p = cb_p.alloc_bits(2)
    q2i = {q: i for i, q in enumerate(qs_p)}
    X_reg, s4, anc_all = qs_p[:22], qs_p[22:26], qs_p[26:36]

    fe_st = _emit_fe_r19_4_fwd(cb_p, X_reg, s4, anc_all, sc_p)
    s3_i = [q2i[q] for q in s4[:3]]
    v7_i = [q2i[q] for q in fe_st["v7"]]
    u18_i = [q2i[q] for q in fe_st["u18"]]
    sgn_i = q2i[fe_st["sgn"]]
    q30_i = q2i[fe_st["q30"]]
    clean6_h1 = [q2i[q] for q in fe_st["clean_allx"][:6]]
    kc1_i = clean6_h1[0]

    comp = asm63.r302_asm.r299_asm.tA.r260.m53.m152._wrap_compiler(cb_p, qs_p)
    h1_ch0x3cc3.emit_h1_sp2_ch0x3cc3_bh1_fwd_r23_7(
        comp, list(u18_i), sgn_i, list(clean6_h1[:3]), list(clean6_h1[3:6]), deps=h1_deps,
    )
    comp.flush_all()
    cb_p.cx(qs_p[q30_i], qs_p[kc1_i])
    cb_p.hmr(qs_p[q30_i], bq30_p)
    clean6_bm = clean6_h1[1:6] + [q30_i]
    bm_rec = bm_r319.emit_bm_kc1_phase2_r319_fwd(
        comp, v7_i, u18_i[:13] + u18_i[13:18] + [sgn_i], clean6_bm, preset_name="KC1_W26_EXACT_P2"
    )
    comp.flush_all()
    wb = asm63.r302_asm.tail_r40.wire_tail_centered_w26_q30_c3_r296(
        s3_i,
        kc1_i,
        list(bm_rec["w_out_qs"]),
        list(bm_rec["v7_rem_qs"]) + list(bm_rec["garbage_qs"]),
        list(bm_rec["clean_out_qs"]),
    )
    circ_p = cb_p.finish_circuit()
    xs255 = np.arange(1, 256, dtype=np.int64)
    sim_p = asm63.r302_asm.s3b_r291.r262._run_sim(circ_p, qs_p[:22], xs255, seed=924101, counting=False)
    w30_pre = np.array(sim_p.read_across_shots([qs_p[i] for i in wb["wires30_w"]]), dtype=np.uint8)
    print(f"Extracted R24-1 w30_pre shape={w30_pre.shape} in {time.perf_counter()-t0:.2f}s", flush=True)
    return w30_pre


def _load_c_lib() -> ctypes.CDLL:
    so_path = R18_1_DIR / "libsolve_ab_kb2_c.so"
    if not so_path.exists():
        c_path = OUT_DIR / "solve_ab_kb2_c.c"
        so_path = OUT_DIR / "libsolve_ab_kb2_c.so"
        c_path.write_text(C_SPEC_A_SRC + "\n" + C_SOLVER_SRC)
        subprocess.run(["gcc", "-O3", "-march=native", "-shared", "-fPIC", str(c_path), "-o", str(so_path)], check=True)
    lib = ctypes.CDLL(str(so_path))
    lib.search_spec_a_c.argtypes = [
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_int),
    ]
    lib.search_spec_a_c.restype = ctypes.c_int
    lib.solve_kb2_u128.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_uint64,
        ctypes.c_uint64,
        ctypes.c_int,
        ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_uint32),
    ]
    lib.solve_kb2_u128.restype = ctypes.c_int
    return lib


def main() -> None:
    npz_path = OUT_DIR / "w30_pre_r24_slot1.npz"
    if npz_path.exists():
        w30_pre = np.load(npz_path)["w30_pre"].astype(np.uint8)
        print(f"Loaded existing {npz_path} shape={w30_pre.shape}", flush=True)
    else:
        w30_pre = extract_w30_pre_r24_slot1()
        np.savez(npz_path, w30_pre=w30_pre)

    # Verify pos_uniq = 63/63, neg_uniq = 192/192, overlap = 0
    pos_keys = {tuple(int(x) for x in w30_pre[:, i]) for i in range(63)}
    neg_keys = {tuple(int(x) for x in w30_pre[:, 63 + i]) for i in range(192)}
    overlap = len(pos_keys & neg_keys)
    print(f"pos_uniq={len(pos_keys)}/63, neg_uniq={len(neg_keys)}/192, overlap={overlap}", flush=True)
    assert len(pos_keys) == 63 and len(neg_keys) == 192 and overlap == 0, (
        f"Uniqueness check FAILED: pos={len(pos_keys)}, neg={len(neg_keys)}, overlap={overlap}"
    )

    pos_cols = np.zeros(30, dtype=np.uint64)
    neg0_cols = np.zeros(30, dtype=np.uint64)
    neg1_cols = np.zeros(30, dtype=np.uint64)
    neg2_cols = np.zeros(30, dtype=np.uint64)
    for j in range(30):
        p = n0 = n1 = n2 = 0
        for i in range(63):
            if w30_pre[j, i]:
                p |= (1 << i)
        for i in range(64):
            if w30_pre[j, 63 + i]:
                n0 |= (1 << i)
            if w30_pre[j, 127 + i]:
                n1 |= (1 << i)
            if w30_pre[j, 191 + i]:
                n2 |= (1 << i)
        pos_cols[j] = p
        neg0_cols[j] = n0
        neg1_cols[j] = n1
        neg2_cols[j] = n2

    lib = _load_c_lib()
    top_k = 64
    out_l0 = (ctypes.c_uint32 * top_k)()
    out_l1 = (ctypes.c_uint32 * top_k)()
    out_l2 = (ctypes.c_uint32 * top_k)()
    out_sn = (ctypes.c_int * top_k)()

    t_a0 = time.perf_counter()
    lib.search_spec_a_c(
        pos_cols.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        neg0_cols.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        neg1_cols.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        neg2_cols.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        1000000,
        ctypes.c_uint64(202624201),
        top_k,
        out_l0, out_l1, out_l2, out_sn,
    )
    dt_a = time.perf_counter() - t_a0
    print(f"Phase 1 done in {dt_a:.2f}s! Top16 surv_neg={[int(out_sn[i]) for i in range(16)]} ... last={int(out_sn[top_k-1])}", flush=True)

    t_b0 = time.perf_counter()
    for idx in range(top_k):
        sn = int(out_sn[idx])
        if sn > 65:
            continue
        lin_supp, c0 = mask_to_supp_const(int(out_l0[idx]))
        s1_supp, _ = mask_to_supp_const(int(out_l1[idx]))
        s2_supp, _ = mask_to_supp_const(int(out_l2[idx]))
        spec_A = {
            "D": 30,
            "k_ccx": 1,
            "c0": int(c0),
            "lin_supp": lin_supp,
            "terms": [[2, 0, s1_supp, s2_supp]],
        }
        A_eval = tail_14t.eval_spec_a_r318(w30_pre, spec_A)
        assert int(A_eval[:63].sum()) == 63
        assert int(A_eval[63:].sum()) == sn

        active = np.flatnonzero(A_eval)
        N_B = len(active)
        print(f"Phase 2 [cand={idx}/{top_k}]: surv_neg={sn}, N_B={N_B}...", flush=True)
        X_sub = w30_pre[:, active]
        y_sub = (active < 63).astype(np.uint8)

        X_lo = np.zeros(30, dtype=np.uint64)
        X_hi = np.zeros(30, dtype=np.uint64)
        for j in range(30):
            lo = hi = 0
            for i in range(N_B):
                if X_sub[j, i]:
                    if i < 64:
                        lo |= (1 << i)
                    else:
                        hi |= (1 << (i - 64))
            X_lo[j] = lo
            X_hi[j] = hi
        y_lo = y_hi = 0
        for i in range(N_B):
            if y_sub[i]:
                if i < 64:
                    y_lo |= (1 << i)
                else:
                    y_hi |= (1 << (i - 64))

        out_masks = (ctypes.c_uint32 * 5)()
        res = lib.solve_kb2_u128(
            N_B,
            X_lo.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            X_hi.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
            ctypes.c_uint64(y_lo),
            ctypes.c_uint64(y_hi),
            8000,
            ctypes.c_uint64(202624900 + idx),
            out_masks,
        )
        if res >= 0:
            dt_b = time.perf_counter() - t_b0
            spec_B_kb2 = {f"L{k}": list(mask_to_supp_const(int(out_masks[k]))) for k in range(5)}
            B_eval = eval_kb2(w30_pre, spec_B_kb2)
            AB = A_eval & B_eval
            target = (np.arange(255) < 63).astype(np.uint8)
            n_err = int(np.sum(AB != target))
            assert n_err == 0
            out_obj = {
                "pos_uniq": len(pos_keys),
                "neg_uniq": len(neg_keys),
                "overlap": overlap,
                "surv_neg": int(sn),
                "N_B": int(N_B),
                "spec_A": spec_A,
                "spec_B_kb2": spec_B_kb2,
                "restart": int(res),
                "dt_a_s": round(dt_a, 2),
                "dt_b_s": round(dt_b, 2),
                "n_err_255": n_err,
            }
            (OUT_DIR / "kb2_specs_r24_slot1.json").write_text(json.dumps(out_obj, indent=2) + "\n")
            print(f"EXACT E=0/255 KB2 FOUND on restart={res} in {dt_b:.2f}s (surv_neg={sn}, N_B={N_B})!", flush=True)
            return

    raise RuntimeError("No exact k_B = 2 separator found!")


if __name__ == "__main__":
    main()
