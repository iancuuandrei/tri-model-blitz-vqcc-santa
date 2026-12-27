#!/usr/bin/env python3
"""
R24-1 (Official Dual-Salt Certification Slot #1):
Self-contained clean-room builder integrating the R23-7 Breakthrough:
  1. `emit_div2_r19_4_r17_r1v6_fwd` + `emit_div2_r19_4_r17_r1v6_undo`
     (DIV2 r=17 -> r1|v6 + CNOT(v7[5], st2[0]) + px=(010, 001))
  2. R23-7 `emit_h1_sp2_ch0x3cc3_bh1_fwd_r23_7` + `emit_h1_sp2_ch0x3cc3_bh1_undo_r23_7`
     (MC=0 `ch0x3cc3 = 1^m9^m8^m7` + `b_h1=+1`, -2.50 T_dyn RT vs R19-4)
  3. R14-7 `END_m3210_t0exit` + `NORM_UNDO_t0exit`
  4. Fresh `kb2_specs_r24_slot1.json` (E = 0 / 255)
  5. Exact-uint64-verified 33-angle table
     `work/r23_slot7_cross_stage_h1_rebudget/angles_r23_7_r19_4_ch0x3cc3_mc0_33rot.json`
     (C_rot = 238.434710 T_eq, min_margin_u64 = 39,846,209)
at strict Q = 36, SWAP = R = sci = dup = 0, registers = ["x"].
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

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
R19_4_DIR = REPO_ROOT / "work" / "r19_slot4_r18_6_unlocks_tail"
R20_1_DIR = REPO_ROOT / "work" / "r20_slot1_cert_r19_4"
R23_7_DIR = REPO_ROOT / "work" / "r23_slot7_cross_stage_h1_rebudget"
SHIM_DIR = "/home/spark/.cache/sub02_bin/kickmix_shim_exec"

EXPECTED_VERIFIER_SHA256 = "ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a"
EXPECTED_SOTA_SHA256 = "b785ae2d432ed7d7b8105593473fb71011b88f489297d577b124c13394cdf2c7"
ANGLES_JSON_REL = "work/r24_slot1_cert_r23_7_ch0x3cc3/angles_r24_slot1_33rot_norm.json"
KB2_SPECS_PATH = OUT_DIR / "kb2_specs_r24_slot1.json"
KMB_FILENAME = "cleanroom_r24_slot1_r23_7_ch0x3cc3_q36.kmb"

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
    str(R19_4_DIR),
    str(R20_1_DIR),
    str(R23_7_DIR),
    str(OUT_DIR),
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import kickmix as km  # noqa: E402
import assemble_r66_e2e as asm66  # noqa: E402
import pre_post_14t_r318 as tail_14t  # noqa: E402
import mint_r14s7_t0exit_sub59796 as r14s7  # noqa: E402
import build_r20_slot1_r19_4 as b20  # noqa: E402
import cert_h1_ch0x3cc3_r23_7 as h1_ch0x3cc3  # noqa: E402


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_protected_files() -> Dict[str, str]:
    v_path = REPO_ROOT / "verifiers" / "invsqrt" / "verify_submission_invsqrt.py"
    s_path = REPO_ROOT / "sota_submission" / "cleanroom_r74bj_ax_plus_bb_q36_sub59832.kmb"
    v_sha = sha256_file(v_path)
    s_sha = sha256_file(s_path)
    assert v_sha == EXPECTED_VERIFIER_SHA256, f"Protected verifier SHA mismatch: {v_sha}"
    assert s_sha == EXPECTED_SOTA_SHA256, f"Protected SOTA SHA mismatch: {s_sha}"
    return {
        "verifiers/invsqrt/verify_submission_invsqrt.py": v_sha,
        "sota_submission/cleanroom_r74bj_ax_plus_bb_q36_sub59832.kmb": s_sha,
    }


def _load_kb2_specs() -> Tuple[Dict[str, Any], Dict[str, Tuple[List[int], int]]]:
    data = json.loads(KB2_SPECS_PATH.read_text())
    assert int(data.get("n_err_255", -1)) == 0, f"KB2 specs not E=0/255: {data.get('n_err_255')}"
    spec_A = data["spec_A"]
    spec_B_kb2 = {k: (list(v[0]), int(v[1])) for k, v in data["spec_B_kb2"].items()}
    return spec_A, spec_B_kb2


def build_kmb() -> Dict[str, Any]:
    protected = verify_protected_files()
    spec_A_r24, spec_B_kb2_r24 = _load_kb2_specs()

    t0 = time.perf_counter()
    asm63 = asm66.asm64.asm63
    h1_deps = asm63.r302_asm.r299_asm.get_h1_deps()

    def _h1_fwd_ch0x3cc3(comp: Any, u18_i: Any, sgn_i: int, clean6_h1: Any) -> Any:
        return h1_ch0x3cc3.emit_h1_sp2_ch0x3cc3_bh1_fwd_r23_7(
            comp, list(u18_i), sgn_i, list(clean6_h1[:3]), list(clean6_h1[3:6]), deps=h1_deps,
        )

    def _h1_undo_ch0x3cc3(comp: Any, u18_i: Any, sgn_i: int, clean6_h1: Any, q30_i: int, h1_rec: Any) -> None:
        h1_ch0x3cc3.emit_h1_sp2_ch0x3cc3_bh1_undo_r23_7(
            comp, list(u18_i), sgn_i, list(clean6_h1[:3]), list(clean6_h1[3:6]) + [q30_i],
            h1_rec, deps=h1_deps,
        )

    orig_synth = tail_14t.synthesize_prepost_14t_specs_r318
    orig_solve_b = tail_14t.solve_nested_deg3_b_r318
    orig_emit_e2e_tail = asm63._emit_tail_14t_kc1_e2e

    def _wrapped_synth(*args: Any, **kwargs: Any) -> Dict[str, Any]:
        tail_14t.solve_nested_deg3_b_r318 = lambda *a, **kw: spec_B_kb2_r24
        try:
            specs = orig_synth(*args, **kwargs)
        finally:
            tail_14t.solve_nested_deg3_b_r318 = orig_solve_b
        specs["spec_A"] = spec_A_r24
        specs["spec_B_nested3"] = spec_B_kb2_r24
        return specs

    tail_14t.synthesize_prepost_14t_specs_r318 = _wrapped_synth
    asm63._emit_tail_14t_kc1_e2e = r14s7._emit_tail_14t_kc1_e2e_t0exit
    try:
        circ, qs, meta = asm66.build_r66_e2e(
            fe_mode="custom",
            fe_fwd_fn=b20.emit_fe_r20_slot1_e2e_fwd,
            fe_undo_fn=b20.emit_fe_r20_slot1_e2e_undo,
            h1_mode="custom",
            h1_fwd_fn=_h1_fwd_ch0x3cc3,
            h1_undo_fn=_h1_undo_ch0x3cc3,
            angles_json=ANGLES_JSON_REL,
        )
    finally:
        tail_14t.synthesize_prepost_14t_specs_r318 = orig_synth
        tail_14t.solve_nested_deg3_b_r318 = orig_solve_b
        asm63._emit_tail_14t_kc1_e2e = orig_emit_e2e_tail

    kmb_path = OUT_DIR / KMB_FILENAME
    circ.to_file(str(kmb_path))
    dt = time.perf_counter() - t0

    assert len(qs) == 36, f"Expected 36 qubits, got {len(qs)}"
    hyg = b20.audit_kmb_hygiene(kmb_path)
    info = {
        "kmb_rel_path": str(kmb_path.relative_to(REPO_ROOT)),
        "size_bytes": kmb_path.stat().st_size,
        "sha256": sha256_file(kmb_path),
        "n_qubits": len(qs),
        "angles_json": ANGLES_JSON_REL,
        "c_rot_ref": meta.get("c_rot_ref"),
        "build_s": round(dt, 2),
        "hygiene": hyg,
        "protected_files_sha256": protected,
    }
    (OUT_DIR / "hygiene_r24_slot1.json").write_text(json.dumps(info, indent=2) + "\n")
    print("BUILD_AND_HYGIENE_PASS:", json.dumps(info, indent=2), flush=True)
    return info


def run_verifier(kmb_rel_path: str, extra_args: Sequence[str]) -> Dict[str, Any]:
    verify_protected_files()
    verifier = REPO_ROOT / "verifiers" / "invsqrt" / "verify_submission_invsqrt.py"
    env = dict(os.environ)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["OMP_NUM_THREADS"] = "1"
    env["OPENBLAS_NUM_THREADS"] = "1"
    prev_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SHIM_DIR}:{prev_pp}" if prev_pp else SHIM_DIR
    cmd = [sys.executable, str(verifier), kmb_rel_path, *extra_args]
    print("VERIFIER_CMD:", " ".join(cmd), flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, text=True, capture_output=True)
    dt = time.perf_counter() - t0
    if proc.stderr:
        print("VERIFIER_STDERR:", proc.stderr, flush=True)
    assert proc.returncode == 0, f"Verifier failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    parsed = json.loads(proc.stdout)
    parsed["elapsed_s"] = round(dt, 2)
    print("VERIFIER_RESULT:", json.dumps(parsed, indent=2), flush=True)
    assert parsed.get("status") == "PASS", f"Verifier status != PASS: {parsed}"
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description="R24-1 Clean-Room Builder (R19-4 + H1 ch0x3cc3 MC=0)")
    parser.add_argument("--smoke", action="store_true", help="Run fast official verifier smoke (--max-x 4096 --shots-per-x 4)")
    args = parser.parse_args()

    info = build_kmb()
    if args.smoke:
        smoke = run_verifier(info["kmb_rel_path"], ["--max-x", "4096", "--shots-per-x", "4"])
        assert smoke["num_qubits"] == 36
        assert smoke["t_count"] == 1.0
        assert smoke["rotation_count"] == 33.0
        (OUT_DIR / "smoke_4096x4.json").write_text(json.dumps(smoke, indent=2) + "\n")
        print("SMOKE_4096x4_PASS!", flush=True)


if __name__ == "__main__":
    main()
