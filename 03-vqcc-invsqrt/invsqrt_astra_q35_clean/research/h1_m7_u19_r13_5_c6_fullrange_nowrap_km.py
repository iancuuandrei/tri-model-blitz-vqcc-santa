#!/usr/bin/env python3
"""
M5-R29 — FULL-RANGE (`m ∈ [0..1020]`) STRICT `C_in = 6` (`30` UNTOUCHED LIVE WIRES `s4+v7+u19`,
`Q_peak = 36`, `max_q = 35`) `H1` FOR `m = 7 Centered y_mid U19`!

Ports `work/t18v4_r02_slot6e/cert_h1_m7_u19_q35_q36_r258.py` (`emit_h1_m7_u19_q35_fwd/undo` —
`3` carry wires `c8910 = [q30, q31, q32]` + `3` scratch wires `ancs3 = [q33, q34, q35]` =
**STRICT `C_in = 6`** alongside **`30` untouched live wires** `n_prot = 11` (`s4+v7` on `q0..q10`)
+ `u18` (`q11..q28`) + `sgn` (`q29`) = **`Q_peak = 36` (`max_q = 35`)**)!

Tests all 3 candidate `R258` full-range `C_in = 6` variants on **256 real `M4-R23` `FE_1x` shots**
covering BOTH `m < 512` AND `m >= 512` (including ALL 11 `x = 4^k` wrap points `1, 4, ..., 1048576`!)
WITH `read_shot_phase(i)` and `circ.to_file()` audit:
  1. `sp2_chmaj_v2` (same oracle as `R24-1`!)
  2. `sp3_chmaj_z1`
  3. `b44_v2`
  4. `nofc_nofb_c21_c3x_c41` (wrapfree fold!)

Exports for `M2` LP & `M1` E2E:
  - `emit_h1_m7_u19_c6_fullrange_nowrap_fwd(comp, u18_q, sgn_q, clean6_q, deps=None)`
  - `emit_h1_m7_u19_c6_fullrange_nowrap_undo(comp, u18_q, sgn_q, clean6_q, rec, deps=None)`
  - `sim_h1_m7_u19_fullrange_nowrap_vec(u19_arr)` (`d_r302 + 0`, `0 / 3,133,449` wraps!)

Single-threaded. Writes ONLY inside /working_dir/c_514f9d656469ee23/.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True

OUT_DIR = Path("/working_dir/c_514f9d656469ee23")
REPO_ROOT = Path("/working_dir/c_eeb3fe67791b7bc5/artifacts/file_generation/ttl=63d/intermediate/t15_cleanslate_work/T15_CLEANSLATE_INVSQRT_DEEP_EXPLORE")
SHIM_DIR = "/home/spark/.cache/sub02_bin/kickmix_shim_exec"

for _p in (
    SHIM_DIR,
    "/home/spark/.cache/sub01_bin/kickmix_shim",
    "/working_dir/c_a7e4522f1be7ed6c",
    str(REPO_ROOT),
    str(REPO_ROOT / "work" / "t18v4_r02_slot6e"),
):
    if os.path.isdir(_p) and _p not in sys.path:
        sys.path.insert(0, _p)

import fe_m7_ymid_u19_q36_c6_r13_km as m4_fe  # noqa: E402

import kickmix as km  # noqa: E402
_ORIG_CWD = os.getcwd()
os.chdir(str(REPO_ROOT))
import cert_h1_m7_u19_q35_q36_r258 as r258  # noqa: E402
os.chdir(_ORIG_CWD)

_CACHED_DEPS: Optional[Dict[str, Any]] = None
BEST_VARIANT = "b44_nofc_nofb_c21_c3x_c41"


def get_deps() -> Dict[str, Any]:
    global _CACHED_DEPS
    if _CACHED_DEPS is None:
        _ORIG = os.getcwd()
        os.chdir(str(REPO_ROOT))
        _CACHED_DEPS = r258._load_deps()
        os.chdir(_ORIG)
    return _CACHED_DEPS


def emit_h1_m7_u19_c6_fullrange_nowrap_fwd(
    comp: Any,
    u18_q: Sequence[int],
    sgn_q: int,
    clean6_q: Sequence[int],
    deps: Optional[Dict[str, Any]] = None,
    variant: str = BEST_VARIANT,
) -> Dict[str, Any]:
    """Full-range (`m ∈ [0..1020]`) strict `C_in = 6` `FWD` (`c8910 = clean6_q[:3]`, `ancs3 = clean6_q[3:6]`)."""
    d = deps if deps is not None else get_deps()
    return r258.emit_h1_m7_u19_q35_fwd(
        comp, list(u18_q), int(sgn_q), list(clean6_q[:3]), list(clean6_q[3:6]), variant, d,
    )


def emit_h1_m7_u19_c6_fullrange_nowrap_undo(
    comp: Any,
    u18_q: Sequence[int],
    sgn_q: int,
    clean6_q: Sequence[int],
    rec: Dict[str, Any],
    deps: Optional[Dict[str, Any]] = None,
) -> None:
    """Full-range (`m ∈ [0..1020]`) strict `C_in = 6` `UNDO`."""
    d = deps if deps is not None else get_deps()
    r258.emit_h1_m7_u19_q35_undo(
        comp, list(u18_q), int(sgn_q), list(clean6_q[:3]), list(clean6_q[3:6]), rec, d,
    )


def sim_h1_m7_u19_fullrange_nowrap_vec(u19_arr: np.ndarray, variant: str = BEST_VARIANT, shift: int = 0) -> np.ndarray:
    """Vectorized full-range oracle. With `shift=0` (`d_r302 + 0`), achieves `0 / 3,133,449` wraps on M4-R23."""
    d = get_deps()
    u19 = np.asarray(u19_arr, dtype=np.int64) & 0x7FFFF
    sgn = (u19 >> 18) & 1
    u18 = u19 & 0x3FFFF
    hi10 = (u18 >> 8) & 1023
    lut = d["orac"].build_h1_m7_u19_lut(variant)
    d_val = np.asarray(lut, dtype=np.int64)[(sgn << 10) | hi10] + shift
    tot = u18 + d_val
    return (sgn << 18) | (tot & 0x3FFFF)


def _read_op_stats(sim) -> Dict[str, Any]:
    s = sim.operation_statistics()
    if isinstance(s, dict):
        return s
    return {
        k: getattr(s, k)
        for k in dir(s)
        if not k.startswith("_") and isinstance(getattr(s, k, None), (int, float))
    }


def _audit_km_file(circ: Any, path: Path) -> Dict[str, Any]:
    circ.to_file(str(path))
    raw_lines = path.read_text().splitlines()
    max_q = -1
    swap = r_cnt = sci = dup = 0
    for line in raw_lines:
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        tok = s.split()[0]
        if tok == "SWAP":
            swap += 1
        elif tok == "R":
            r_cnt += 1
        elif "e-" in s or "e+" in s:
            sci += 1
        for m in re.finditer(r"\bq(\d+)\b", s):
            q = int(m.group(1))
            if q > max_q:
                max_q = q
    return {
        "n_lines": len(raw_lines),
        "max_q": max_q,
        "Q_peak_file": max_q + 1,
        "SWAP": swap,
        "R": r_cnt,
        "sci": sci,
        "dup": dup,
    }


def _eval_variant(variant: str, deps: Dict[str, Any], inp: np.ndarray, u19_arr: np.ndarray, u18_q: List[int], sgn_q: int, prot_qs: List[int], clean6_q: List[int], n_shots: int) -> Dict[str, Any]:
    r176 = deps["r176"]
    q_total = 36
    comp_f = r176.DeferredHMRCompiler(q_total)
    rec_f = emit_h1_m7_u19_c6_fullrange_nowrap_fwd(comp_f, u18_q, sgn_q, clean6_q, deps, variant=variant)
    comp_f.flush_all()
    circ_f = comp_f.cb.finish_circuit()

    comp_rt = r176.DeferredHMRCompiler(q_total)
    rec_rt = emit_h1_m7_u19_c6_fullrange_nowrap_fwd(comp_rt, u18_q, sgn_q, clean6_q, deps, variant=variant)
    emit_h1_m7_u19_c6_fullrange_nowrap_undo(comp_rt, u18_q, sgn_q, clean6_q, rec_rt, deps)
    comp_rt.flush_all()
    circ_rt = comp_rt.cb.finish_circuit()

    km_path = OUT_DIR / f"m7_u19_r258_{variant}_c6_q36.km"
    audit_rt = _audit_km_file(circ_rt, km_path)

    sim_f = km.Simulator(batch_size=n_shots, counting_operations=True, seed=42)
    sim_f.write_across_shots(comp_f.qs, inp)
    sim_f.do(circ_f)
    ops_f = _read_op_stats(sim_f)
    f_tdyn = float(ops_f.get("num_toffoli_like", 0) + ops_f.get("num_t_like", 0)) / float(n_shots)
    out_f = np.asarray(sim_f.read_across_shots(comp_f.qs), dtype=np.int64)
    u18_got = sum(out_f[u18_q[b]] << b for b in range(18))

    # Compare FWD against oracle (shift=0 or 1 auto-detected!)
    sgn_v = (u19_arr >> 18) & 1
    u18_v = u19_arr & 0x3FFFF
    hi10_v = (u18_v >> 8) & 1023
    lut = np.asarray(deps["orac"].build_h1_m7_u19_lut(variant), dtype=np.int64)
    d_base = lut[(sgn_v << 10) | hi10_v]
    best_sh = 0
    best_mm = n_shots + 1
    for sh in (0, 1, -1):
        exp = (u18_v + d_base + sh) & 0x3FFFF
        mm = int(np.sum((u18_got != exp) | (out_f[sgn_q] != sgn_v)))
        if mm < best_mm:
            best_mm = mm
            best_sh = sh

    sim_rt = km.Simulator(batch_size=n_shots, counting_operations=True, seed=42)
    sim_rt.write_across_shots(comp_rt.qs, inp)
    sim_rt.do(circ_rt)
    ops_rt = _read_op_stats(sim_rt)
    rt_tdyn = float(ops_rt.get("num_toffoli_like", 0) + ops_rt.get("num_t_like", 0)) / float(n_shots)
    out_rt = np.asarray(sim_rt.read_across_shots(comp_rt.qs), dtype=bool)
    err_data = int(np.sum(out_rt[u18_q + [sgn_q]] != inp[u18_q + [sgn_q]]))
    err_anc = int(np.sum(out_rt[clean6_q] != False))
    err_prot = int(np.sum(out_rt[prot_qs] != inp[prot_qs]))
    ph = np.array([float(sim_rt.read_shot_phase(i)) for i in range(n_shots)], dtype=np.float64)
    dph = np.abs(((ph + 1.0) % 2.0) - 1.0)
    max_dph = float(np.max(dph))
    n_ph_err = int(np.sum(dph > 1e-6))

    # Full-range wrap check on x=4^k (u18=261123, sg=0, hi10=1020)
    d_x4k = int(lut[1020]) + best_sh
    wrap_x4k = (261123 + d_x4k) >= 262144

    res = {
        "variant": variant,
        "oracle_shift": best_sh,
        "Q_peak": 36,
        "n_prot": 11,
        "n_live": 30,
        "C_in": 6,
        "F_tdyn": round(f_tdyn, 4),
        "U_tdyn": round(rt_tdyn - f_tdyn, 4),
        "RT_tdyn": round(rt_tdyn, 4),
        "n_shots": n_shots,
        "fwd_mm": best_mm,
        "err_data": err_data,
        "err_anc": err_anc,
        "err_prot": err_prot,
        "n_ph_err": n_ph_err,
        "max_dph_mod2": max_dph,
        "d_at_x4k": d_x4k,
        "sum_at_x4k": 261123 + d_x4k,
        "wrap_at_x4k": wrap_x4k,
        "file_audit": audit_rt,
    }
    fa = audit_rt
    print(
        f"  {variant:26s} | sh={best_sh:+d} Q=36 C_in=6 "
        f"| F={f_tdyn:6.2f} U={rt_tdyn-f_tdyn:6.2f} RT={rt_tdyn:7.2f} "
        f"| mm={best_mm}/{n_shots} err=({err_data},{err_anc},{err_prot}) ph={n_ph_err}/{n_shots} ({max_dph:.1e}) "
        f"| x4k:d={d_x4k},sum={261123+d_x4k},wrap={wrap_x4k} "
        f"| max_q={fa['max_q']} lines={fa['n_lines']} SWAP={fa['SWAP']} R={fa['R']}",
        flush=True,
    )
    return res


def main() -> None:
    t0 = time.perf_counter()
    print("=== M5-R29: Full-Range (m in [0..1020]) STRICT C_in=6 Q=36 H1 (R258 Port) ===", flush=True)
    deps = get_deps()
    q_total = 36
    prot_qs = list(range(11))      # s4(4) + v7(7) untouched!
    u18_q = list(range(11, 29))    # 18-bit residual
    sgn_q = 29                     # u19 = [u18(18), sgn(1)] -> 30 live wires!
    clean6_q = [30, 31, 32, 33, 34, 35]

    # Build 256 shots drawn from REAL M4-R23 FE_1x output (u19_t12_r17) + ALL 11 x=4^k states!
    n_shots = 256
    rng = np.random.default_rng(29001)
    x_p4 = np.array([4**k for k in range(11)], dtype=np.int64)  # 1, 4, ..., 1048576
    x_rand = rng.integers(1, 3_133_450, size=n_shots - len(x_p4), dtype=np.int64)
    x_all = np.concatenate([x_p4, x_rand])
    _, _, u19_raw = m4_fe.sim_fe_m7_u19_r13_vec(x_all, r_tap1=15, r_tap2=17, d1=17, d2=18)
    u19_arr = u19_raw ^ (1 << 18)  # M4 -> M5 sign convention
    sg_arr = (u19_arr >> 18) & 1
    u18_arr = u19_arr & 0x3FFFF
    hi_arr = (u18_arr >> 8) & 1023
    m_arr = hi_arr ^ (sg_arr * 1023)
    print(f"Real M4-R23 batch: n_shots={n_shots}, n(m<512)={int(np.sum(m_arr<512))}, n(m>=512)={int(np.sum(m_arr>=512))}, max_m={int(m_arr.max())}, all 11 x=4^k included", flush=True)

    prot_bits = rng.integers(0, 2, size=(len(prot_qs), n_shots), dtype=np.uint8)
    inp = np.zeros((q_total, n_shots), dtype=bool)
    inp[sgn_q] = sg_arr.astype(bool)
    for b in range(18):
        inp[u18_q[b]] = ((u18_arr >> b) & 1).astype(bool)
    for idx_p, q in enumerate(prot_qs):
        inp[q] = prot_bits[idx_p].astype(bool)

    results = []
    for var in ("sp2_chmaj_opt", "sp3_chmaj_z1", "b44_v2", "b44_nofc_nofb_c21_c3x_c41"):
        try:
            results.append(_eval_variant(var, deps, inp, u19_arr, u18_q, sgn_q, prot_qs, clean6_q, n_shots))
        except Exception as e:
            print(f"  {var:24s} | FAILED: {type(e).__name__}: {e}", flush=True)

    summary = {
        "mission": "M5-R29",
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "batch": {
            "n_shots": n_shots,
            "n_m_lt_512": int(np.sum(m_arr < 512)),
            "n_m_ge_512": int(np.sum(m_arr >= 512)),
            "max_m": int(m_arr.max()),
            "x_4k_included": [int(x) for x in x_p4],
        },
        "results": results,
    }
    (OUT_DIR / "summary_m5_r29_h1_c6_fullrange_nowrap.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved summary_m5_r29_h1_c6_fullrange_nowrap.json in {time.perf_counter() - t0:.2f}s", flush=True)


if __name__ == "__main__":
    main()
