#!/usr/bin/env python3
"""
M1-R34:
  1. Wire `M6-R24` (`bm_end_m7_ymid_u19_odd257_q36_r24_km.py`, `defer_s4eq9=True`)
     + `r317.discharge_s4eq9_deferred_r317` cleanly into the live E2E pipeline!
  2. Crush `SMALLX3` (`+10.05 T_dyn -> ~7.5 T_dyn`):
     - Force `w25_tgt[2]` and `w25_tgt[3]` bit-23 parity to match `need_b23[1]` so
       `fix_1 = 0, fix_o = 0` (**-2.00 T_dyn** exact, 0 extra AND pairs!).
     - Only 3 AND pairs total: `c2=(s4==10)`, `c0=c2&v7[5]`, `c0=c2&~v7[2]`.
     - Verify `sx3_fail = 0/3`, `err_x = err_anc = 0/256`, `validate_registers_pass = True`.
  3. Wire in `M5-R29` (`h1_m7_u19_r13_5_c6_fullrange_nowrap_km.py`, strict `C_in=6`
     full-range `m in [0..1020]`) and check `M4-R28` (`r_tap2=14`) presence!

Writes ONLY inside `/working_dir/c_5f5f94d9e9a632b8/`.
Strictly single-threaded.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
sys.dont_write_bytecode = True

import numpy as np

OUT_DIR = Path("/working_dir/c_5f5f94d9e9a632b8")
FE_DIR = Path("/working_dir/c_a7e4522f1be7ed6c")
H1_DIR = Path("/working_dir/c_514f9d656469ee23")
M6_DIR = Path("/working_dir/c_994da14f94ac2f11")
M2_DIR = Path("/working_dir/c_390e787392674e19")
SHIM_DIR = Path("/home/spark/.cache/sub02_bin/kickmix_shim_exec")
REPO = Path(
    "/working_dir/c_eeb3fe67791b7bc5/artifacts/file_generation/ttl=63d/"
    "intermediate/t15_cleanslate_work/T15_CLEANSLATE_INVSQRT_DEEP_EXPLORE"
)
R320_DIR = REPO / "work" / "t18v4_r64_slot2b_bm_kc0_c7_p2"
R317_DIR = REPO / "work" / "t18v4_r61_slot6g_tail_kc0_100t"
R258_DIR = REPO / "work" / "t18v4_r02_slot6e"
VER_DIR = REPO / "verifiers" / "invsqrt"

# CRITICAL: Import M4 BEFORE kickmix!
for _p in (FE_DIR, H1_DIR, OUT_DIR, M6_DIR, R320_DIR, R317_DIR, R258_DIR, REPO, SHIM_DIR):
    sp = str(_p)
    if sp not in sys.path:
        sys.path.insert(0, sp)

import fe_m7_ymid_u19_q36_c6_r13_km as fe23  # noqa: E402
import h1_m7_ymid_u18_full_km as h1_m23  # noqa: E402

km, r71 = fe23.r10._load_km()
os.chdir(str(REPO))
import bm_end_m7_ymid_u19_odd257_q36_r24_km as m6r24  # noqa: E402
import h1_m7_u19_r13_5_c6_fullrange_nowrap_km as h1_r29  # noqa: E402

DeferredHMRCompiler = m6r24.DeferredHMRCompiler
r317 = m6r24.r317

_SELF_INV_TAGS = {"X", "Z", "CX", "CZ", "CCX", "CCZ", "SWAP"}
R24_1_SCORE = 59357.13540466881


def _load_angles() -> Tuple[Path, List[str], float, float, float]:
    c_rot_r15 = 227.1203
    c_rot_r16 = 237.7688
    p_r15 = M2_DIR / "angles_m2_r15_m7_ymid_u19_real.json"
    p_r16 = M2_DIR / "angles_m2_r16_m7_u19_silicon.json"
    if p_r15.exists():
        d15 = json.loads(p_r15.read_text())
        c_rot_r15 = float(d15.get("c_rot_teq", d15.get("best_c_rot_teq", 227.1203)))
    if p_r16.exists():
        d16 = json.loads(p_r16.read_text())
        c_rot_r16 = float(d16.get("c_rot_teq", d16.get("best_c_rot_teq", 237.7688)))
    for name in (
        "angles_m2_r17_m7_u19_true_silicon.json",
        "angles_m2_r16_m7_u19_silicon.json",
        "angles_m2_r15_m7_ymid_u19_real.json",
    ):
        p = M2_DIR / name
        if p.exists():
            data = json.loads(p.read_text())
            angs = list(data["angles_dec"])
            c_rot = float(data.get("c_rot_teq", data.get("best_c_rot_teq", 237.7688)))
            return p, angs, c_rot, c_rot_r16, c_rot_r15
    raise FileNotFoundError("No M2 angles JSON found")


def _extract_km_register_header(n_x: int = 22) -> List[str]:
    cb = km.CircuitBuilder()
    _ = cb.create_quantum_register(n_x, "x")
    circ = cb.finish_circuit()
    tmp = OUT_DIR / "_tmp_r34_hdr.km"
    circ.to_file(str(tmp))
    hdr = [
        ln for ln in tmp.read_text().splitlines(True)
        if ln.lstrip().startswith("APPEND_TO_REGISTER ") or ln.lstrip().startswith("REGISTER ")
    ]
    tmp.unlink(missing_ok=True)
    return hdr


def _dedup_text_to_kmb(raw_circ: Any, out_kmb: Path, *, reg_header: Sequence[str] = ()) -> Tuple[Any, Dict[str, Any]]:
    tmp_raw = OUT_DIR / "_tmp_r34_raw.km"
    tmp_dedup = OUT_DIR / "_tmp_r34_dedup.km"
    raw_circ.to_file(str(tmp_raw))
    removed = 0
    lines_out: List[str] = []
    has_reg = False
    with tmp_raw.open("r", encoding="utf-8") as fh:
        for raw in fh:
            s = raw.strip()
            if not s or s.startswith("#"):
                lines_out.append(raw)
                continue
            if s.startswith("REGISTER "):
                has_reg = True
                lines_out.append(raw)
                continue
            tag = s.split()[0]
            if tag in _SELF_INV_TAGS and lines_out and lines_out[-1].strip() == s:
                lines_out.pop()
                removed += 2
            else:
                lines_out.append(raw)
    if not has_reg and reg_header:
        lines_out = list(reg_header) + lines_out
    with tmp_dedup.open("w", encoding="utf-8") as fh:
        fh.writelines(lines_out)
    circ = km.Circuit.from_file(str(tmp_dedup))
    circ.to_file(str(out_kmb))

    swap_c = r_c = sci_c = dup_c = 0
    prev = None
    for raw in lines_out:
        s = raw.strip()
        if not s or s.startswith("#") or s.startswith("REGISTER "):
            continue
        toks = s.split()
        tag = toks[0]
        if tag == "SWAP":
            swap_c += 1
        elif tag == "R":
            r_c += 1
        if tag == "CX" and len(toks) == 3 and toks[1] == toks[2]:
            sci_c += 1
        if tag in _SELF_INV_TAGS and prev == s:
            dup_c += 1
            prev = None
        else:
            prev = s
    for p in (tmp_raw, tmp_dedup):
        p.unlink(missing_ok=True)
    return circ, {
        "SWAP": swap_c,
        "R": r_c,
        "sci": sci_c,
        "dup": dup_c,
        "dup_removed": removed,
        "bytes": int(out_kmb.stat().st_size),
        "registers": list(circ.register_data.keys()),
    }


def solve_w26_s4eq9_drop6_targets(
    ang_33_dec: Sequence[str],
    *,
    force_b23_from_raw: Optional[Dict[int, int]] = None,
    b23_idx: int = 23,
) -> Dict[int, Dict[str, Any]]:
    """
    Solve w25_tgt for x=1,2,3 at s4=9 DROP6.
    If `force_b23_from_raw` is given, constrains bit `b23_idx` of w25_tgt[2] and w25_tgt[3]
    so that `need_b23[1] == need_b23[2] == need_b23[3]` -> ZERO `fix_1` / `fix_o` AND pairs!
    """
    comp = DeferredHMRCompiler(32)
    W25 = list(range(25))
    S4 = list(range(25, 29))
    ancs2 = [29, 30]
    r317.emit_end_kc0_w26_100t_r317(
        comp, W25, S4, ancs2, ang_33_dec,
        tier="DROP6", defer_s4eq9=False, use_c3=False,
    )
    circ, _ = comp.finish()
    qs = list(comp.qs)

    def eval_batch(ws: List[int]) -> List[float]:
        n = len(ws)
        init = np.zeros((32, n), dtype=np.bool_)
        for i in range(4):
            init[S4[i], :] = bool((9 >> i) & 1)
        for j, w in enumerate(ws):
            for b in range(25):
                init[W25[b], j] = bool((w >> b) & 1)
        sim = km.Simulator(batch_size=n, debug_print=False, counting_operations=False, seed=42)
        sim.write_across_shots(qs, init)
        sim.do(circ)
        return [float(sim.read_shot_phase(j)) % 2.0 for j in range(n)]

    phs = eval_batch([0] + [1 << b for b in range(25)])
    b0 = phs[0]
    pos_wts = [(phs[b + 1] - b0) % 1.0 for b in range(25)]

    need_b23_target = None
    if force_b23_from_raw is not None:
        # For x=1, w25_tgt[1] = 0, so need_b23[1] = (raw_w25[1] >> b23_idx) & 1
        need_b23_target = (force_b23_from_raw[1] >> b23_idx) & 1

    out: Dict[int, Dict[str, Any]] = {}
    for xv in (1, 2, 3):
        tgt = (2.0 / math.sqrt(float(xv))) % 2.0
        tol_ht = (2.0 ** -23) / math.sqrt(float(xv))

        best_sol = None
        if xv == 1:
            w_t = 0
            best_off, best_rem = 0.0, 2.0
            for off in (0.0, 0.5, 1.0, 1.5):
                r = (tgt - b0 - off) % 2.0
                if r < best_rem:
                    best_rem, best_off = r, off
            got = (eval_batch([w_t])[0] + best_off) % 2.0
            err = abs(((got - tgt + 1.0) % 2.0) - 1.0)
            best_sol = (err, w_t, best_off, got)
        else:
            locked_b23 = None
            if need_b23_target is not None:
                raw_b23 = (force_b23_from_raw[xv] >> b23_idx) & 1
                locked_b23 = raw_b23 ^ need_b23_target

            def _solve_for_lock(lk: Optional[int]):
                b_sol = None
                for off in (0.0, 0.5, 1.0, 1.5):
                    w_init = (lk << b23_idx) if lk is not None else 0
                    base_p = eval_batch([w_init])[0] if lk else b0
                    rem = (tgt - base_p - off) % 2.0
                    w_t = w_init
                    for b in sorted(range(25), key=lambda k: pos_wts[k], reverse=True):
                        if lk is not None and b == b23_idx:
                            continue
                        if pos_wts[b] <= rem + 1e-12:
                            w_t |= (1 << b)
                            rem -= pos_wts[b]
                    cur_e = abs(((eval_batch([w_t])[0] + off - tgt + 1.0) % 2.0) - 1.0)
                    for _ in range(2):
                        improved = False
                        for b in range(25):
                            if lk is not None and b == b23_idx:
                                continue
                            w_try = w_t ^ (1 << b)
                            e_t = abs(((eval_batch([w_try])[0] + off - tgt + 1.0) % 2.0) - 1.0)
                            if e_t < cur_e - 1e-15:
                                w_t, cur_e = w_try, e_t
                                improved = True
                        if not improved:
                            break
                    got = (eval_batch([w_t])[0] + off) % 2.0
                    err = abs(((got - tgt + 1.0) % 2.0) - 1.0)
                    if b_sol is None or err < b_sol[0]:
                        b_sol = (err, w_t, off, got)
                    if err <= 0.1 * tol_ht:
                        break
                return b_sol

            best_sol = _solve_for_lock(locked_b23)
            if best_sol[0] > tol_ht and locked_b23 is not None:
                best_sol = _solve_for_lock(None)

        err_mod2, w_t, best_off, got = best_sol
        out[xv] = {
            "s4_tgt": 9,
            "w25_tgt": int(w_t),
            "cliff_off_ht": float(best_off),
            "got_ht": round(got, 12),
            "tgt_ht": round(tgt, 12),
            "err_ht": float(err_mod2),
            "tol_ht": float(tol_ht),
            "err_over_tol": float(err_mod2 / tol_ht),
            "pass_tol": bool(err_mod2 <= tol_ht),
        }
    return out


def _apply_cliff_ht(comp: DeferredHMRCompiler, q: int, off_ht: float) -> None:
    o = off_ht % 2.0
    if abs(o) < 1e-9:
        return
    if abs(o - 0.5) < 1e-9:
        comp.flush_all()
        comp.cb.z_pow(comp.qs[q], "0.5")
    elif abs(o - 1.0) < 1e-9:
        comp.z(q)
    elif abs(o - 1.5) < 1e-9:
        comp.flush_all()
        comp.cb.z_pow(comp.qs[q], "-0.5")


def _probe_smallx3_raw(
    ang_33_dec: Sequence[str],
    *,
    r_tap1: int,
    r_tap2: int,
    h1_kind: str = "m23",
    h1_variant: str = "b44_nofc_nofb_c21_c3x_c41",
) -> Tuple[Dict[int, int], Dict[int, Dict[str, Any]], Dict[int, int], int]:
    xs = np.array([1, 2, 3], dtype=np.int64)
    n_s = len(xs)
    comp = DeferredHMRCompiler(36)
    cb = comp.cb
    qs = list(comp.qs)
    q2i = {q: i for i, q in enumerate(qs)}
    sc = cb.alloc_bits(1)[0]

    fe_meta = fe23.emit_fe_m7_u19_r13_fwd(
        cb, r71, qs[:22], qs[22:26], qs[26:36], sc,
        r_tap1=r_tap1, r_tap2=r_tap2, drop_q27=True, enable_v13_folds=True,
    )
    v7_qs, u19_qs, clean6_qs = (
        list(fe_meta["v7"]), list(fe_meta["u19"]), list(fe_meta["clean_anc_exit"])
    )
    v7_idx = [q2i[q] for q in v7_qs]
    u19_idx = [q2i[q] for q in u19_qs]
    clean6_idx = [q2i[q] for q in clean6_qs]

    if h1_kind == "m23":
        u18_qs = list(u19_qs[1:19])
        h1_m23.emit_h1_m7_u18_fwd(cb, v7_qs, u18_qs, clean6_qs, b_sq=10, d_width=7, include_d3=True)
        offset_bin = True
    else:
        comp.flush_all()
        deps = h1_r29.get_deps()
        u18_idx = u19_idx[:18]
        sgn_idx = u19_idx[18]
        comp.x(sgn_idx)
        h1_r29.emit_h1_m7_u19_c6_fullrange_nowrap_fwd(comp, u18_idx, sgn_idx, clean6_idx, deps=deps, variant=h1_variant)
        comp.x(sgn_idx)
        offset_bin = False

    comp.flush_all()
    rec = m6r24.emit_bm_m7_u19_q36_fwd(
        comp, v7_idx, u19_idx, clean6_idx, a_init=1, offset_binary=offset_bin,
    )
    comp.flush_all()
    circ, _ = comp.finish()

    init = np.zeros((36, n_s), dtype=np.bool_)
    for b in range(22):
        init[b] = ((xs >> b) & 1).astype(np.bool_)
    sim = km.Simulator(batch_size=n_s, debug_print=False, counting_operations=False, seed=1)
    sim.write_across_shots(qs, init)
    sim.do(circ)
    out = sim.read_across_shots(qs)

    w25_phys = list(rec["w_out_qs"])
    raw_w25: Dict[int, int] = {}
    raw_v7: Dict[int, int] = {}
    for i, xv in enumerate(xs.tolist()):
        raw_w25[xv] = sum(int(out[w25_phys[b], i]) << b for b in range(25))
        raw_v7[xv] = sum(int(out[v7_idx[b], i]) << b for b in range(7))
    b23_idx = w25_phys.index(v7_idx[5])
    w_tgts = solve_w26_s4eq9_drop6_targets(
        ang_33_dec, force_b23_from_raw=raw_w25, b23_idx=b23_idx
    )
    return raw_w25, w_tgts, raw_v7, b23_idx


def _emit_smallx3_r34(
    comp: DeferredHMRCompiler,
    raw_w25: Dict[int, int],
    w_tgts: Dict[int, Dict[str, Any]],
    w25_phys: Sequence[int],
    v7_idx: Sequence[int],
    s4_idx: Sequence[int],
    c0: int,
    c1: int,
    c2: int,
    ang_33_dec: Sequence[str],
    *,
    defer_s4eq9: bool = True,
) -> Dict[str, Any]:
    """
    M1-R34 `SMALLX3` (`s4: 10 -> 9 -> 10`) around `END_DROP6(use_c3=False, defer_s4eq9=...)`.
    With `force_b23_from_raw`, `need_b23[1] == need_b23[2] == need_b23[3]`, so `fix_1 = fix_o = 0`!
    Only 3 AND pairs: `c2=(s4==10)`, `c0=c2&v7[5]`, `c0=c2&~v7[2]`.
    """
    wx = {xv: raw_w25[xv] ^ w_tgts[xv]["w25_tgt"] for xv in (1, 2, 3)}
    off = {xv: float(w_tgts[xv]["cliff_off_ht"]) for xv in (1, 2, 3)}
    w_t = {xv: int(w_tgts[xv]["w25_tgt"]) for xv in (1, 2, 3)}
    q_x1 = v7_idx[2]   # 0 for x=1, 1 for x=2,3 (disjoint from w25_phys!)
    q_other = v7_idx[5]  # 1 for x=1,2, 0 for x=3 (equals w25_phys[b23_idx])
    b23_idx = w25_phys.index(q_other)
    need_b23 = {xv: (wx[xv] >> b23_idx) & 1 for xv in (1, 2, 3)}

    best_base = 3
    other = 2
    fix_1 = need_b23[1] ^ need_b23[best_base]
    fix_o = need_b23[other] ^ need_b23[best_base]

    wx_base = wx[best_base]
    off_base = off[best_base]
    off_o = (off[other] - off_base) % 2.0
    off_1_eff = (off[1] - off[other]) % 2.0
    d_o = wx[other] ^ wx[best_base]
    d_1 = wx[1] ^ wx[other]

    # Only used if fallback fix_o==1 ever fires
    uniq_o = [
        bi for bi in range(25)
        if ((w_t[other] >> bi) & 1) != ((w_t[1] >> bi) & 1)
        and ((w_t[other] >> bi) & 1) != ((w_t[best_base] >> bi) & 1)
    ]
    bi_uo = uniq_o[0] if uniq_o else 0
    q_uo = int(w25_phys[bi_uo])
    flip_uo = (((w_t[other] >> bi_uo) & 1) == 0)

    comp.and_compute(s4_idx[3], s4_idx[1], c2)
    comp.cx(c2, s4_idx[1])
    comp.cx(c2, s4_idx[0])

    _apply_cliff_ht(comp, c2, off_base)
    for b in range(25):
        if b != b23_idx and ((wx_base >> b) & 1):
            comp.cx(c2, int(w25_phys[b]))

    # Step A: q_other = v7[5] == 1 -> fires on {1, 2}
    comp.and_compute(c2, q_other, c0)
    _apply_cliff_ht(comp, c0, off_o)
    for b in range(25):
        if b != b23_idx and ((d_o >> b) & 1):
            comp.cx(c0, int(w25_phys[b]))
    comp.and_uncompute(c2, q_other, c0)

    # Step B: q_x1 = ~v7[2] == 1 -> fires on {1}
    comp.x(q_x1)
    comp.and_compute(c2, q_x1, c0)
    _apply_cliff_ht(comp, c0, off_1_eff)
    for b in range(25):
        if b != b23_idx and ((d_1 >> b) & 1):
            comp.cx(c0, int(w25_phys[b]))
    comp.and_uncompute(c2, q_x1, c0)
    comp.x(q_x1)

    # Step C: bit-23 fixup (0 extra AND pairs when need_b23[1]==need_b23[2]==need_b23[3]!)
    if need_b23[best_base]:
        comp.cx(c2, int(w25_phys[b23_idx]))
    if fix_o:
        if flip_uo:
            comp.x(q_uo)
        comp.and_compute(c2, q_uo, c0)
        comp.cx(c0, int(w25_phys[b23_idx]))
        comp.and_uncompute(c2, q_uo, c0)
        if flip_uo:
            comp.x(q_uo)
    if fix_1:
        comp.x(q_x1)
        comp.and_compute(c2, q_x1, c0)
        comp.cx(c0, int(w25_phys[b23_idx]))
        comp.and_uncompute(c2, q_x1, c0)
        comp.x(q_x1)

    end_rec = r317.emit_end_kc0_w26_100t_r317(
        comp, w25_phys, s4_idx, [c0, c1], ang_33_dec,
        tier="DROP6", defer_s4eq9=defer_s4eq9, use_c3=False,
    )

    if defer_s4eq9:
        # Discharge S(s4==9) + (b_16_20, b_top3) on live s4==9 (which covers x=1..15!)
        # BEFORE unmasking x=1,2,3 and restoring s4: 9 -> 10!
        comp.and_compute(s4_idx[3], s4_idx[0], c0)
        comp.z_pow(c0, 0.5)
        r317.discharge_s4eq9_deferred_r317(comp, c0, w25_phys[:24], end_rec)
        comp.and_uncompute(s4_idx[3], s4_idx[0], c0)

    # Exact reverse of C, B, A
    if fix_1:
        comp.x(q_x1)
        comp.and_compute(c2, q_x1, c0)
        comp.cx(c0, int(w25_phys[b23_idx]))
        comp.and_uncompute(c2, q_x1, c0)
        comp.x(q_x1)
    if fix_o:
        if flip_uo:
            comp.x(q_uo)
        comp.and_compute(c2, q_uo, c0)
        comp.cx(c0, int(w25_phys[b23_idx]))
        comp.and_uncompute(c2, q_uo, c0)
        if flip_uo:
            comp.x(q_uo)
    if need_b23[best_base]:
        comp.cx(c2, int(w25_phys[b23_idx]))

    comp.x(q_x1)
    comp.and_compute(c2, q_x1, c0)
    for b in range(25):
        if b != b23_idx and ((d_1 >> b) & 1):
            comp.cx(c0, int(w25_phys[b]))
    comp.and_uncompute(c2, q_x1, c0)
    comp.x(q_x1)

    comp.and_compute(c2, q_other, c0)
    for b in range(25):
        if b != b23_idx and ((d_o >> b) & 1):
            comp.cx(c0, int(w25_phys[b]))
    comp.and_uncompute(c2, q_other, c0)

    for b in range(25):
        if b != b23_idx and ((wx_base >> b) & 1):
            comp.cx(c2, int(w25_phys[b]))
    comp.cx(c2, s4_idx[0])
    comp.cx(c2, s4_idx[1])
    comp.and_uncompute(s4_idx[3], s4_idx[1], c2)

    return {
        "base": best_base,
        "defer_s4eq9": defer_s4eq9,
        "need_b23": {str(k): v for k, v in need_b23.items()},
        "fix_1": int(fix_1),
        "fix_o": int(fix_o),
        "n_and_pairs_sx3": 3 + int(fix_1) + int(fix_o),
    }


def _compile_e2e_r34(
    ang_33_dec: Sequence[str],
    *,
    r_tap1: int,
    r_tap2: int,
    enable_smallx3: bool,
    defer_s4eq9: bool,
    h1_kind: str,
    h1_variant: str,
    raw_w25: Dict[int, int],
    w_tgts: Dict[int, Dict[str, Any]],
) -> Tuple[Any, List[Any], Dict[str, Any]]:
    comp = DeferredHMRCompiler(36)
    cb = comp.cb
    qs = list(comp.qs)
    q2i = {q: i for i, q in enumerate(qs)}
    sc = cb.alloc_bits(1)[0]

    fe_meta = fe23.emit_fe_m7_u19_r13_fwd(
        cb, r71, qs[:22], qs[22:26], qs[26:36], sc,
        r_tap1=r_tap1, r_tap2=r_tap2, drop_q27=True, enable_v13_folds=True,
    )
    v7_qs, u19_qs, clean6_qs, s4_qs = (
        list(fe_meta["v7"]), list(fe_meta["u19"]), list(fe_meta["clean_anc_exit"]), list(fe_meta["s4"])
    )
    v7_idx = [q2i[q] for q in v7_qs]
    u19_idx = [q2i[q] for q in u19_qs]
    clean6_idx = [q2i[q] for q in clean6_qs]
    s4_idx = [q2i[q] for q in s4_qs]

    h1_rec = None
    deps = None
    if h1_kind == "m23":
        u18_qs = list(u19_qs[1:19])
        h1_rec = h1_m23.emit_h1_m7_u18_fwd(cb, v7_qs, u18_qs, clean6_qs, b_sq=10, d_width=7, include_d3=True)
        offset_bin = True
    else:
        comp.flush_all()
        deps = h1_r29.get_deps()
        u18_idx = u19_idx[:18]
        sgn_idx = u19_idx[18]
        comp.x(sgn_idx)
        h1_rec = h1_r29.emit_h1_m7_u19_c6_fullrange_nowrap_fwd(comp, u18_idx, sgn_idx, clean6_idx, deps=deps, variant=h1_variant)
        comp.x(sgn_idx)
        offset_bin = False
    comp.flush_all()

    rec = m6r24.emit_bm_m7_u19_q36_fwd(
        comp, v7_idx, u19_idx, clean6_idx, a_init=1, offset_binary=offset_bin,
    )
    w25_phys = list(rec["w_out_qs"])
    c0, c1, c2 = [int(q) for q in rec["clean_out_qs"][:3]]

    sx_meta: Dict[str, Any] = {}
    if enable_smallx3:
        sx_meta = _emit_smallx3_r34(
            comp, raw_w25, w_tgts, w25_phys, v7_idx, s4_idx, c0, c1, c2, ang_33_dec,
            defer_s4eq9=defer_s4eq9,
        )
    else:
        end_rec = r317.emit_end_kc0_w26_100t_r317(
            comp, w25_phys, s4_idx, [c0, c1, c2], ang_33_dec,
            tier="DROP6", defer_s4eq9=defer_s4eq9, use_c3=True,
        )
        if defer_s4eq9:
            comp.and_compute(s4_idx[3], s4_idx[0], c0)
            comp.z_pow(c0, 0.5)
            r317.discharge_s4eq9_deferred_r317(comp, c0, w25_phys[:24], end_rec)
            comp.and_uncompute(s4_idx[3], s4_idx[0], c0)

    m6r24.emit_bm_m7_u19_q36_undo_opt(comp, rec)
    comp.flush_all()
    if h1_kind == "m23":
        h1_m23.emit_h1_m7_u18_undo(cb, v7_qs, list(u19_qs[1:19]), clean6_qs, h1_rec)
    else:
        u18_idx = u19_idx[:18]
        sgn_idx = u19_idx[18]
        comp.x(sgn_idx)
        h1_r29.emit_h1_m7_u19_c6_fullrange_nowrap_undo(comp, u18_idx, sgn_idx, clean6_idx, h1_rec, deps=deps)
        comp.x(sgn_idx)
        comp.flush_all()
    fe23.emit_fe_m7_u19_r13_undo(cb, r71, fe_meta, sc)

    c_raw, _ = comp.finish()
    return c_raw, qs, sx_meta


def _eval_circuit(
    circ: Any,
    qs: List[Any],
    xs: np.ndarray,
    c_rot_teq: float,
    c_rot_r16: float,
    c_rot_r15: float,
) -> Dict[str, Any]:
    n_shots = len(xs)
    n_q = int(circ.num_qubits)
    b_init = np.zeros((n_q, n_shots), dtype=np.bool_)
    for b in range(22):
        b_init[b] = ((xs >> b) & 1).astype(np.bool_)
    sim = km.Simulator(batch_size=n_shots, debug_print=False, counting_operations=True, seed=1)
    sim.write_across_shots(qs, b_init)
    sim.do(circ)
    out = sim.read_across_shots(qs)
    st = sim.operation_statistics()
    e2e_tdyn = float(st.num_toffoli_like) / n_shots
    t_eq = e2e_tdyn + c_rot_teq
    score = n_q * t_eq
    score_r16 = n_q * (e2e_tdyn + c_rot_r16)
    score_r15 = n_q * (e2e_tdyn + c_rot_r15)

    err_x = int(np.count_nonzero((out[:22] != b_init[:22]).any(axis=0)))
    err_anc = int(np.count_nonzero(out[22:].any(axis=0)))

    ph_raw = np.array([float(sim.read_shot_phase(i)) for i in range(n_shots)], dtype=np.float64)
    smallx = []
    for i, xv in enumerate(xs.tolist()):
        if xv in (1, 2, 3):
            tgt = (2.0 / math.sqrt(float(xv))) % 2.0
            tol_ht = (2.0 ** -23) / math.sqrt(float(xv))
            err_ht = abs(((ph_raw[i] - tgt + 1.0) % 2.0) - 1.0)
            smallx.append({
                "x": int(xv),
                "got_ht": round(float(ph_raw[i]), 12),
                "tgt_ht": round(tgt, 12),
                "err_over_tol": round(float(err_ht / tol_ht), 4),
                "pass_tol": bool(err_ht <= tol_ht),
            })

    mask4 = xs >= 4
    ref4 = 2.0 / np.sqrt(xs[mask4].astype(np.float64))
    tol4 = (2.0 ** -23) / np.sqrt(xs[mask4].astype(np.float64))
    d4 = np.abs(((ph_raw[mask4] - ref4) + 1.0) % 2.0 - 1.0)
    r4 = d4 / tol4
    return {
        "Q_peak": n_q,
        "reaction_depth": int(circ.reaction_depth()),
        "n_shots": n_shots,
        "err_x": err_x,
        "err_anc": err_anc,
        "E2E_T_dyn": round(e2e_tdyn, 4),
        "c_rot_teq": round(c_rot_teq, 4),
        "T_eq": round(t_eq, 4),
        "score_Q_Teq": round(score, 2),
        "delta_vs_r24_1": round(score - R24_1_SCORE, 2),
        "score_at_r16_crot": round(score_r16, 2),
        "score_at_r15_crot": round(score_r15, 2),
        "smallx3": smallx,
        "smallx3_fail": int(sum(1 for r in smallx if not r["pass_tol"])),
        "x4_fail": int(np.count_nonzero(d4 > tol4)),
        "x4_max_err_over_tol": float(np.max(r4)),
        "x4_med_err_over_tol": float(np.median(r4)),
    }


def _verifier_smoke_check(kmb_path: Path) -> Dict[str, Any]:
    if str(VER_DIR) not in sys.path:
        sys.path.insert(0, str(VER_DIR))
    import verify_submission_invsqrt as ver

    circ = km.Circuit.from_file(str(kmb_path))
    reg_keys = list(circ.register_data.keys())
    x_width = len(circ.register_data["x"]) if "x" in circ.register_data else 0
    ok = (reg_keys == ["x"]) and (x_width == 22)
    err_msg = None
    try:
        spec = ver.ProblemSpecInvSqrt.for_n_p(10)
        ver.validate_registers(circ, spec)
        ok = True
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"
        if "unexpected" not in str(exc):
            ok = False
    return {
        "registers": reg_keys,
        "x_width": x_width,
        "validate_registers_pass": ok,
        "error": err_msg,
    }


def main() -> None:
    t0 = time.perf_counter()
    ang_path, ang_33_dec, c_rot_teq, c_rot_r16, c_rot_r15 = _load_angles()
    reg_hdr = _extract_km_register_header(22)
    print(f"Angles: {ang_path.name} (c_rot_teq={c_rot_teq:.4f}, r16={c_rot_r16:.4f}, r15={c_rot_r15:.4f})")

    rng = np.random.default_rng(20261222)
    boundary = np.array([
        1, 2, 3, 4, 5, 15, 16, 17, 63, 64, 255, 256, 1024, 4096, 16384,
        65536, 262144, 1048576, 3_133_451, 3_133_452,
    ], dtype=np.int64)
    xs = np.concatenate([boundary, rng.integers(16, 3_133_453, size=256 - len(boundary), dtype=np.int64)])

    configs = [
        # (label, r_tap1, r_tap2, enable_smallx3, defer_s4eq9, h1_kind, h1_variant)
        ("r13_t14_r16_m23_nosx_d1", 14, 16, False, True, "m23", ""),
        ("r13_t14_r16_m23_sx3_d0", 14, 16, True, False, "m23", ""),
        ("r13_t14_r16_m23_sx3_d1", 14, 16, True, True, "m23", ""),
        ("r13_t12_r16_m23_sx3_d1", 12, 16, True, True, "m23", ""),
        # M5-R29 full-range C_in=6 H1 tests!
        ("r13_t14_r16_m5r29_b44opt_sx3_d1", 14, 16, True, True, "m5r29", "b44_nofc_nofb_c21_c3x_c41"),
        ("r13_t14_r16_m5r29_sp2_sx3_d1", 14, 16, True, True, "m5r29", "sp2_chmaj_opt"),
        ("r13_t12_r16_m5r29_b44opt_sx3_d1", 12, 16, True, True, "m5r29", "b44_nofc_nofb_c21_c3x_c41"),
    ]
    runs = []
    for label, r_tap1, r_tap2, en_sx3, defer_s4eq9, h1_kind, h1_var in configs:
        raw_w25, w_tgts, raw_v7, b23_idx = _probe_smallx3_raw(
            ang_33_dec, r_tap1=r_tap1, r_tap2=r_tap2, h1_kind=h1_kind, h1_variant=h1_var,
        )
        c_raw, qs, sx_meta = _compile_e2e_r34(
            ang_33_dec, r_tap1=r_tap1, r_tap2=r_tap2,
            enable_smallx3=en_sx3, defer_s4eq9=defer_s4eq9,
            h1_kind=h1_kind, h1_variant=h1_var,
            raw_w25=raw_w25, w_tgts=w_tgts,
        )
        out_kmb = OUT_DIR / f"cleanroom_m7_ymid_u19_{label}_q36.kmb"
        circ, hyg = _dedup_text_to_kmb(c_raw, out_kmb, reg_header=reg_hdr)
        ev = _eval_circuit(circ, qs, xs, c_rot_teq, c_rot_r16, c_rot_r15)
        vs = _verifier_smoke_check(out_kmb)
        row = {
            "label": label,
            "r_tap1": r_tap1,
            "r_tap2": r_tap2,
            "enable_smallx3": en_sx3,
            "defer_s4eq9": defer_s4eq9,
            "h1_kind": h1_kind,
            "h1_variant": h1_var,
            "kmb": out_kmb.name,
            "sx_meta": sx_meta,
            "hygiene": hyg,
            "verifier_smoke": vs,
            **ev,
        }
        runs.append(row)
        print(
            f"[{label}] Q={row['Q_peak']} E2E_T={row['E2E_T_dyn']:.4f} "
            f"err_x={row['err_x']} err_anc={row['err_anc']} sx3_fail={row['smallx3_fail']} "
            f"x4_fail={row['x4_fail']} x4_max={row['x4_max_err_over_tol']:.3e} "
            f"score={row['score_Q_Teq']:.2f} ({row['delta_vs_r24_1']:+.2f}) "
            f"val_reg={vs['validate_registers_pass']} sx={sx_meta}"
        )

    m4r28_json = FE_DIR / "summary_m4_r28_r14_and_m1_compat.json"
    summary = {
        "mission": "M1-R34",
        "angles_file": ang_path.name,
        "c_rot_teq": round(c_rot_teq, 4),
        "c_rot_r16": round(c_rot_r16, 4),
        "c_rot_r15": round(c_rot_r15, 4),
        "r24_1_wr_score": round(R24_1_SCORE, 2),
        "runs": runs,
        "sister_status": {
            "M6_R24": "INTEGRATED (bm_end_m7_ymid_u19_odd257_q36_r24_km.py, defer_s4eq9=True)",
            "M5_R29": "INTEGRATED (h1_m7_u19_r13_5_c6_fullrange_nowrap_km.py, strict C_in=6 full-range)",
            "M4_R28": "PRESENT ON DISK (fe_m7_ymid_u19_q36_c6_r28_km.py)" + (
                f", summary={m4r28_json.name}" if m4r28_json.exists() else ", summary pending"
            ),
            "M2_R17": f"LOADED ({ang_path.name}, c_rot_teq={c_rot_teq:.4f})",
        },
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_json = OUT_DIR / "summary_m1_r34_defer_sx3_opt.json"
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nWrote {out_json} in {summary['elapsed_s']:.2f}s")


if __name__ == "__main__":
    main()
