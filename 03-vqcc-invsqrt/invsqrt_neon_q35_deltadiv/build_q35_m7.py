#!/usr/bin/env python3
"""
build_q35_m7.py — Clean-from-source Apache-2.0 Q = 35, m = 7 delta/d VQCC invsqrt compiler!

Architecture (100% clean-from-source, ZERO f3 parking, strict Q = 35 peak):
  - NORM (p1free + odd10 + 1-Tof in-place P->F + HMR thermometer undo, peak 34q)
  - ROOT(m=7) + CENTRE(m=7) -> 7-bit v, 15-bit signed delta (peak 27q)
  - DIV1(F1=4, a1=9, s1=[0,0,0,0,1,2,3,4] lvl2 zero-held) + DIV2(a2=10, s2=[0,0,0,1,2,3,4,5] lvl1 zero-held) -> 19-bit U
  - H1(m=7, k_lo=7): Zero-Pair-AND Pass A + Pass B + 0-Tof Gd HMR/CZ + 4-bit cub5 + exact 3-bit q
  - MAIN(BM, m=7, bt=5 lvl1): 9-bit R_top + in-place flip_21_20 + early retire sig[20..19] + rows 18..8 (C=2 CCZ DP) + tail 7..0 + Peak-35 cascade
  - END: 26-slot cyclic reflection ring (cap=2 lanes, 33 tuned LP rotations + fixed T/S/Z wraps)
  - UNDO: exact mirrored uncomputation with explicit optimal DP pebbling blocks

Emits: invsqrt_q35_m7.kmx (and metadata JSON).
"""
from __future__ import annotations

import json, os, time
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from kit import Circ, Sim, to_kmx
import norm_root as NR
import div_stages as DS
import h1_m7 as H1
import main_bm_m7 as BM
import end_ring26 as END
from explore_m6_model import get_reference, ref_norm, ref_root, nr_div_line, ref_main_w26, MAX_X
from lp_solver import solve_lp_w26

HERE = os.path.dirname(os.path.abspath(__file__))


def solve_angles_m7(progs_data: dict, bt: int = 5, fe_mode: str = "mix12", free_offset: bool = False):
    """Solve exact 33-rotation HiGHS minimax LP across all 3,133,452 legal inputs."""
    target, tol = get_reference()
    x = np.arange(1, MAX_X + 1, dtype=np.int64)
    n, k = ref_norm(x)
    Q, _ = ref_root(n, 7)
    d = 2 * Q + 1
    delta = n - 16 * d * d
    s1 = [0, 0, 0, 0, 1, 2, 3, 4] if fe_mode == "mix12" else [0, 0, 0, 1, 2, 3, 4, 5]
    s2 = [0, 0, 0, 1, 2, 3, 4, 5]
    _, v1 = nr_div_line(delta, d, 9, s1, F_shift=4)
    _, v2 = nr_div_line(v1, d, 10, s2, F_shift=0)
    U = -(v2 + 1) >> 1

    T11 = np.arange(1 << 11, dtype=np.int64)
    S11 = sum(((T11 >> i) & 1) << (2 * i - 12) for i in range(6, 11))
    S10 = np.zeros(1 << 11, dtype=np.int64)
    S9 = np.zeros(1 << 11, dtype=np.int64)
    for j in range(11):
        tj = (T11 >> j) & 1
        for i in range(j):
            ti = (T11 >> i) & 1
            if i + j >= 11: S11 += (ti & tj) << (i + j - 11)
            elif i + j == 10: S10 += (ti & tj)
            elif i + j == 9: S9 += (ti & tj)
    hq = (3 * S11 + 2 * S10 + S9 + ((T11 >> 5) & 1) + 1) >> 1
    cub5 = np.array(progs_data["cub5"], dtype=np.int64)
    h_hw = np.stack([hq + cub5[T11 >> 6], np.maximum(hq - cub5[T11 >> 6], 0)], axis=0)
    su = (U < 0).astype(np.int64)
    Tu = np.where(U < 0, ~U, U)
    U_tot = U + h_hw[su, Tu >> 7]
    Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m=7, bt=bt)
    lp = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7, free_offset=free_offset)
    return lp, Y, k, target, tol


def build_circuit(progs_data: dict, lp: dict, bt: int = 5, fe_mode: str = "mix12") -> tuple[Circ, list[int]]:
    progs = progs_data["progs"]
    s1 = [0, 0, 0, 0, 1, 2, 3, 4] if fe_mode == "mix12" else [0, 0, 0, 1, 2, 3, 4, 5]
    s2 = [0, 0, 0, 1, 2, 3, 4, 5]
    rel1, rel2 = DS.derive_f4_lvl1_relations(m=7, F1=4, a1=9, s1=s1, a2=10, s2=s2)

    c = Circ(n_fixed=22, cap=35)
    X = list(range(22))
    c.tag("NORM")
    F = NR.st_norm(c, X)
    c.tag("ROOT")
    NR.st_root_exact(c, X, 7)
    c.tag("CENTRE")
    NR.st_centre(c, X, 7)
    v = X[15:22]
    U, h1, h2 = DS.st_div1_div2_f4_lvl1(c, X, rel1, rel2, m=7, F1=4, a1=9, s1=s1, a2=10, s2=s2)
    assert len(h1) == 0 and len(h2) == 0
    c.tag("H1")
    c0 = H1.st_h1_m7(c, U, progs, list(F) + list(v))
    c.tag("MAIN")
    word, rem0 = BM.st_main_bm_m7(c, U, v, progs, list(F) + [c0], bt=bt)
    fwd = list(c.ops)

    c.tag("END")
    end_info = END.emit_ring26(
        c, word, F,
        slot_ang=lp["slot_ang"],
        wrap_ang=lp["wrap_ang"],
        cap=2,
        const_one=True,
    )
    c.tag("UNDO")
    c.ops.extend(Circ.mirror_blocks(fwd, c.blocks))
    return c, X, end_info


def main():
    t0 = time.time()
    with open(os.path.join(HERE, "progs_m7.json")) as f:
        progs_data = json.load(f)

    print("[1] Solving exact 33-rotation LP across all 3,133,452 inputs (mix12, bt=5)...", flush=True)
    lp, Y_ref, k_ref, target, tol = solve_angles_m7(progs_data, bt=5, fe_mode="mix12", free_offset=False)
    print(f"    LP33 margin = {lp['final_margin']:+.3e} ({lp['worst_ratio']:.5f}x @x={lp['worst_rat_x']}), "
          f"C_rot = {lp['c_rot']:.3f}", flush=True)
    assert lp["final_margin"] > 0

    print("[2] Building Q=35, m=7 circuit...", flush=True)
    c, X, end_info = build_circuit(progs_data, lp, bt=5, fe_mode="mix12")
    tof_tot = c.toffolis_exp()
    c_tot = tof_tot + lp["c_rot"]
    print(f"    Built! Q={c.peak} (next={c.next}), ops={len(c.ops)}, Toffolis={tof_tot:.2f}, "
          f"C_rot={lp['c_rot']:.2f}, C={c_tot:.2f}, Score(Q*C)={c.peak * c_tot:.2f}", flush=True)
    print(f"    Stages: {c.stage_counts()}", flush=True)
    print(f"    Peaks:  {c.stage_peaks}", flush=True)

    print("[3] Quick 2,048-input internal Sim verification (phase + restoration + scratch)...", flush=True)
    rng = np.random.default_rng(2026)
    xs = np.unique(np.concatenate([
        np.arange(1, 200, dtype=np.int64),
        rng.integers(1, MAX_X + 1, 2048, dtype=np.int64),
        np.array([MAX_X, 65, 1 << 20, (1 << 20) - 1], dtype=np.int64),
    ]))
    sim = Sim(len(xs), c.next, seed=2026)
    sim.set_word(X, xs)
    sim.run(c.ops)
    assert np.array_equal(sim.get_word(X), xs), "X not restored!"
    for q in range(22, c.next):
        assert not sim.q[q].any(), f"dirty ancilla q{q}!"
    got_phase = sim.total_phase_u64()
    err = np.abs((got_phase - target[xs - 1]).view(np.int64)).astype(np.float64)
    tol_s = tol[xs - 1].astype(np.float64)
    bad = int(np.sum(err > tol_s))
    assert bad == 0, f"Phase violation on {bad}/{len(xs)} inputs!"
    print(f"    Sim PASSED {len(xs)} inputs! worst_ratio={np.max(err/tol_s):.5f}x", flush=True)

    out_kmx = os.path.join(HERE, "invsqrt_q35_m7.kmx")
    print(f"[4] Writing {out_kmx}...", flush=True)
    kmx_str = to_kmx(c, X)
    with open(out_kmx, "w", newline="\n") as f:
        f.write(kmx_str)
    print(f"    Wrote {len(kmx_str):,} bytes ({kmx_str.count(chr(10)):,} lines) in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
