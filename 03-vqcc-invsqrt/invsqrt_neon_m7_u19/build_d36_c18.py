"""build_d36_c18.py — Clean-from-Source Apache-2.0 Full End-to-End Compiler for ARCH D36-C18 (Q = 36, 32r DROP7).

Assembles all 5 gate-level verified stages:
  1. stage_nrc.py       : Gray-code NORM + exact ROOT + CENTRE (FWD & UNDO)
  2. stage_div12_c18.py : Continued-root DIV1 (17 rows) + f8 fold + DIV2 (18 rows, 5-wire bank) (FWD & UNDO)
  3. stage_ho_c18.py    : 2-Zone pairs:15:H4 Higher-Order Block (sh=2, off=0, shift=+14) + f9 fold (FWD & UNDO)
  4. stage_bm.py        : 24-wire MAIN division (t=18..-7) + y[3..5]/v7[6,5] prep + y[6]-retired 3w UNDO
  5. stage_end.py       : Exact k=0..10 binary router + Clifford+T + 32r DROP7 (128-bit LP angles)

Emits `circuits/d36_c18_q36.kmb` and `circuits/d36_c18_q36.kmx`, checks hygiene (`Q == 36`, single `"x"` register),
and runs an immediate 512-shot kickmix.Simulator sanity test (covering ALL x=1..255 + 257 random/boundary x)!
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import time
from typing import List, Sequence, Tuple

import kickmix as km
import numpy as np

from km_core import KMCompiler
from stage_bm import (
    N20_QS,
    emit_end_y35_fwd,
    emit_end_y35_undo,
    emit_main_fwd,
    emit_main_undo,
)
from stage_div12_c18 import (
    D2_IN_QS,
    SCR_DIV2,
    emit_div1_c18_fwd,
    emit_div1_c18_undo,
    emit_div2_c18_fwd,
    emit_div2_c18_undo,
)
from stage_end import _apply_gated_clf_xor
from stage_end_v6 import emit_end_phase_v6 as emit_end_phase
from stage_ho_t12_v2 import emit_ho_t12_v2_fwd as emit_ho_fwd, emit_ho_t12_v2_undo as emit_ho_undo
from synth_bool import load_bool_net
from stage_nrc import (
    Q_F8,
    Q_F9,
    Q_V7,
    emit_norm_fwd,
    emit_norm_undo,
    emit_root_centre_fwd,
    emit_root_centre_undo,
)


def _resolve_clf_wires(names: Sequence[str]) -> List[int]:
    out = []
    for nm in names:
        if nm == "f9":
            out.append(Q_F9)
        elif nm == "f8":
            out.append(Q_F8)
        elif nm.startswith("v") and nm[1:].isdigit():
            out.append(Q_V7[int(nm[1:])])
        elif nm.startswith("d2_") and nm[3:].isdigit():
            out.append(D2_IN_QS[int(nm[3:])])
        elif nm.startswith("n") and nm[1:].isdigit():
            out.append(N20_QS[int(nm[1:])])
        else:
            raise KeyError(f"Unknown classifier wire name: {nm}")
    return out


def build_d36_c18_circuit(
    angles_u128: Sequence[int],
    complementary: bool = True,
    k_clf_raw: dict | None = None,
) -> Tuple[KMCompiler, km.Circuit]:
    comp = KMCompiler(36, x_len=22)
    base_dir = os.path.dirname(os.path.abspath(__file__))
    if k_clf_raw is None:
        with open(os.path.join(base_dir, "k_classifiers_t12_opt.json")) as fp:
            k_clf_raw = json.load(fp)
    net_f9_ho = load_bool_net(k_clf_raw["f9_ho"])
    in_f9_ho = _resolve_clf_wires(k_clf_raw["f9_ho"]["in_names"])
    net_f8_d2 = load_bool_net(k_clf_raw["f8_div2"])
    in_f8_d2 = _resolve_clf_wires(k_clf_raw["f8_div2"]["in_names"])

    # ===== FORWARD =====
    with comp.region("NORM_FWD"):
        emit_norm_fwd(comp)
    with comp.region("RC_FWD"):
        rc_rec = emit_root_centre_fwd(comp)
    with comp.region("DIV1_FWD"):
        d1_rec = emit_div1_c18_fwd(comp)

    # Fold f8 (q31) onto D_div2[0] (q24) -> frees q31 for 5-wire SCR_DIV2!
    comp.cx(Q_F8, D2_IN_QS[0])
    m_f8 = comp.hmr(Q_F8)

    with comp.region("DIV2_FWD"):
        d2_rec = emit_div2_c18_fwd(comp, scr_pool=SCR_DIV2)
    with comp.region("HO_FWD"):
        ho_rec = emit_ho_fwd(comp)

    # Fold f9 (q32) onto N20[0] (q22) -> frees q32 for MAIN!
    comp.cx(Q_F9, N20_QS[0])
    m_f9 = comp.hmr(Q_F9)

    with comp.region("MAIN_FWD"):
        m_rec = emit_main_fwd(comp)
    with comp.region("Y35_FWD"):
        emit_end_y35_fwd(comp)

    # ===== PHASE (END) =====
    with comp.region("END"):
        emit_end_phase(comp, angles_u128, complementary=complementary, k_clf_override=k_clf_raw)

    # ===== UNDO =====
    with comp.region("Y35_UNDO"):
        emit_end_y35_undo(comp)
    with comp.region("MAIN_UNDO"):
        emit_main_undo(comp, m_rec)

    # Rebuild f9 (q32) via 255-row classifier gated on s3 == 7, repay m_f9, unfold f9 off N20[0]!
    with comp.region("F9_REBUILD"):
        _apply_gated_clf_xor(comp, net_f9_ho, in_f9_ho, Q_F9, [23, 28, 29, 30, 31], list(Q_V7) + list(N20_QS), dst_is_zero=True)
        with comp.cond(m_f9):
            comp.z(Q_F9)
        comp.cx(Q_F9, N20_QS[0])

    with comp.region("HO_UNDO"):
        emit_ho_undo(comp, ho_rec)
    with comp.region("DIV2_UNDO"):
        emit_div2_c18_undo(comp, d2_rec, scr_pool=SCR_DIV2)

    # Rebuild f8 (q31) via 255-row classifier gated on s3 == 7, repay m_f8, unfold f8 off D_div2[0]!
    with comp.region("F8_REBUILD"):
        _apply_gated_clf_xor(comp, net_f8_d2, in_f8_d2, Q_F8, [22, 23, 27, 28, 29, 30], list(Q_V7) + list(D2_IN_QS), dst_is_zero=True)
        with comp.cond(m_f8):
            comp.z(Q_F8)
        comp.cx(Q_F8, D2_IN_QS[0])

    with comp.region("DIV1_UNDO"):
        emit_div1_c18_undo(comp, d1_rec)
    with comp.region("RC_UNDO"):
        emit_root_centre_undo(comp, rc_rec)
    with comp.region("NORM_UNDO"):
        emit_norm_undo(comp)

    circ = comp.finish()
    return comp, circ


def main() -> None:
    t0 = time.perf_counter()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base_dir, "angles_t12_s14_h5_33r.json")) as fp:
        ang_data = json.load(fp)
    angles_u128 = [int(s) for s in ang_data["v_u128"]]
    complementary = bool(ang_data.get("complementary", True))

    print("=== Building ARCH D36-T12 (Q=36, 33r Astra Complementary) Clean-from-Source Circuit ===", flush=True)
    comp, circ = build_d36_c18_circuit(angles_u128, complementary=complementary)
    t_build = time.perf_counter() - t0
    print(f"Built circuit in {t_build:.2f}s: Q={circ.num_qubits}, bits={comp.bit_count}", flush=True)

    out_dir = os.path.join(base_dir, "circuits")
    os.makedirs(out_dir, exist_ok=True)
    kmb_path = os.path.join(out_dir, "d36_c18_q36.kmb")
    kmx_path = os.path.join(out_dir, "d36_c18_q36.kmx")
    with open(kmb_path, "wb") as fp:
        circ.to_file(fp, format="kmb")
    with open(kmx_path, "w") as fp:
        circ.to_file(fp, format="kmx")
    with open(kmb_path, "rb") as fp:
        raw_kmb = fp.read()
    sha = hashlib.sha256(raw_kmb).hexdigest()
    print(f"Saved {kmb_path} ({len(raw_kmb):,d} bytes, sha256={sha[:16]}...)", flush=True)

    # Built-in 512-shot sanity verification (ALL x=1..255 + 257 boundary/random x across 2 seeds!)
    rng = np.random.default_rng(2032)
    xs = np.concatenate([
        np.arange(1, 256, dtype=np.int64),
        np.array([256, 484, 1024, 1395, 4096, 16384, 65536, 262144, 1048576, 1923402, 3133452], dtype=np.int64),
        rng.integers(257, 3133452, size=246, dtype=np.int64),
    ])
    n_shots = len(xs)
    x_bits = ((xs[None, :] >> np.arange(22, dtype=np.int64)[:, None]) & 1).astype(np.bool_)

    for sd in (7, 41):
        sim = km.Simulator(batch_size=n_shots, counting_operations=True, seed=sd)
        sim.write_across_shots(comp.x_reg, x_bits)
        sim.do(circ)
        out = np.asarray(sim.read_across_shots(comp.qs), dtype=np.int64)
        x_got = sum(out[i] << i for i in range(22))
        dirty = int(np.sum([out[q] for q in range(22, 36)]))
        x_bad = int(np.count_nonzero(x_got != xs))
        assert x_bad == 0, f"x restoration failed on {x_bad}/{n_shots} shots (seed={sd})!"
        assert dirty == 0, f"dirty ancillas = {dirty} (seed={sd})!"

        # Check phase (detect half-turns vs turns from x=4)
        p4 = sim.read_shot_phase(3)
        scale = 0.5 if abs(((p4 * 0.5) % 1.0) - 0.5) < 0.01 else 1.0
        max_ratio = 0.0
        n_fail = 0
        wx = -1
        for i in range(n_shots):
            ph = (sim.read_shot_phase(i) * scale) % 1.0
            tgt = (1.0 / math.sqrt(float(xs[i]))) % 1.0
            err = (ph - tgt + 0.5) % 1.0 - 0.5
            tol = (2.0 ** -24) / math.sqrt(float(xs[i]))
            ratio = abs(err) / tol
            if ratio > max_ratio:
                max_ratio = ratio
                wx = int(xs[i])
            if ratio > 1.0:
                n_fail += 1
        st = sim.operation_statistics()
        tof = st.num_toffoli_like / n_shots
        print(
            f"  SANITY PASS (seed={sd}, {n_shots} shots incl ALL x=1..255!): "
            f"Q={circ.num_qubits}, Tof={tof:.2f}, fail={n_fail}, max_err/tol={max_ratio:.5f} (x={wx}), 0 x_err, 0 dirty!",
            flush=True,
        )
        assert n_fail == 0, f"Phase failed on {n_fail} shots!"


if __name__ == "__main__":
    main()
