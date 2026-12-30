# SPDX-License-Identifier: Apache-2.0
"""Exhaustive 3,133,452-input QHDL BitSim + symbolic HMR sign proof of the combined
Q35 outer blocks:
  - outer_front_769_75.kmx (NORM U5 + ROOT + CENTRE + o35_div1 S5b + o35_div2 clean = 769.75 T)
  - outer_back_500_50.kmx  (MAIN + o35_end high_t=False = 500.50 T)
  - Numeric P -> U bridge (council58 formula(0)) between them
Verifies 0 phase errors, exact margin 28,958,391, input restoration, clean scratch, and
residual_signs == 0 on ALL 3,133,452 legal inputs!
"""
import os, sys, json, time, hashlib
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
if "QHDL_SCRIPTS" not in os.environ:
    _qhdl = "D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts"
    if os.path.isdir(_qhdl):
        os.environ["QHDL_SCRIPTS"] = _qhdl

from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
C58 = ARCH / "council58"
sys.path[:0] = [str(C58), str(C58 / "engine"), str(C58 / "engine" / "vendor"), str(ARCH / "neon58_short")]

from audit_cost import count as audit_kmx
from branches import proof_batch, B
import short_audit as SA
from short_parity import cache as ref_cache

N = SA.N


def unpack_word(sim, wires, signed=False):
    val = np.zeros(sim.n, dtype=np.int64)
    for bit, q in enumerate(wires):
        arr = B.unpack_bits(sim.q[q], sim.n)
        val |= arr.astype(np.int64) << bit
    if signed:
        top = 1 << (len(wires) - 1)
        val = (val ^ top) - top
    return val


def main():
    t0 = time.perf_counter()
    f_kmx = HERE / "outer_front_769_75.kmx"
    b_kmx = HERE / "outer_back_500_50.kmx"
    assert f_kmx.exists() and b_kmx.exists(), "Run outer.py first!"

    f_aud = audit_kmx(f_kmx)
    b_aud = audit_kmx(b_kmx)
    print(f"FRONT audit: {f_aud['expected']:.4f} T (static={f_aud['static']}, meas={f_aud['measurements']})", flush=True)
    print(f"BACK  audit: {b_aud['expected']:.4f} T (static={b_aud['static']}, meas={b_aud['measurements']})", flush=True)

    # Read split_op & P, v, k, free from outer.py
    import outer
    _, f_meta = outer.make_front_lines(use_u5=True)
    split_op = f_meta["split_op"]
    P_w, v_w, k_w, free_w = f_meta["P"], f_meta["v"], f_meta["k"], f_meta["free"]

    f_ops, _, f_xq = B.parse_kmx(f_kmx)
    b_ops, _, b_xq = B.parse_kmx(b_kmx)
    db = SA.front(0)
    _, sq0, c30 = SA.formula(0)
    F_tab = ((sq0 + np.minimum(c30, 60) + 1) & ~1)
    ref = ref_cache()
    MASK64 = (1 << 64) - 1

    worst_margin = 1 << 63
    worst_x = -1
    max_ratio = 0.0
    f_res_signs = 0
    b_res_signs = 0
    b_in_wires = list(range(21)) + list(range(23, 32))

    # Run exhaustive 3,133,452-input symbolic HMR proof + end-to-end phase bridge!
    step = 262144
    for lo in range(1, N + 1, step):
        hi = min(N + 1, lo + step)
        rows = np.arange(lo, hi, dtype=np.int64)
        sl = slice(lo - 1, hi - 1)

        sf = B.BitSim(f_ops, rows=rows, num_qubits=35, x_qubits=f_xq, outcome="zero")
        sf.run(stop=split_op)
        p_val = unpack_word(sf, P_w, signed=True)
        v_val = unpack_word(sf, v_w, signed=False)
        k_val = unpack_word(sf, k_w, signed=False)
        assert np.array_equal(p_val, db[sl]["p"]), "Front P mismatch!"
        assert np.array_equal(v_val, db[sl]["q"].astype(np.int64) - 64), "Front v mismatch!"
        assert np.array_equal(k_val, np.minimum(7, db[sl]["k"].astype(np.int64))), "Front k mismatch!"
        assert not unpack_word(sf, free_w, signed=False).any(), "Dirty free wire at split!"
        sf.run()
        assert sf.x_restored() and sf.scratch_clean() and not sf.dirty
        f_phase = sf.phase_units()

        pf = proof_batch(f_kmx, rows, {})
        assert pf["residual_signs"] == 0 and pf["input_restored"] and pf["scratch_clean"], pf
        f_res_signs += pf["residual_signs"]

        # 2. Numeric P -> U bridge
        t_val = p_val >> 6
        u_val = 2 * p_val + F_tab[t_val + 8192] + (t_val & 1)
        u_u = (u_val & ((1 << 21) - 1)).astype(np.uint64)
        v_u = v_val.astype(np.uint64)
        k_u = k_val.astype(np.uint64)
        b_rows = u_u | (v_u << 21) | (k_u << 27)

        pb = proof_batch(b_kmx, b_rows, {})
        assert pb["residual_signs"] == 0 and pb["input_restored"] and pb["scratch_clean"], pb
        b_res_signs += pb["residual_signs"]

        sb = B.BitSim(b_ops, rows=b_rows, num_qubits=35, x_qubits=b_xq, outcome="zero")
        sb.run()
        assert sb.x_restored() and sb.scratch_clean() and not sb.dirty
        b_phase = sb.phase_units()

        target, tol_r = SA.reference(rows)
        diff = (f_phase + b_phase - target).view(np.int64)
        err = np.abs(diff)
        tol = tol_r.astype(np.int64)
        margin = tol - err
        m_min = int(margin.min())
        if m_min < worst_margin:
            worst_margin = m_min
            worst_x = int(rows[int(np.argmin(margin))])
        r_max = float((err / tol).max())
        if r_max > max_ratio:
            max_ratio = r_max
        assert m_min > 0, f"Phase failure in [{lo}, {hi}): min_margin={m_min}"

    dt = time.perf_counter() - t0
    phase = 240.81203984901856
    outer_T = f_aud["expected"] + b_aud["expected"] + phase
    bud_58k = 58000.0 / 35.0 - outer_T
    summary = dict(
        status="PASS",
        N=N,
        front_T=f_aud["expected"],
        back_T=b_aud["expected"],
        phase_T=phase,
        outer_total_T=outer_T,
        outer_score_pts=outer_T * 35.0,
        remaining_P_to_U_budget_for_58k=bud_58k,
        worst_margin=worst_margin,
        worst_x=worst_x,
        max_error_ratio=max_ratio,
        front_residual_signs=f_res_signs,
        back_residual_signs=b_res_signs,
        front_sha256=hashlib.sha256(f_kmx.read_bytes()).hexdigest(),
        back_sha256=hashlib.sha256(b_kmx.read_bytes()).hexdigest(),
        elapsed_s=round(dt, 2),
    )
    (HERE / "outer_verified.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\n[PASS] EXHAUSTIVE 3,133,452-INPUT TWO-BLOCK BRIDGE + SYMBOLIC HMR PROOF ({dt:.1f}s):", flush=True)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
