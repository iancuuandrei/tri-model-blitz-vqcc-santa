# SPDX-License-Identifier: Apache-2.0
"""Full-domain exhaustive verification & audit harness for architecture/o35_lift/lift_opt.py.

Verifies ALL THREE zero-LUT Q35 LIFT + RECOVER circuits:
  1. lift_7_3.kmx: j61_L7_h5_4q2and_Hge0_cap60 (ALL 799,352 legal P)
  2. lift_7_2.kmx: j61_L7_h5_4q2and_Hge0_cap60 (ALL 799,352 legal P)
  3. lift_6_2.kmx: council58/p0.npy (ALL 799,753 legal P) AND j61_L6_h6_4q2and_Hge0_cap60 (ALL 799,352 legal P)

Checks performed for every circuit:
  - Wire-agnosticism check on a non-standard permuted wire assignment (K.Sim).
  - Exact KMX emission + audit_cost.count (forward, reverse, round-trip total expected & static, peak <= 35).
  - Exhaustive full-domain K.Sim forward + inverse across 3 distinct random HMR seeds (0 value errors, 0 residual signs).
  - Exhaustive full-domain QHDL BitSim + branches.proof_batch symbolic HMR proof (residual_signs = 0 across ALL legal P!).
  - Writes architecture/o35_lift/results.json with exact audited metrics.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_v] = "1"

import sys, time, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
COUNCIL = ARCH / "council58"
CURVE = ARCH / "o35_curve"
SHORT = ARCH / "neon58_short"
for p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine" / "vendor", SHORT, CURVE, HERE):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

os.environ.setdefault(
    "QHDL_SCRIPTS",
    "D:/tri-model-blitz/00-alphaevolve-arena/research/sota_repos/manwithacat-tools/scripts",
)

import core
import audit_cost
from branches import proof_batch
from short_audit import formula
from verify_full_domain_taps import load_front_db
from lift_opt import build_lift_7_3, build_lift_7_2, build_lift_6_2


def write_kmx(c_full, ops, x_wires, path):
    c_tmp = core.Tape(c_full.cap)
    c_tmp.nbits = c_full.nbits
    c_tmp.ops = list(ops)
    text = core.K.kmx_text(c_tmp, x_wires)
    Path(path).write_text(text)
    return audit_cost.count(Path(path))


def verify_wire_agnostic(builder, L_bits, B_bits, n_carry, T_v, L_out, C_v, T_new, p_arr):
    """Test builder on a completely permuted wire assignment (not 0..30)."""
    rng = np.random.default_rng(2026)
    perm = [int(x) for x in rng.permutation(35)]
    T_w = perm[:B_bits]
    L_w = perm[B_bits:B_bits + L_bits]
    C_w = perm[B_bits + L_bits:B_bits + L_bits + n_carry]
    vk_w = perm[B_bits + L_bits + n_carry:B_bits + L_bits + n_carry + 9]
    free_w = perm[B_bits + L_bits + n_carry + 9:]

    c = core.Tape(35)
    c.free = list(free_w)
    c.live = 35 - len(free_w)
    c.peak = c.live
    c.tag("PERM_TEST")
    U_w = builder(c, L_w, C_w, T_w)
    assert c.peak <= 35, f"perm peak={c.peak}"
    assert len(c.free) == 5, f"exit free={len(c.free)}"
    assert U_w == [C_w[0]] + L_w + T_w

    fwd_ops = list(c.ops)
    rev_ops = c.rev(fwd_ops)
    n = 4096
    sim = core.K.Sim(n, 35, seed=999)
    sim.set_word(T_w, T_v[:n])
    sim.set_word(L_w, L_out[:n])
    sim.set_word(C_w, C_v[:n] & ((1 << n_carry) - 1))
    sim.set_word(vk_w, (p_arr[:n] * 257 + 19) & 511)
    init_q = sim.q.copy()
    sim.run(fwd_ops)
    got_T = sim.get_word(T_w, signed=True)
    assert np.array_equal(got_T, T_new[:n]), "perm T_new mismatch"
    assert np.array_equal(sim.q[C_w[0]], (T_v[:n] & 1).astype(bool)), "perm U[0] mismatch"
    assert not sim.q[c.free].any(), "perm scratch dirty on exit"
    sim.run(rev_ops)
    assert np.array_equal(sim.q, init_q), "perm inverse mismatch"
    assert not sim.sign.any(), f"perm residual signs: {np.sum(sim.sign)}"


def verify_circuit(name, builder, L_bits, B_bits, n_carry, datasets, kmx_name):
    print(f"\n=================================================================")
    print(f"VERIFYING {name} (L={L_bits}, B={B_bits}, carry={n_carry})")
    print(f"=================================================================")
    t0 = time.time()
    n_x = B_bits + L_bits + n_carry + 9
    T_w = list(range(B_bits))
    L_w = list(range(B_bits, B_bits + L_bits))
    C_w = list(range(B_bits + L_bits, B_bits + L_bits + n_carry))
    vk_w = list(range(B_bits + L_bits + n_carry, n_x))

    prof = []
    c = core.Tape(35)
    c.reclaim(range(22, n_x))
    assert len(c.free) == 35 - n_x, (len(c.free), 35 - n_x)
    c.tag(name)
    U_w = builder(c, L_w, C_w, T_w, profile=prof)
    assert c.peak <= 35, f"peak={c.peak}"
    assert len(c.free) == 5, f"exit free={len(c.free)}"
    assert U_w == [C_w[0]] + L_w + T_w

    fwd_ops = list(c.ops)
    rev_ops = c.rev(fwd_ops)
    kmx_path = HERE / kmx_name
    x_wires = list(range(n_x))
    aud_rt = write_kmx(c, fwd_ops + rev_ops, x_wires, kmx_path)
    aud_fwd = write_kmx(c, fwd_ops, x_wires, HERE / f"_tmp_fwd_{kmx_name}")
    (HERE / f"_tmp_fwd_{kmx_name}").unlink()
    rev_exp_aud = aud_rt["expected"] - aud_fwd["expected"]
    rev_static_aud = aud_rt["static"] - aud_fwd["static"]

    print(f"  [AUDIT] peak={c.peak}, fwd_exp={aud_fwd['expected']:.5f} T (static={aud_fwd['static']}), "
          f"rev_exp={rev_exp_aud:.5f} T (static={rev_static_aud}), "
          f"TOTAL_exp={aud_rt['expected']:.5f} T (static={aud_rt['static']}, meas={aud_rt['measurements']})")
    assert abs(c.toffolis_exp(fwd_ops) - aud_fwd["expected"]) < 1e-12
    assert abs(c.toffolis_exp(rev_ops) - rev_exp_aud) < 1e-12
    stage_breakdown = {nm: round(val, 6) for nm, val in prof}
    for nm, val in prof:
        print(f"    {nm:16s}: {val:9.5f} T")

    ds_reports = {}
    for ds_name, p_arr, H_arr in datasets:
        N = len(p_arr)
        shift = L_bits
        mask_L = (1 << L_bits) - 1
        off_T = 1 << (B_bits - 1)
        T_v = p_arr >> shift
        L_v = p_arr & mask_L
        h_v = H_arr[T_v + off_T]
        C_v = (L_v + h_v) >> shift
        L_out = (L_v + h_v) & mask_L
        T_new = T_v + C_v

        # 1. Wire-agnostic permutation check
        verify_wire_agnostic(builder, L_bits, B_bits, n_carry, T_v, L_out, C_v, T_new, p_arr)

        # 2. Full-domain K.Sim across 3 distinct random HMR seeds!
        t_sim = time.time()
        batch_sim = 131072
        for seed in (101, 202, 303):
            for lo in range(0, N, batch_sim):
                hi = min(lo + batch_sim, N)
                sim = core.K.Sim(hi - lo, 35, seed=seed + lo)
                sim.set_word(T_w, T_v[lo:hi])
                sim.set_word(L_w, L_out[lo:hi])
                sim.set_word(C_w, C_v[lo:hi] & ((1 << n_carry) - 1))
                sim.set_word(vk_w, (p_arr[lo:hi] * 257 + 19) & 511)
                init_q = sim.q.copy()
                sim.run(fwd_ops)
                got_T = sim.get_word(T_w, signed=True)
                assert np.array_equal(got_T, T_new[lo:hi]), f"[{ds_name}] T_new mismatch in [{lo},{hi})"
                assert np.array_equal(sim.q[C_w[0]], (T_v[lo:hi] & 1).astype(bool)), f"[{ds_name}] U[0] mismatch"
                assert not sim.q[c.free].any(), f"[{ds_name}] dirty scratch on exit"
                sim.run(rev_ops)
                assert np.array_equal(sim.q, init_q), f"[{ds_name}] inverse state mismatch"
                assert not sim.sign.any(), f"[{ds_name}] residual signs seed={seed}: {np.sum(sim.sign)}"
        dt_sim = time.time() - t_sim
        print(f"  [{ds_name}] FULL-DOMAIN K.Sim VERIFIED: N={N:,} x 3 seeds, 0 mismatches, 0 residual signs ({dt_sim:.1f}s)")

        # 3. Full-domain QHDL BitSim + branches.proof_batch symbolic HMR proof!
        t_prf = time.time()
        batch_prf = 131072
        tot_ext = 0
        for lo in range(0, N, batch_prf):
            hi = min(lo + batch_prf, N)
            t_s = T_v[lo:hi] & ((1 << B_bits) - 1)
            l_s = L_out[lo:hi]
            c_s = C_v[lo:hi] & ((1 << n_carry) - 1)
            vk_s = (p_arr[lo:hi] * 257 + 19) & 511
            rows = t_s | (l_s << B_bits) | (c_s << (B_bits + L_bits)) | (vk_s << (B_bits + L_bits + n_carry))
            rep = proof_batch(kmx_path, rows, {})
            assert rep["input_restored"] and rep["scratch_clean"] and rep["residual_signs"] == 0, rep
            tot_ext = rep["external_measurements"]
        dt_prf = time.time() - t_prf
        print(f"  [{ds_name}] FULL-DOMAIN branches.proof_batch VERIFIED: N={N:,}, residual_signs=0, ext_meas={tot_ext} ({dt_prf:.1f}s)")
        ds_reports[ds_name] = {
            "legal_P_count": int(N),
            "wire_agnostic_perm_verified": True,
            "ksim_seeds": [101, 202, 303],
            "ksim_mismatches": 0,
            "ksim_residual_signs": 0,
            "ksim_seconds": round(dt_sim, 2),
            "proof_batch_domain": int(N),
            "proof_batch_residual_signs": 0,
            "proof_batch_input_restored": True,
            "proof_batch_scratch_clean": True,
            "proof_batch_external_measurements": int(tot_ext),
            "proof_batch_seconds": round(dt_prf, 2),
        }

    return {
        "name": name,
        "kmx_file": str(kmx_path),
        "L": L_bits,
        "B": B_bits,
        "carry_bits": n_carry,
        "entry_free_wires": 35 - n_x,
        "exit_free_wires": 5,
        "peak_qubits": int(c.peak),
        "fwd_expected_T": float(aud_fwd["expected"]),
        "fwd_static_T": int(aud_fwd["static"]),
        "rev_expected_T": float(rev_exp_aud),
        "rev_static_T": int(rev_static_aud),
        "total_expected_T": float(aud_rt["expected"]),
        "total_static_T": int(aud_rt["static"]),
        "measurements": int(aud_rt["measurements"]),
        "products_by_probability": aud_rt["products_by_probability"],
        "stage_breakdown_T": stage_breakdown,
        "datasets": ds_reports,
        "total_verify_seconds": round(time.time() - t0, 2),
    }


def main():
    db_j61 = load_front_db("j6_1")
    p_j61 = np.unique(db_j61["p"].astype(np.int64))
    H_l7 = np.load(CURVE / "H_j61_L7_h5_4q2and_Hge0_cap60.npy")
    H_l6_j61 = np.load(CURVE / "H_j61_L6_h6_4q2and_Hge0_cap60.npy")

    _, sq, c3 = formula(0)
    H_l6_p0 = ((sq + np.minimum(c3, 60) + 1) & ~1) >> 1
    p_p0 = np.unique(np.load(COUNCIL / "p0.npy", mmap_mode="r")["p"].astype(np.int64))

    results = {
        "qubits": 35,
        "zero_luts": True,
        "circuits": {},
    }

    results["circuits"]["lift_7_3"] = verify_circuit(
        "LIFT_7_3", build_lift_7_3, 7, 13, 3,
        [("j61_L7_h5_4q2and_Hge0_cap60", p_j61, H_l7)],
        "lift_7_3.kmx",
    )
    results["circuits"]["lift_7_2"] = verify_circuit(
        "LIFT_7_2", build_lift_7_2, 7, 13, 2,
        [("j61_L7_h5_4q2and_Hge0_cap60", p_j61, H_l7)],
        "lift_7_2.kmx",
    )
    results["circuits"]["lift_6_2"] = verify_circuit(
        "LIFT_6_2", build_lift_6_2, 6, 14, 2,
        [("council58_p0", p_p0, H_l6_p0), ("j61_L6_h6_4q2and_Hge0_cap60", p_j61, H_l6_j61)],
        "lift_6_2.kmx",
    )

    out_json = HERE / "results.json"
    out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"\nALL FULL-DOMAIN VERIFICATIONS PASSED! Wrote {out_json}")


if __name__ == "__main__":
    main()
