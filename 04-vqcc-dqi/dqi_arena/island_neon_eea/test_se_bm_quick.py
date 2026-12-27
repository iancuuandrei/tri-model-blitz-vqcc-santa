"""Gate-level verify SE-BM-35 on scaled RS [15,9,7] and [63,53,11] via Google's OFFICIAL verify_submission_dqi.py,
AND profile full-scale [4095,4025,71] Q_peak & Toffolis!"""
import sys
import math
import time
import numpy as np
import kickmix as km

sys.path.insert(0, "/mnt/d/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/dqi")
import verify_submission_dqi as official_v

import dqi_se_bm_compiler as mod_bm
from gf2_arith import MOD12


def test_scaled(deg: int, ell: int, num_shots: int = 1024):
    gf = km.GF2Field(deg)
    m = (1 << deg) - 1
    n = 2 * ell
    print(f"\n=== Testing SE-BM on RS [{m}, {m-n}, {n+1}] over GF(2^{deg}) (mod={hex(gf.modulus)}) ===", flush=True)
    circ, meta = mod_bm.compile_dqi_se_bm(
        deg=deg, mod=gf.modulus, ell=ell, m_code=m, max_drops=2, w_min=0, verbose=True
    )
    spec = official_v.ProblemSpecDQI.benchmark_instance(m=m, n=n, degree=deg, num_shots=num_shots)
    res = official_v.verify(circ, spec, batch_size=256, max_workers=1)
    print(
        f"  OFFICIAL VERIFIER: status={res['status']}, val_err={res['value_errors']}/{num_shots}, "
        f"ph_err={res['phase_errors']}/{num_shots}, Q={res['num_qubits']}, T_mean={res['toffoli_count']:.1f}",
        flush=True,
    )
    assert res["status"] == "PASS"

    # Also test adversarial edge cases explicitly: w=0, w=1..ell, forced S0=0 rare drop!
    tables = official_v.FieldTables(gf)
    rng = np.random.default_rng(12345)
    adv_errs = [{}]  # w = 0
    for w in range(1, ell + 1):
        for _ in range(8):
            pos = rng.choice(m, size=w, replace=False)
            vals = rng.integers(1, (1 << deg), size=w)
            adv_errs.append({int(p): int(v) for p, v in zip(pos, vals)})
    # Forced S0 == 0 rare drop at k = 0!
    for w in range(2, ell + 1):
        for _ in range(12):
            pos = rng.choice(m, size=w, replace=False)
            vals = list(rng.integers(1, (1 << deg), size=w))
            s0 = 0
            for idx in range(1, w):
                s0 ^= int(tables.antilog[(int(tables.log[int(vals[idx])]) + int(pos[idx])) % m])
            if s0 == 0:
                continue
            vals[0] = int(tables.antilog[(int(tables.log[s0]) + (m - int(pos[0])) % m) % m])
            adv_errs.append({int(p): int(v) for p, v in zip(pos, vals)})

    n_adv = len(adv_errs)
    syns = np.zeros((n_adv, n), dtype=np.int64)
    mbuc = rng.integers(0, 1 << deg, size=(n_adv, m), dtype=np.int64)
    phases = np.zeros(n_adv, dtype=bool)
    for sh, err in enumerate(adv_errs):
        for i in range(n):
            acc = 0
            for p, v in err.items():
                acc ^= int(tables.antilog[(int(tables.log[v]) + (i + 1) * p) % m])
            syns[sh, i] = acc
        phases[sh] = (sum(int(v & int(mbuc[sh, p])).bit_count() for p, v in err.items()) & 1) == 1

    spec_adv = official_v.ProblemSpecDQI.benchmark_instance(m=m, n=n, degree=deg, num_shots=n_adv)
    res_adv = official_v.verify(circ, spec_adv, batch_size=n_adv, log2_delta=-1.0, max_workers=1, shots=(syns, mbuc, phases))
    print(
        f"  ADVERSARIAL ({n_adv} shots incl. w=0 & forced S0=0): "
        f"val_err={res_adv['value_errors']}/{n_adv}, ph_err={res_adv['phase_errors']}/{n_adv}",
        flush=True,
    )
    assert res_adv["value_errors"] == 0 and res_adv["phase_errors"] == 0


def profile_fullscale_fast():
    print("\n=== Fast Full-Scale [4095, 4025, 71] SE-BM-35 Q & T Profile (stub CF=1 pos) ===", flush=True)
    orig_cf = mod_bm._emit_shifted_chien_forney

    def stub_cf(builder, arith, omega_regs, sigma_regs, error_mbuc, streaming_forney=False):
        arith.forney_phase_at_pos(builder, sigma_regs[1], sigma_regs[0], omega_regs[0], error_mbuc[0], streaming=streaming_forney)

    mod_bm._emit_shifted_chien_forney = stub_cf
    Q_base, T_base = 1893, 5725461
    ep0 = official_v.clopper_pearson_upper_bound(0, 102400)
    r0 = official_v.repetition_overhead(ep0)
    S_base = r0 * (Q_base ** 2) * T_base

    for max_drops, w_min, k_emp, st_f in [
        (2, 0, 0, False),
        (2, 16, 0, False),
        (2, 16, 0, True),
        (1, 16, 6, False),
        (0, 16, 750, False),
    ]:
        circ, meta = mod_bm.compile_dqi_se_bm(
            deg=12, mod=MOD12, ell=35, m_code=4095, max_drops=max_drops, w_min=w_min,
            streaming_forney=st_f, verbose=False,
        )
        t_non_cf = meta["N_Toffoli"] - 80
        t_full = t_non_cf + 4095 * 80
        q_peak = meta["Q_peak"]
        ep = official_v.clopper_pearson_upper_bound(k_emp, 102400)
        rv = official_v.repetition_overhead(ep)
        s_val = rv * (q_peak ** 2) * t_full
        print(
            f"  [{meta['architecture']:22s} st={int(st_f)}] Q={q_peak:4d} (slots={70+meta['owned_slots']}), "
            f"T_nonCF={t_non_cf:7,d}, T_full={t_full:7,d}, k={k_emp:3d}, R={rv:.4f}, "
            f"S={s_val:.4e} ({S_base/s_val:.2f}x vs Google!) build={meta['build_seconds']}s",
            flush=True,
        )
    mod_bm._emit_shifted_chien_forney = orig_cf


if __name__ == "__main__":
    test_scaled(deg=4, ell=3, num_shots=2048)
    test_scaled(deg=6, ell=5, num_shots=2048)
    profile_fullscale_fast()
