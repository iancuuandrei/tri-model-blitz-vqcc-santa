"""Profile and gate-level verify FULL-SCALE RS [4095, 4025, 71] SE-EEA-35 in kickmix!"""
import os
import time
import numpy as np
import kickmix as km

from dqi_se_eea_compiler import compile_dqi_se_eea
from gf2_arith import MOD12
from explore_eea_stats import EXP, LOG, INV, clopper_pearson_ucb, R_eps, get_dqi_weights


def make_syndrome_4095(err_dict: dict[int, int]) -> list[int]:
    S = [0] * 70
    for i in range(70):
        acc = 0
        for p, v in err_dict.items():
            acc ^= int(EXP[int(LOG[v]) + ((i + 1) * p) % 4095])
        S[i] = acc
    return S


def main():
    N_VER = 102400
    Q_base, T_base = 1893, 5725461
    ep0 = clopper_pearson_ucb(0, N_VER)
    r0 = R_eps(ep0)
    S_base = r0 * (Q_base ** 2) * T_base

    for max_drops, w_min, k_emp, label in [
        (2, 0, 0, "SE-EEA-35 Exact (d<=2, w>=0)"),
        (2, 18, 0, "SE-EEA-35 Exact (d<=2, w>=18)"),
        (0, 18, 720, "SE-EEA-35 RegOnly (d=0, w>=18)"),
    ]:
        circ, meta = compile_dqi_se_eea(
            deg=12, mod=MOD12, ell=35, max_drops=max_drops, w_min=w_min, verbose=True
        )
        ep = clopper_pearson_ucb(k_emp, N_VER)
        rv = R_eps(ep)
        q = meta["Q_peak"]
        t = meta["N_Toffoli"]
        s = rv * (q ** 2) * t
        print(
            f"  => {label:32s}: Q={q:4d}, T={t:8,d}, Q^2*T={q**2*t:.4e}, "
            f"k={k_emp:3d}, R={rv:.4f}, S={s:.4e} ({S_base/s:.2f}x vs Google!)"
        )

        # Simulate FULL-SCALE [4095, 4025, 71] circuit on the w>=0 exact champion!
        if max_drops == 2 and w_min == 0:
            rng = np.random.default_rng(20261225)
            probs = get_dqi_weights()
            cases = [
                ("w=0", {}),
                ("w=1_p0", {0: 1}),
                ("w=1_p4094", {4094: 0xABC}),
                ("w=2", {7: 0x123, 2048: 0xFED}),
            ]
            for w in [18, 25, 31, 34, 35]:
                pos = rng.choice(4095, size=w, replace=False)
                vals = rng.integers(1, 4096, size=w)
                cases.append((f"exact_w={w}", {int(p): int(v) for p, v in zip(pos, vals)}))
            # Forced s_69 == 0 rare degree-drop cases (w=31 and w=35)!
            for w in [31, 35]:
                pos = rng.choice(4095, size=w, replace=False)
                vals = list(rng.integers(1, 4096, size=w))
                s69_rest = 0
                for kk in range(1, w):
                    s69_rest ^= int(EXP[int(LOG[int(vals[kk])]) + (70 * int(pos[kk])) % 4095])
                vals[0] = int(EXP[int(LOG[s69_rest]) + int(LOG[int(INV[int(EXP[(70 * int(pos[0])) % 4095])])])])
                err = {int(p): int(v) for p, v in zip(pos, vals)}
                assert make_syndrome_4095(err)[69] == 0
                cases.append((f"FORCED_s69=0_w={w}", err))
            # 53 random draws from exact DQI weight distribution -> 64 total shots (1 SIMD lane!)
            for idx, w in enumerate(rng.choice(36, size=64 - len(cases), p=probs)):
                w = int(w)
                pos = rng.choice(4095, size=w, replace=False) if w > 0 else []
                vals = rng.integers(1, 4096, size=w) if w > 0 else []
                cases.append((f"dqi_{idx}_w={w}", {int(p): int(v) for p, v in zip(pos, vals)}))

            n_shots = len(cases)
            t_sim = time.time()
            sim = km.Simulator(batch_size=n_shots)
            sim.use_same_registers_as(circ)
            exp_s_arr = []
            exp_flips = []
            for sh, (nm, err) in enumerate(cases):
                S_vec = make_syndrome_4095(err)
                s_bool = np.zeros(840, dtype=np.bool_)
                for i, val in enumerate(S_vec):
                    for bit in range(12):
                        s_bool[i * 12 + bit] = bool((val >> bit) & 1)
                sim.write_within_shot("s", sh, s_bool)
                exp_s_arr.append(s_bool)
                c_bool = rng.integers(0, 2, size=49140, dtype=np.bool_)
                sim.write_within_shot("c", sh, c_bool)
                par = 0
                for p, v in err.items():
                    for bit in range(12):
                        if ((v >> bit) & 1) and c_bool[p * 12 + bit]:
                            par ^= 1
                exp_flips.append(bool(par))

            sim.do(circ)
            flips = sim.read_phase_flipped_across_shots()
            all_q = km.array([km.q(i) for i in range(circ.num_qubits)])
            n_ok = 0
            for sh, (nm, err) in enumerate(cases):
                qs = sim.read_within_shot(all_q, sh)
                ok = bool(np.array_equal(qs[:840], exp_s_arr[sh])) and (not np.any(qs[840:])) and (bool(flips[sh]) == exp_flips[sh])
                if ok:
                    n_ok += 1
                else:
                    print(f"    FAIL shot {sh} ({nm}): s_ok={np.array_equal(qs[:840], exp_s_arr[sh])}, anc_ok={not np.any(qs[840:])}, ph_ok={bool(flips[sh])==exp_flips[sh]}")
            print(f"  FULL-SCALE [4095, 4025, 71] KICKMIX SIM: {n_ok}/{n_shots} PASSED in {time.time()-t_sim:.2f}s!")


if __name__ == "__main__":
    main()
