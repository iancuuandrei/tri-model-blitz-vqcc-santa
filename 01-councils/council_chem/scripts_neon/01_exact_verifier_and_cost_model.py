"""Exact SpinFreeData_V1 Pareto frontier & cost-cliff audit across (R, B, C, brot, J).

Runs strictly on CPU with < 30 MB RAM, importing official SpinFreeData_V1 verbatim.
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

VERIFIER_ROOT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
sys.path.insert(0, str(VERIFIER_ROOT))

from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1, QR, QI

N = 76
CHI = 10
QUBIT_CAP = 128
REF_SCORE = 6_881_997_448.62  # Competition reference score cited in brief (note: sample sub is 3.356B)
SAMPLE_SCORE = 3_355_599_588.3155365


def eval_config(R: int, B: int, C: int, brot: int, J: int) -> dict | None:
    try:
        m = SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=CHI, beta=brot, optimize_qubits=True)
        t_out = int(m.outer_state_prep())
        t_in = int(m.inner_state_prep())
        t_giv = int(m.givens_rotations())
        oq = m.outer_state_prep_qubit_cost()
        iq = m.inner_state_prep_qubit_cost()
    except ValueError:
        return None

    A = N + R * B
    sel_bits = (A - 1).bit_length()
    word_q = J * brot
    w_cap = QUBIT_CAP - sel_bits - word_q
    if w_cap < 0:
        return None
    K = math.ceil((N - 1) / J)
    pers = int(oq["persistent"]) + int(iq["persistent"]) + word_q
    heur_temp = max(int(oq["temporary"]), int(iq["temporary"]))
    # Note: ang_temp <= w_cap < 128; we report exact Q_total assuming ang_temp <= w_cap
    q_total = pers + max(heur_temp, 0)
    if w_cap > heur_temp:
        # could matter only if heur_temp < w_cap
        pass
    t_heur = t_out + t_in + t_giv

    b2 = math.ceil(math.log2(B)) + CHI + 1
    k2_opt = m.find_qroam_size_to_minimize_global_temp_ancilla(b2)

    return {
        "R": R, "B": B, "C": C, "RC": R * C, "RB": R * B, "A": A, "sel_bits": sel_bits,
        "brot": brot, "J": J, "K": K, "word_q": word_q, "w_cap": w_cap,
        "k2_opt": k2_opt, "b2": b2,
        "t_out": t_out, "t_in": t_in, "t_giv": t_giv, "t_heur": t_heur,
        "q_out_pers": int(oq["persistent"]), "q_in_pers": int(iq["persistent"]),
        "q_out_temp": int(oq["temporary"]), "q_in_temp": int(iq["temporary"]),
        "q_heur_temp": heur_temp, "q_pers": pers, "q_total": q_total,
    }


def score_of(cfg: dict, ccx_per_pass: float, lam: float) -> float:
    return lam * (cfg["t_heur"] + 2.0 * ccx_per_pass) * cfg["q_total"]


def max_ccx_for(cfg: dict, target_score: float, lam: float) -> float:
    return 0.5 * (target_score / (lam * cfg["q_total"]) - cfg["t_heur"])


def main() -> None:
    shapes = [
        # Proven / benchmark 11-bit shapes
        (13, 127, 32),  # #48 champion
        (12, 127, 36),
        (10, 127, 41),
        (9, 127, 45),   # guarded.npz SOTA shape
        (8, 127, 48),
        (8, 127, 50),
        (7, 135, 58),   # double-cliff 10-bit + k2=4 for b=8
        (7, 135, 55),
        # 10-bit shapes (A <= 1024, R*B <= 948)
        (9, 105, 45),   # A=1021, RC=405
        (9, 95, 45),    # A=931, RC=405
        (9, 105, 42),   # A=1021, RC=378
        (8, 118, 48),   # A=1020, RC=384
        (8, 111, 50),   # A=964, RC=400
        (8, 118, 50),   # A=1020, RC=400
        (7, 135, 52),   # A=1021, RC=364
        (6, 158, 65),   # A=1024, RC=390
        (6, 158, 68),   # A=1024, RC=408
        (10, 94, 42),   # A=1016, RC=420
        (10, 94, 40),   # A=1016, RC=400
        (11, 86, 37),   # A=1022, RC=407
        (12, 79, 35),   # A=1024, RC=420
        (15, 63, 28),   # A=1021, RC=420 (B=63 b2-cliff!)
        (15, 63, 26),   # A=1021, RC=390
        # Ultra-compact 9-bit / low-B shapes (testing theoretical floor)
        (8, 63, 48),    # A=580 (10-bit), B=63 cliff!
        (9, 63, 45),    # A=643 (10-bit), B=63 cliff!
        (10, 63, 40),   # A=706 (10-bit), B=63 cliff!
        (12, 63, 34),   # A=832 (10-bit), B=63 cliff!
        (6, 73, 60),    # A=514 (10-bit)
        (7, 62, 55),    # A=510 (9-bit!)
    ]

    print("=== KEY SHAPES ACROSS brot=8,7,6,5 (best J in 4..8, lam=46.86) ===")
    lam = 46.862097
    rows = []
    for (R, B, C) in shapes:
        for brot in (8, 7, 6, 5):
            for J in (4, 5, 6, 7, 8):
                cfg = eval_config(R, B, C, brot, J)
                if cfg is None:
                    continue
                cfg["C_fixed_46.86_M"] = round(score_of(cfg, 0.0, lam) / 1e6, 2)
                cfg["s_1500ccx_M"] = round(score_of(cfg, 1500.0, lam) / 1e6, 2)
                cfg["s_2000ccx_M"] = round(score_of(cfg, 2000.0, lam) / 1e6, 2)
                cfg["s_2500ccx_M"] = round(score_of(cfg, 2500.0, lam) / 1e6, 2)
                cfg["s_3000ccx_M"] = round(score_of(cfg, 3000.0, lam) / 1e6, 2)
                cfg["max_ccx_210M"] = round(max_ccx_for(cfg, 210e6, lam), 1)
                cfg["max_ccx_175M"] = round(max_ccx_for(cfg, 175e6, lam), 1)
                rows.append(cfg)

    # Print clean summary for J=5 and J=6 across key shapes and brot=8,7,6,5
    focus = [
        (13, 127, 32), (12, 127, 36), (9, 127, 45), (8, 127, 48),
        (7, 135, 58), (9, 105, 45), (9, 95, 45), (8, 118, 48),
        (6, 158, 65), (15, 63, 28), (12, 63, 34), (9, 63, 45),
    ]
    header = (
        f"{'Shape':>12} {'b':>2} {'J':>2} {'K':>2} {'A(sel)':>9} {'k2':>2} "
        f"{'Q_tot':>5} {'Q_tmp':>5} {'Wcap':>4} {'T_out':>5} {'T_in':>5} {'T_giv':>5} {'T_hur':>5} "
        f"{'FixedM':>7} {'@1500':>7} {'@2000':>7} {'@2500':>7} {'ccx<175':>8}"
    )
    print(header)
    print("-" * len(header))
    for s in focus:
        for brot in (8, 7, 6, 5):
            for J in (5, 6):
                c = eval_config(*s, brot, J)
                if c is None:
                    continue
                fix = score_of(c, 0, lam) / 1e6
                s15 = score_of(c, 1500, lam) / 1e6
                s20 = score_of(c, 2000, lam) / 1e6
                s25 = score_of(c, 2500, lam) / 1e6
                m175 = max_ccx_for(c, 175e6, lam)
                print(
                    f"{str(s):>12} {brot:>2} {J:>2} {c['K']:>2} "
                    f"{c['A']:>4}({c['sel_bits']:>2}) {c['k2_opt']:>2} "
                    f"{c['q_total']:>5} {c['q_heur_temp']:>5} {c['w_cap']:>4} "
                    f"{c['t_out']:>5} {c['t_in']:>5} {c['t_giv']:>5} {c['t_heur']:>5} "
                    f"{fix:>7.2f} {s15:>7.2f} {s20:>7.2f} {s25:>7.2f} {m175:>8.1f}"
                )

    # Check brot=6 and brot=5 k2 cliffs in detail as B varies!
    print("\n=== EXACT k2 / Q_total / T_heur CLIFFS BY (brot, B) AT R*C=405 (R=9, C=45) ===")
    for brot in (8, 7, 6, 5):
        print(f"\n--- brot = {brot} (budget = {75 * brot} temp qubits, J=5) ---")
        prev_sig = None
        for B in [31, 32, 33, 47, 63, 64, 65, 79, 95, 105, 111, 127, 128, 129, 135, 158]:
            c = eval_config(9, B, 45, brot, 5)
            if c is None:
                print(f"  B={B:>3}: INVALID")
                continue
            sig = (c["k2_opt"], c["b2"], c["q_total"])
            mark = " <-- CLIFF!" if prev_sig and (sig[0] != prev_sig[0] or abs(sig[2] - prev_sig[2]) > 20) else ""
            prev_sig = sig
            fix = score_of(c, 0, lam) / 1e6
            m175 = max_ccx_for(c, 175e6, lam)
            print(
                f"  B={B:>3} A={c['A']:>4}({c['sel_bits']:>2}b) b2={c['b2']:>2} k2={c['k2_opt']} "
                f"Q={c['q_total']:>3} (tmp={c['q_heur_temp']:>3}) "
                f"T_heur={c['t_heur']:>5} (out={c['t_out']}, in={c['t_in']}, giv={c['t_giv']}) "
                f"Fixed@46.86={fix:>6.2f}M  ccx_for_175M={m175:>6.1f}{mark}"
            )

    # Exhaustive sweep of (R, B, C) with RC in [320, 460], B in [30, 160], brot in [5, 6, 7]
    print("\n=== GLOBAL MINIMUM C_FIXED (CCX=0) & @1500 CCX FOR RC >= 360, brot in {5,6,7} ===")
    for brot in (7, 6, 5):
        best_1500 = []
        for R in range(5, 17):
            for C in range(22, 80):
                RC = R * C
                if not (360 <= RC <= 440):
                    continue
                for B in [31, 47, 55, 63, 79, 95, 105, 111, 119, 127, 135, 143, 158]:
                    A = N + R * B
                    if A > 1750:
                        continue
                    for J in (4, 5, 6, 7):
                        c = eval_config(R, B, C, brot, J)
                        if c is None or c["w_cap"] < 55:
                            continue
                        s15 = score_of(c, 1500, lam) / 1e6
                        fix = score_of(c, 0, lam) / 1e6
                        best_1500.append((s15, fix, c))
        best_1500.sort(key=lambda x: x[0])
        print(f"\nTop 8 shapes at brot={brot} (RC in [360,440], W_cap>=55, scored @1500 CCX, lam=46.86):")
        seen = set()
        shown = 0
        for s15, fix, c in best_1500:
            key = (c["R"], c["B"], c["C"])
            if key in seen:
                continue
            seen.add(key)
            print(
                f"  ({c['R']:>2},{c['B']:>3},{c['C']:>2}) RC={c['RC']} A={c['A']:>4}({c['sel_bits']:>2}b) "
                f"J={c['J']} K={c['K']:>2} k2={c['k2_opt']} Q={c['q_total']:>3} T_heur={c['t_heur']:>4} "
                f"Fixed={fix:>6.2f}M  @1500={s15:>6.2f}M  ccx<175M={max_ccx_for(c, 175e6, lam):>6.1f}"
            )
            shown += 1
            if shown >= 8:
                break

    out_path = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_chem\scripts_neon\01_spinfree_frontier.json")
    out_path.write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"\nWrote {len(rows)} configs to {out_path}")


if __name__ == "__main__":
    main()
