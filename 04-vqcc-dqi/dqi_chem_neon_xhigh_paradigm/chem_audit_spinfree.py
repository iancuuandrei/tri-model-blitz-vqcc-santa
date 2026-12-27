"""Exhaustive audit of SpinFreeData_V1 and verify.py cost cliffs across (R, B, C, brot, J)."""
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1, QR, QI

N = 76
KEEP_BITS = 10
QUBIT_CAP = 128
LAMBDA_FLOOR = 46.7861795925
LAMBDA_PUB = 46.862097009445804


def eval_config(R: int, B: int, C: int, brot: int, J: int):
    try:
        m = SpinFreeData_V1(R=R, B=B, C=C, N=N, chi=KEEP_BITS, beta=brot)
        t_out = int(m.outer_state_prep())
        t_in = int(m.inner_state_prep())
        t_giv = int(m.givens_rotations())
        oq = m.outer_state_prep_qubit_cost()
        iq = m.inner_state_prep_qubit_cost()
    except Exception:
        return None
    heur_pers = int(oq["persistent"]) + int(iq["persistent"])
    heur_temp = max(int(oq["temporary"]), int(iq["temporary"]))
    t_heur = t_out + t_in + t_giv
    A = N + R * B
    sel = (A - 1).bit_length()
    ang_pers = J * brot
    max_ang_temp = QUBIT_CAP - sel - ang_pers
    if max_ang_temp < 0:
        return None
    # Note: in verify.py, Q_total = heur_pers + ang_pers + max(heur_temp, ang_temp)
    # Whenever max_ang_temp <= heur_temp, ang_temp adds ZERO extra Q_total!
    zero_cost_ang_temp_cap = heur_temp
    q_total_min = heur_pers + ang_pers + heur_temp
    K = math.ceil((N - 1) / J)
    b2 = math.ceil(math.log2(B)) + KEEP_BITS + 1
    k2_opt = m.find_qroam_size_to_minimize_global_temp_ancilla(b2)
    return {
        "R": R, "B": B, "C": C, "RC": R * C, "RB": R * B, "A": A, "sel": sel,
        "brot": brot, "J": J, "K": K,
        "t_out": t_out, "t_in": t_in, "t_giv": t_giv, "t_heur": t_heur,
        "oq_pers": int(oq["persistent"]), "oq_temp": int(oq["temporary"]),
        "iq_pers": int(iq["persistent"]), "iq_temp": int(iq["temporary"]),
        "heur_pers": heur_pers, "heur_temp": heur_temp, "ang_pers": ang_pers,
        "max_ang_temp_under_cap": max_ang_temp,
        "ang_temp_free_ceiling": zero_cost_ang_temp_cap,
        "ang_temp_always_free": max_ang_temp <= heur_temp,
        "Q_total": q_total_min,
        "k2_opt": k2_opt, "b2": b2,
        "QT_heur": q_total_min * t_heur,
    }


def main():
    out = {}

    # 1. Exact J sweep on public shape (9, 127, 45) for brot in {5, 6, 7, 8}
    print("=== 1. EXACT (brot, J) SWEEP ON (9, 127, 45) ===")
    j_list = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 15, 19, 25]
    pub_sweep = []
    for brot in [5, 6, 7, 8]:
        print(f"\n--- brot = {brot} (beta*(N-1) = {brot*75}) ---")
        for J in j_list:
            r = eval_config(9, 127, 45, brot, J)
            if r is None:
                continue
            # Also compute needed CCX/pass to hit 250.87M, 243.996M, 215M, 200M at LAMBDA_PUB
            def max_ccx(target_m):
                t_tot_max = (target_m * 1e6) / (LAMBDA_PUB * r["Q_total"])
                return (t_tot_max - r["t_heur"]) / 2.0
            r["ccx_for_250_87M"] = round(max_ccx(250.87), 1)
            r["ccx_for_243_996M"] = round(max_ccx(243.99592), 1)
            r["ccx_for_215M"] = round(max_ccx(215.0), 1)
            r["ccx_for_200M"] = round(max_ccx(200.0), 1)
            # Model CCX/pass if cache = 79 per circuit and output = 148*(J/5) per circuit (for 4+7)
            # Only valid if workspace >= 75 (or ~68+6+1), wait let's print workspace!
            pub_sweep.append(r)
            print(
                f"J={J:2d} K={r['K']:2d} | Q={r['Q_total']:3d} (hp={r['heur_pers']}, ap={r['ang_pers']:3d}, ht={r['heur_temp']:3d}, k2={r['k2_opt']}) "
                f"W_cap={r['max_ang_temp_under_cap']:3d} free={str(r['ang_temp_always_free'])[0]} | "
                f"T_h={r['t_heur']:5d} | CCX@250.87M={r['ccx_for_250_87M']:6.1f} @244M={r['ccx_for_243_996M']:6.1f} "
                f"@215M={r['ccx_for_215M']:6.1f} @200M={r['ccx_for_200M']:6.1f}"
            )
    out["pub_sweep"] = pub_sweep

    # 2. Check J-sensitivity with realistic loader models on (9, 127, 45, brot=7)
    print("\n=== 2. J-TRADEOFF ANALYSIS ON (9, 127, 45, brot=7) ===")
    # On (9,127,45), current best 4+7 loader has 79 cache CCX + ~29.6 CCX/word (avg ~227 for 5 words = 79 + 148)
    # Wait: what is the true cost per circuit as J changes?
    # - In 4+7 C-4 model: cache = 79 CCX per circuit (needs ~75-80 workspace qubits!)
    #   Output products scale ~ linearly with J*brot_eff (for 5 words: 148 CCX -> 29.6/word; for 1 word: 1 word = 5-6 bits -> ~30 CCX + 79 cache = 109 CCX * 75 = 8,175! BAD!)
    #   Wait: what if J=1 uses 1-word optimal QROM (only 6 bits!) with 3+8 or 5+6 or 4+7?
    #   Let's compute exact score under model: CCX_pass(J) = K * C_cache + 75 * c_word
    for c_cache in [79, 50, 30, 0]:
        print(f"\nModel: CCX/pass = K*{c_cache} + 75*29.6 (total output=2220):")
        for J in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15]:
            r = eval_config(9, 127, 45, 7, J)
            if r is None:
                continue
            ccx = r["K"] * c_cache + 2220
            score_m = LAMBDA_PUB * r["Q_total"] * (r["t_heur"] + 2 * ccx) / 1e6
            print(f"  J={J:2d} K={r['K']:2d} W_cap={r['max_ang_temp_under_cap']:3d} Q={r['Q_total']:3d} CCX={ccx:5.0f} -> Score={score_m:7.2f}M")

    # 3. Exhaustive (R, B, C, brot) cliff discovery!
    # Look for ALL shapes with RC >= 290 (so PSD rank floor < 20 mHa!) and compare Q, T_heur, A (address bits), and estimated score!
    print("\n=== 3. EXHAUSTIVE (R, B, C, brot) CLIFF SCAN (RC >= 290) ===")
    # Estimate ANGLES CCX/pass from A = N + R*B and brot:
    # Reference: A = 1219 (11 bits), brot = 7, J = 5 -> 3398 CCX/pass (or 3448 self-contained).
    # For general A (sel bits) and brot:
    # In 4+7 (sel=11 -> 16x77): cache=79, out=148 -> 227/circuit * 15 = 3405.
    # For sel=10 (A <= 1024 -> 4+6: 16x64): cache = 11 + (64-6-1) = 68, out scales ~sqrt(A) or linear in high_banks!
    # Actually let's use TWO scaling estimates:
    #   (a) sqrt-A scaling: 3398 * sqrt(A/1219) * ((brot-1)/6)
    #   (b) linear-A scaling: 3398 * (A/1219) * ((brot-1)/6)
    candidates = []
    for brot in [6, 7, 8]:
        for R in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 18]:
            # Choose B values around key powers of 2 and sweet spots
            b_vals = sorted(set(
                [15, 16, 24, 31, 32, 48, 63, 64, 65, 79, 80, 95, 96, 105, 111, 118,
                 127, 128, 129, 133, 143, 150, 160, 180, 192, 220, 255, 256, 257,
                 300, 350, 380, 400, 435, 511, 512, 513]
            ))
            for B in b_vals:
                A = N + R * B
                if A > 2048:
                    continue
                # Pick C such that RC in [295, 450]
                c_min = max(1, math.ceil(295 / R))
                c_max = min(450, math.floor(450 / R))
                c_set = sorted(set([c_min, (c_min + c_max)//2, c_max] + [x for x in [25, 30, 35, 40, 45, 48, 50, 60, 70, 80, 100, 150, 200, 300, 350, 405] if c_min <= x <= c_max]))
                for C in c_set:
                    if R * C < 295 or R * C > 450:
                        continue
                    r = eval_config(R, B, C, brot, 5)
                    if r is None:
                        continue
                    # Estimate CCX/pass
                    ccx_sqrt = 3398.0 * math.sqrt(A / 1219.0) * ((brot - 1) / 6.0)
                    ccx_lin = 3398.0 * (A / 1219.0) * ((brot - 1) / 6.0)
                    sc_sqrt = LAMBDA_PUB * r["Q_total"] * (r["t_heur"] + 2 * ccx_sqrt) / 1e6
                    sc_lin = LAMBDA_PUB * r["Q_total"] * (r["t_heur"] + 2 * ccx_lin) / 1e6
                    r["est_score_sqrt_M"] = round(sc_sqrt, 2)
                    r["est_score_lin_M"] = round(sc_lin, 2)
                    r["est_ccx_sqrt"] = round(ccx_sqrt, 0)
                    r["est_ccx_lin"] = round(ccx_lin, 0)
                    candidates.append(r)

    # Print top cliffs by brot and by R!
    for brot in [6, 7, 8]:
        sub = [c for c in candidates if c["brot"] == brot]
        sub.sort(key=lambda x: x["est_score_sqrt_M"])
        print(f"\n--- TOP 15 LOWEST EST-SCORE (sqrt-A) SHAPES FOR brot={brot} (RC>=295) ---")
        for c in sub[:15]:
            print(
                f"({c['R']:2d},{c['B']:3d},{c['C']:3d}) RC={c['RC']:3d} A={c['A']:4d}(s={c['sel']:2d}) | "
                f"Q={c['Q_total']:3d}(ht={c['heur_temp']:3d},k2={c['k2_opt']},b2={c['b2']:2d}) T_h={c['t_heur']:5d}(out={c['t_out']},in={c['t_in']},g={c['t_giv']}) | "
                f"sc_sqrt={c['est_score_sqrt_M']:6.2f}M sc_lin={c['est_score_lin_M']:6.2f}M"
            )

    # Also print best per R for brot=7 and brot=8!
    for brot in [7, 8]:
        print(f"\n--- BEST SHAPE PER R FOR brot={brot} (RC >= 350, realistic accuracy!) ---")
        for R in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15]:
            sub = [c for c in candidates if c["brot"] == brot and c["R"] == R and c["RC"] >= 350]
            if not sub:
                continue
            sub.sort(key=lambda x: x["est_score_sqrt_M"])
            c = sub[0]
            print(
                f"R={R:2d}: ({c['R']:2d},{c['B']:3d},{c['C']:3d}) RC={c['RC']:3d} A={c['A']:4d}(s={c['sel']:2d}) | "
                f"Q={c['Q_total']:3d}(ht={c['heur_temp']:3d},k2={c['k2_opt']},b2={c['b2']:2d}) T_h={c['t_heur']:5d} | "
                f"sc_sqrt={c['est_score_sqrt_M']:6.2f}M sc_lin={c['est_score_lin_M']:6.2f}M"
            )

    # 4. Exact k2_opt cliff table for brot=6, 7, 8 as B varies (fixing RC=405)!
    print("\n=== 4. EXACT k2_opt & Q_total CLIFFS VS B (RC ~ 405, J=5) ===")
    for brot in [6, 7, 8]:
        print(f"\n--- brot = {brot} (beta*(N-1) = {brot*75}) ---")
        prev_k2 = None
        for B in [16, 31, 32, 33, 48, 63, 64, 65, 95, 111, 127, 128, 129, 133, 143, 160, 192, 255, 256, 257, 380, 435]:
            # Pick R so A <= 2048
            R = max(1, min(9, (2048 - 76) // B))
            C = round(405 / R)
            r = eval_config(R, B, C, brot, 5)
            if r is None:
                continue
            flag = " <-- CLIFF!" if prev_k2 is not None and r["k2_opt"] != prev_k2 else ""
            prev_k2 = r["k2_opt"]
            print(
                f"B={B:3d} (R={R:2d},C={C:3d},A={r['A']:4d}) b2={r['b2']:2d} k2={r['k2_opt']} | "
                f"Q={r['Q_total']:3d} (hp={r['heur_pers']:2d}, ht={r['heur_temp']:3d}, oq_t={r['oq_temp']:3d}, iq_t={r['iq_temp']:3d}) | "
                f"T_h={r['t_heur']:5d} (in={r['t_in']:5d}){flag}"
            )

    # 5. Check ang_temp > heur_temp? When is heur_temp SMALLEST?
    print("\n=== 5. LOWEST Q_total SHAPES WITH RC >= 350 (ANY brot in 6..8, ANY J in 1..15) ===")
    low_q = []
    for brot in [6, 7, 8]:
        for R in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15]:
            for B in [31, 32, 48, 63, 64, 65, 79, 95, 111, 127, 129, 133, 160, 192, 255, 257, 380]:
                if N + R * B > 2048:
                    continue
                C = math.ceil(360 / R)
                for J in [1, 3, 5]:
                    r = eval_config(R, B, C, brot, J)
                    if r is not None:
                        low_q.append(r)
    low_q.sort(key=lambda x: (x["Q_total"], x["t_heur"]))
    for c in low_q[:15]:
        print(
            f"({c['R']:2d},{c['B']:3d},{c['C']:3d}) b={c['brot']} J={c['J']} A={c['A']:4d} | "
            f"Q={c['Q_total']:3d} (hp={c['heur_pers']},ap={c['ang_pers']},ht={c['heur_temp']},k2={c['k2_opt']}) | "
            f"T_h={c['t_heur']:5d} | W_cap={c['max_ang_temp_under_cap']:3d} free={c['ang_temp_always_free']}"
        )

    Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_chem_neon_xhigh_paradigm\chem_spinfree_audit.json").write_text(
        json.dumps(out, indent=2)
    )


if __name__ == "__main__":
    main()
