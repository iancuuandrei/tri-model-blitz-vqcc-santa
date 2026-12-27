"""Round 2 Script 16: Exact Width-Constrained Multiplicative Complexity Audit,
Astra J=8 vs J=5..7 Crossover Analysis, and Exact SpinFreeData_V1 3-Way Hybrid Pricing!

Exposes:
  1. The 128-Qubit Width Obstruction in Fable's unconstrained t^2 counting bound.
  2. The 14.3% Free Sign-Gauge Omission in Fable's counting bound (35 -> 30 bits at J=5, 48 at J=8).
  3. Exact Width-Constrained Adaptive Live-Ancilla + Streamed (ALSP) counting bound vs
     Fixed-Cache Bilinear (Astra 5+5 / Neon 4+6 / 4+5) counting bound vs MDCP-Exact constructive!
  4. Exact SpinFreeData_V1 official pricing across ALL 3-Way Hybrids:
     (13,127,32), (14,127,30), (26,127,16), (9,127,45), (8,127,48) at J=5,6,7,8, Q10-DC & Q9-DC!
"""
import os
for _k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"

import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers")
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1

SCRIPT_DIR = Path(__file__).resolve().parent
OUT_JSON = SCRIPT_DIR / "16_r2_astra_J8_and_3way_hybrid_pricing.json"
REF_SCORE = 6_881_997_448.62
LAM_THEORY_MIN = math.sqrt(559.1324731485038 * 3.914898)


def spinfree_exact(R, B, C, brot, J, temp_extra=0):
    m = SpinFreeData_V1(R, B, C, 76, 10, brot)
    op = m.outer_state_prep_qubit_cost()
    ip = m.inner_state_prep_qubit_cost()
    to, ti, tr = m.outer_state_prep(), m.inner_state_prep(), m.givens_rotations()
    H = int(to + ti + tr)
    sa = (76 + R * B - 1).bit_length()
    allow = 128 - sa - J * brot
    assert allow >= 0, f"Width violation! sa={sa} J*b={J*brot}"
    Q = int(op["persistent"] + ip["persistent"] + J * brot + max(op["temporary"], ip["temporary"], temp_extra))
    return {
        "R": R, "B": B, "C": C, "brot": brot, "J": J, "K": (75 + J - 1) // J,
        "A_nom": 76 + R * B, "sa": sa, "allow_temp": allow,
        "H": H, "Q": Q, "t_prep": int(max(op["temporary"], ip["temporary"])),
    }


def score_of(H, Q, ccx_pass, lam):
    s = lam * (H + 2.0 * ccx_pass) * Q
    return s, REF_SCORE / s


def ccx_cap_for(H, Q, target_M, lam):
    return int(math.floor(((target_M * 1e6) / (lam * Q) - H) / 2.0))


def counting_bounds_loader(a_eff_bits, rows, m_payload, cared_bits_per_row, W_live_max, inherited_gauge_wires, D_cache, b_lo, b_hi):
    """Compute THREE exact lower bounds (CCX per single loader) for a loader with:
      - rows: distinct address rows (e.g. 1219, 1024, 512)
      - a_eff_bits: active address bits (11, 10, 9)
      - m_payload: non-gauge output payload bits (e.g. 6*J = 30, 36, 42, 48)
      - cared_bits_per_row: actual cared non-gauge payload bits per row (e.g. 3.48*J)
      - W_live_max: max simultaneous clean ancilla wires = allow_temp - 2 (2 scratch wires for streaming)
      - inherited_gauge_wires: J free quadratic monomials inherited in MSBs (for followers!)
      - D_cache, b_lo, b_hi: fixed-cache bilinear parameters (e.g., 5+5 or 4+6 or 4+5)
    """
    info_bits = rows * cared_bits_per_row
    # Subtract free linear-in-inputs capacity (a_eff_bits + inherited_gauge_wires) * m_payload?
    # Actually linear + pure terms are already counted cleanly in each model:

    # 1. Fable's UNCONSTRAINED width-ignored Boyar-Peralta counting bound (t^2 + (2a + m) t + a*m >= info_bits)
    # Using a_in = a_eff_bits + inherited_gauge_wires (free inputs on followers!)
    a_in = a_eff_bits + inherited_gauge_wires
    rem1 = max(0.0, info_bits - a_in * m_payload)
    b1 = 2 * a_in + m_payload
    t_unconstrained = 0.5 * (-b1 + math.sqrt(b1 * b1 + 4.0 * rem1))

    # 2. EXACT WIDTH-CONSTRAINED Adaptive Live-Ancilla + Streamed (ALSP) counting bound!
    # First W = min(t, W_live_max) AND gates are kept alive -> carry W^2 + (2*a_in + m)*W bits.
    # If info_bits > capacity(W_live_max), remaining bits are carried by P streamed CCXs,
    # each reading ALL (a_in + W_live_max) live wires and fanning out to m_payload bits ->
    # 2*(a_in + W_live_max) + m_payload bits per streamed CCX!
    cap_W = a_in * m_payload + W_live_max * W_live_max + (2 * a_in + m_payload) * W_live_max
    if info_bits <= cap_W:
        t_alsp = t_unconstrained
        alsp_fits_in_width = True
    else:
        alsp_fits_in_width = False
        per_stream = 2 * (a_in + W_live_max) + m_payload
        t_alsp = W_live_max + (info_bits - cap_W) / per_stream

    # 3. FIXED-CACHE BILINEAR counting bound (Astra 5+5 / Neon 4+6 / 4+5):
    # Pure basis has (b_lo + b_hi - 1) functions (carrying (b_lo + b_hi - 1) * m_payload bits).
    # Each mixed bilinear CCX carries 2*(b_lo - 1 + b_hi - 1) + m_payload bits!
    # Cache costs (D_cache - inherited_gauge_wires) CCX!
    pure_dim = b_lo + b_hi - 1
    rem_mix = max(0.0, info_bits - pure_dim * m_payload)
    per_mix = 2 * (b_lo - 1 + b_hi - 1) + m_payload
    P_fixed = rem_mix / per_mix
    t_fixed_cache = max(0, D_cache - inherited_gauge_wires) + P_fixed

    return {
        "info_bits": round(info_bits, 1),
        "t_unconstrained": round(t_unconstrained, 2),
        "t_alsp_width_constrained": round(t_alsp, 2),
        "alsp_fits_in_width": alsp_fits_in_width,
        "W_live_max": W_live_max,
        "t_fixed_cache": round(t_fixed_cache, 2),
        "P_fixed_cache": round(P_fixed, 2),
        "bits_per_stream_alsp": 2 * (a_in + W_live_max) + m_payload,
        "bits_per_mix_fixed": per_mix,
    }


def total_pass_bounds(R, B, C, brot, J, rows, a_eff, b_lo, b_hi, cared_non_gauge_per_word, ob_cared_per_word=5.7):
    """Exact total CCX/pass across all K loaders (first loader + K-2 full followers + partial last loader)."""
    sf = spinfree_exact(R, B, C, brot, J)
    K = sf["K"]
    W_live_max = sf["allow_temp"] - 2  # reserve 2 scratch wires for streamed products
    l_bits = (b_lo - 1).bit_length()
    h_bits = (b_hi - 1).bit_length()
    D_cache = (b_lo - 1 - l_bits) + (b_hi - 1 - h_bits)
    # Effective average cared bits per word over all `rows` (76 one-body + (rows-76) two-body)
    tb_rows = rows - 76
    avg_cared_pw = (76 * ob_cared_per_word + tb_rows * cared_non_gauge_per_word) / rows

    tot_unc = 0.0
    tot_alsp = 0.0
    tot_fixed = 0.0
    for k in range(K):
        n_live = min(J, 75 - k * J)
        m_pay = (brot - 1) * n_live
        inh = 0 if k == 0 else (n_live if k == K - 1 else J)
        # Note: if k == K-1 and n_live < J, padded slots can hold the softest columns (0 mixed cost)
        cb = counting_bounds_loader(
            a_eff, rows, m_pay, avg_cared_pw * n_live, W_live_max, inh, D_cache, b_lo, b_hi
        )
        tot_unc += cb["t_unconstrained"]
        tot_alsp += cb["t_alsp_width_constrained"]
        tot_fixed += cb["t_fixed_cache"]
    return sf, {
        "rows": rows, "a_eff": a_eff, "split": f"{b_lo}x{b_hi}", "D_cache": D_cache,
        "W_live_max": W_live_max, "avg_cared_non_gauge_pw": round(avg_cared_pw, 3),
        "ccx_unconstrained": int(math.ceil(tot_unc)),
        "ccx_alsp_width_constrained": int(math.ceil(tot_alsp)),
        "ccx_fixed_cache_bound": int(math.ceil(tot_fixed)),
    }


def main():
    t0 = time.time()
    out = {"fable_bug_audit": {}, "astra_J8_audit": {}, "hybrid_frontier": [], "caps_175M_audit": []}

    # 1. Exact Audit of Fable's Stage C Bound vs Free Sign-Gauge + Width-Constrained ALSP!
    print("=== 1. AUDIT OF FABLE'S COUNTING BOUND (FREE SIGN-GAUGE & 128q WIDTH OBSTRUCTION) ===", flush=True)
    # Fable computed: J=5, m=35, cared=0.63*35=22.05/row, rows=1024 -> t^2+55t=22579 -> t=125.3 -> 15*125.3=1880
    # True non-gauge cared bits (subtracting 100% free bit 6 MSB!):
    #   guarded_relaxed eps=0.10: 3.48 non-gauge/word; w12 eps=0.10: 3.84 non-gauge/word
    #   guarded_relaxed eps=0.25: 3.01 non-gauge/word; w12 eps=0.25: 3.39 non-gauge/word
    fable_cmp = []
    for J in (5, 6, 7, 8):
        sf, bd = total_pass_bounds(13, 127, 32, 7, J, 1024, 10, 32, 32, 3.48)
        s_alsp, r_alsp = score_of(sf["H"], sf["Q"], bd["ccx_alsp_width_constrained"], 47.0)
        s_fix, r_fix = score_of(sf["H"], sf["Q"], bd["ccx_fixed_cache_bound"], 47.0)
        fable_cmp.append({
            "J": J, "Q": sf["Q"], "H": sf["H"], "W_live_max": bd["W_live_max"],
            "ccx_unconstrained": bd["ccx_unconstrained"],
            "ccx_alsp": bd["ccx_alsp_width_constrained"],
            "ccx_fixed_cache": bd["ccx_fixed_cache_bound"],
            "score_alsp_M_lam47": round(s_alsp / 1e6, 2),
            "score_fixed_M_lam47": round(s_fix / 1e6, 2),
        })
        print(f"  Q10-DC (13,127,32) eps=0.10 J={J}: Q={sf['Q']} W_live={bd['W_live_max']:2d} | unc={bd['ccx_unconstrained']:4d} | ALSP(128q)={bd['ccx_alsp_width_constrained']:4d} ({s_alsp/1e6:.2f}M) | fixed5x5={bd['ccx_fixed_cache_bound']:4d} ({s_fix/1e6:.2f}M)", flush=True)
    out["fable_bug_audit"]["Q10_J_sweep_eps10"] = fable_cmp

    # 2. Exact Audit of Astra's Section 7 Challenge on 9/127/45 (and 8/127/48)!
    print("\n=== 2. AUDIT OF ASTRA'S J=8 vs J=5..7 & SECTION 7 CHALLENGE ON 9/127/45 ===", flush=True)
    astra_rows = []
    for R, B, C, rows, a_eff, b_lo, b_hi, tag in [
        (9, 127, 45, 1219, 11, 32, 39, "9/127/45 unshared (Astra baseline)"),
        (8, 127, 48, 1092, 11, 32, 35, "8/127/48 unshared (Neon BP-A / Astra)"),
        (13, 127, 32, 1024, 10, 32, 32, "13/127/32 Q10-DC (mask 1856, 0 coll)"),
        (14, 127, 30, 1024, 10, 32, 32, "14/127/30 Q10-DC (Neon dead-zone, 0 coll)"),
        (26, 127, 16, 1024, 10, 32, 32, "26/127/16 Q10-DC (dead-zone 2-mask)"),
        (13, 127, 32, 512, 9, 16, 32, "13/127/32 Q9-DC (dead-zone 2-mask, 512r)"),
        (14, 127, 30, 512, 9, 16, 32, "14/127/30 Q9-DC (dead-zone 2-mask, 512r)"),
        (26, 127, 16, 512, 9, 16, 32, "26/127/16 Q9-DC (dead-zone 3-mask, 512r)"),
    ]:
        for eps_lbl, cared_pw in [("no_dc_6.00", 6.00), ("eps10_3.48", 3.48), ("eps25_3.01", 3.01), ("eps50_2.63", 2.63)]:
            for J in (5, 7, 8):
                sf, bd = total_pass_bounds(R, B, C, 7, J, rows, a_eff, b_lo, b_hi, cared_pw)
                cap175_470 = ccx_cap_for(sf["H"], sf["Q"], 175.0, 47.0)
                cap175_475 = ccx_cap_for(sf["H"], sf["Q"], 175.0, 47.5)
                cap200_470 = ccx_cap_for(sf["H"], sf["Q"], 200.0, 47.0)
                s_alsp_47, r_alsp_47 = score_of(sf["H"], sf["Q"], bd["ccx_alsp_width_constrained"], 47.0)
                s_fix_47, r_fix_47 = score_of(sf["H"], sf["Q"], bd["ccx_fixed_cache_bound"], 47.0)
                s_alsp_475, _ = score_of(sf["H"], sf["Q"], bd["ccx_alsp_width_constrained"], 47.5)
                rec = {
                    "tag": tag, "shape": [R, B, C], "rows": rows, "eps_regime": eps_lbl, "J": J,
                    "H": sf["H"], "Q": sf["Q"], "W_live": bd["W_live_max"],
                    "cap_175M_lam47": cap175_470, "cap_175M_lam475": cap175_475, "cap_200M_lam47": cap200_470,
                    "ccx_alsp": bd["ccx_alsp_width_constrained"],
                    "ccx_fixed": bd["ccx_fixed_cache_bound"],
                    "score_alsp_M_47": round(s_alsp_47 / 1e6, 2),
                    "score_alsp_M_475": round(s_alsp_475 / 1e6, 2),
                    "score_fixed_M_47": round(s_fix_47 / 1e6, 2),
                    "ratio_alsp_47": round(r_alsp_47, 2),
                    "beats_175M_alsp_47": s_alsp_47 < 175e6,
                    "beats_175M_fixed_47": s_fix_47 < 175e6,
                }
                out["hybrid_frontier"].append(rec)
                if eps_lbl in ("eps10_3.48", "eps25_3.01") and J in (5, 8):
                    mark = " *** <175M! ***" if s_alsp_47 < 175e6 else (" [<200M]" if s_alsp_47 < 200e6 else "")
                    print(f"  {tag:40s} {eps_lbl:10s} J={J} Q={sf['Q']} | cap175={cap175_470:4d} | ALSP={bd['ccx_alsp_width_constrained']:4d} ({s_alsp_47/1e6:6.2f}M) | fix={bd['ccx_fixed_cache_bound']:4d} ({s_fix_47/1e6:6.2f}M){mark}", flush=True)

    # 3. Price our ACTUAL CONSTRUCTIVE MDCP-EXACT CCX counts once Script 15 lands (also include reference grid!)
    print("\n=== 3. EXACT SCORE GRID FOR ACTUAL CONSTRUCTIVE CCX/PASS (lam = 47.0 & 47.5) ===", flush=True)
    grid = []
    for R, B, C, label in [(13, 127, 32, "13,127,32"), (14, 127, 30, "14,127,30"), (26, 127, 16, "26,127,16"), (9, 127, 45, "9,127,45")]:
        for J in (5, 6, 7, 8):
            sf = spinfree_exact(R, B, C, 7, J)
            row = {"shape": label, "J": J, "H": sf["H"], "Q": sf["Q"], "allow_temp": sf["allow_temp"]}
            for ccx in (1100, 1300, 1500, 1700, 1900, 2100, 2400, 2800):
                s47, _ = score_of(sf["H"], sf["Q"], ccx, 47.0)
                row[f"M_at_{ccx}"] = round(s47 / 1e6, 2)
            row["cap_175M_47"] = ccx_cap_for(sf["H"], sf["Q"], 175.0, 47.0)
            row["cap_200M_47"] = ccx_cap_for(sf["H"], sf["Q"], 200.0, 47.0)
            grid.append(row)
    out["score_grid_lam47"] = grid
    for g in grid:
        if g["shape"] in ("14,127,30", "26,127,16") and g["J"] in (5, 7, 8):
            print(f"  {g['shape']} J={g['J']} H={g['H']} Q={g['Q']} | cap175={g['cap_175M_47']} cap200={g['cap_200M_47']} | @1300={g['M_at_1300']}M @1500={g['M_at_1500']}M @1700={g['M_at_1700']}M @1900={g['M_at_1900']}M @2100={g['M_at_2100']}M", flush=True)

    out["seconds"] = time.time() - t0
    OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nDone in {time.time()-t0:.2f}s | Saved {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
