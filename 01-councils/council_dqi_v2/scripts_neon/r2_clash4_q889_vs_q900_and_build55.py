#!/usr/bin/env python3
"""
Council #5 Round 2 (Chair 1: Neon XHigh) — Clash #4:
Exact Zero-Double-Counting Head-to-Head Comparison (Q = 889 vs Q = 900 vs Q = 901)
& Concrete Build #55 Verification Table.

Loads verified receipts directly from:
  - #47 official 3-draw baseline (Q=889, 326,578.20045572915 mean T, R0=1.1912604648115832)
  - #53 wide.csv exact per-site width & saving audit (r2_clash1_s3_results.json)
  - Reconciled #49 Council #3 spec (-542 T, fixing Neon's -60 node-7 error)
  - #53 converter leaf (-63 charged T, -152 static T, excluding #49-overlapping -2 early f31)
  - Astra R1 ripple22 hybrid (-4.5 mean T) & shortened Chien trace checks (-24.811 mean T)
  - Any NEW Round 2 verified inv6 witness (passed via --inv6-delta-t if found!)

Resource constraints: CPU-only, single-threaded, peak RSS < 50 MB, zero dqi.kmb I/O.
"""
import argparse
import json
import math
import pathlib
import tracemalloc

tracemalloc.start()

HERE = pathlib.Path(__file__).resolve().parent
S3_JSON = HERE / "r2_clash1_s3_results.json"
OUT_JSON = HERE / "r2_clash4_results.json"

# Exact official #47 constants
Q47 = 889
T47_STATIC = 327469
T47_MEAN = 326578.20045572915
N_SHOTS = 102400
EPS0 = 1.0 - (2.0 ** (-128.0 / N_SHOTS))
R0 = math.log(2.0) / (-math.log(0.5 + 2.0 * math.sqrt(EPS0)))
SCORE47_B = R0 * (Q47 ** 2) * T47_MEAN / 1e9
PRICE_889 = R0 * (Q47 ** 2)  # score units per 1 uniform T at Q=889

def score_B(Q: int, T: float, R: float = R0) -> float:
    return R * (Q ** 2) * T / 1e9

def t_for_score(Q: int, target_B: float, R: float = R0) -> float:
    return (target_B * 1e9) / (R * (Q ** 2))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inv6-delta-t", type=float, default=0.0,
                    help="Verified new Round 2 inv6 delta T at Q=889 (negative = saving)")
    ap.add_argument("--inv6-note", type=str, default="no new 12-wire witness <=18 T",
                    help="Provenance note for inv6 delta")
    args = ap.parse_args()

    s3_data = json.loads(S3_JSON.read_text(encoding="utf-8"))
    wide_q900 = s3_data["wide_csv_summary"]["s12_wide_Q900"] + s3_data["wide_csv_summary"]["s3_wide_Q900"]
    wide_q901 = s3_data["wide_csv_summary"]["s12_wide_Q901"] + s3_data["wide_csv_summary"]["s3_wide_Q901"]
    assert wide_q900 == 850 and wide_q901 == 4547

    print("=== #47 CERTIFIED BASELINE & EXACT TARGET CUTOFFS ===")
    print(f"  Q={Q47}, static_T={T47_STATIC}, mean_T={T47_MEAN:.6f}, R0={R0:.12f}, Score={SCORE47_B:.9f}B")
    print(f"  1 uniform T at Q=889 = {PRICE_889:.2f} score units; 1 Q (889->888) = {T47_MEAN*(1-(888/889)**2):.2f} T-eq")
    print(f"  Q^2 tax 889->900: {(900/889)**2 - 1:.6%} = {T47_MEAN - t_for_score(900, SCORE47_B):.2f} T (at Q=900) to tie #47")
    print(f"  Q^2 tax 889->901: {(901/889)**2 - 1:.6%} = {T47_MEAN - t_for_score(901, SCORE47_B):.2f} T (at Q=901) to tie #47")

    cutoffs = {}
    for target_B in [304.332, 300.0, 299.0, 290.0, 270.0]:
        cutoffs[str(target_B)] = {
            "Q889_need_delta_T": round(t_for_score(889, target_B) - T47_MEAN, 1),
            "Q900_need_delta_T": round(t_for_score(900, target_B) - T47_MEAN, 1),
            "Q901_need_delta_T": round(t_for_score(901, target_B) - T47_MEAN, 1),
        }
        print(f"  Target {target_B:7.3f}B: Q=889 needs {cutoffs[str(target_B)]['Q889_need_delta_T']:+8.1f} T | "
              f"Q=900 needs {cutoffs[str(target_B)]['Q900_need_delta_T']:+8.1f} T | "
              f"Q=901 needs {cutoffs[str(target_B)]['Q901_need_delta_T']:+8.1f} T")

    # Exact disjoint patch inventory (ZERO double-counting!)
    # Note overlaps explicitly handled:
    #   - #49 early f31 (-2 T) == #53 early f31 (-2 T) -> counted ONCE in #49!
    #   - #49 Council #3 Neon had -60 node-7 -> REMOVED (Astra proved tie at 0), so #49 = -542 T!
    #   - #49 8 Hermite returns (-104 T) OVERLAPS wide_csv reverse_pair (-848 T at Q=901) -> net wide = -744 T!
    #   - #49 hoist5 (-168 T) OVERLAPS hoist7 (-1,244 T at Q=900) -> net hoist7 over #49 = -1,076 T!
    patches_889 = [
        {"id": "P1_council49_reconciled", "delta_mean_T": -542.0, "delta_static_T": -1162, "Q": 889, "status": "VERIFIED_COMPONENT",
         "detail": "nodes 1&2 (-273), hoist5 (-168), 8 Hermite ret (-104), early f31 (-2), +5 extract cache lost = -542 mean T; plus -620 static branch routing"},
        {"id": "P2_#53_converter_leaf_virtual_denom", "delta_mean_T": -63.0, "delta_static_T": -152, "Q": 889, "status": "VERIFIED_COMPONENT",
         "detail": "e = d*s + P virtual denominator (-35 fwd, -28 charged ret = -63 charged, -152 static) + in-place suffix basis (L=865 in 8-frame loop); excludes #49 early f31"},
        {"id": "P3_astra_ripple22_hybrid_r21", "delta_mean_T": -4.5, "delta_static_T": 0, "Q": 889, "status": "VERIFIED_COMPONENT",
         "detail": "Hybrid 24-control zero test (r=21): 9 calls x 0.5 mean T saved, 0 static T, 22,528 tests passed"},
        {"id": "P4_astra_chien_shortened_checks", "delta_mean_T": -24.811, "delta_static_T": 255, "Q": 889, "status": "VERIFIED_COMPONENT_WITH_CLASSICAL_CAVEAT",
         "detail": "Skip inactive columns Z in Chien (24 helpers unchanged, -24.811 +/- 0.044 mean T); requires 177,753-bit GF(2) row-reduction controller (A/B gate on wall-time!)"},
    ]
    if args.inv6_delta_t != 0.0:
        patches_889.append({
            "id": "P5_neon_r2_inv6_12wire", "delta_mean_T": args.inv6_delta_t, "delta_static_T": int(round(args.inv6_delta_t)),
            "Q": 889, "status": "VERIFIED_COMPONENT", "detail": args.inv6_note
        })

    # Build Head-to-Head Stacks
    dT_55A_clean = sum(p["delta_mean_T"] for p in patches_889 if p["id"] != "P4_astra_chien_shortened_checks")
    dT_55A_full  = sum(p["delta_mean_T"] for p in patches_889)

    stacks = []
    def add_stack(name, Q, dT, tag, note):
        T = T47_MEAN + dT
        B = score_B(Q, T)
        stacks.append({
            "name": name, "Q": Q, "delta_T_vs_#47": round(dT, 3),
            "projected_mean_T": round(T, 3), "projected_score_B": round(B, 6),
            "delta_B_vs_#47": round(B - SCORE47_B, 6),
            "gap_to_sota_304_332B": round(B - 304.332, 6),
            "tag": tag, "note": note,
        })

    # Control
    add_stack("#47 Certified Control", 889, 0.0, "CERTIFIED", "Official 3-draw mean")
    # Stack A: Q = 889
    add_stack("#55-A Clean (Q=889, P1+P2+P3, no Chien controller bloat)", 889, dT_55A_clean,
              "PROJECTED_FROM_VERIFIED_COMPONENTS", "Recommended immediate build candidate; zero classical-op bloat")
    add_stack("#55-A+ Full (Q=889, P1+P2+P3+P4)", 889, dT_55A_full,
              "PROJECTED_FROM_VERIFIED_COMPONENTS", "Includes Astra shortened Chien (-24.81 T) if wall-time passes A/B gate")

    # Stack B1: Q = 900 on #47's 889 base (STRICT wide.csv compliance: only 850 T fits at Q<=900!)
    # Wide Q<=900 (-850) + hoist7 net of hoist5 (-1,076) + 25-lane Chien (-165) + P1..P4 (note: P1 -542 has NO Hermite overlap at Q=900 since reverse_pair needs Q=901!)
    dT_B1 = dT_55A_full - wide_q900 - (1244 - 168) - 165
    add_stack("Stack B1: Q=900 on #47 889-base (honest wide.csv Q<=900 only)", 900, dT_B1,
              "PROJECTED_FROM_VERIFIED_COMPONENTS", "3,697 T of wide package needs Q=901 -> ONLY -850 T wide fits at Q=900!")

    # Stack B2: Q = 901 (ALL 4,547 T wide kernels fit; minus 104 T Hermite overlap with #49!)
    # Wide Q<=901 net of Hermite overlap (-4,443) + hoist7 net of hoist5 (-1,076) + 26-lane Chien (-180) + P1..P4
    dT_B2 = dT_55A_full - (wide_q901 - 104) - (1244 - 168) - 180
    add_stack("Stack B2: Q=901 (all 4,547 T wide kernels fit)", 901, dT_B2,
              "PROJECTED_FROM_VERIFIED_COMPONENTS", "All wide kernels fit, but +8,642 T Q^2 tax overwhelms -6,333 T total gain")

    # Stack B3: Q = 900 WITH hypothetical 1-Q base shave (889->888 base so all 4,547 T fit at Q=900!)
    dT_B3 = dT_55A_full - (wide_q901 - 104) - (1244 - 168) - 165
    add_stack("Stack B3: Q=900 + HYPOTHETICAL 1-Q base shave (no new S3)", 900, dT_B3,
              "HYPOTHETICAL_PROJECTION", "Even with free 1-Q base shave, loses +1.56B to #47 and +2.16B to #55-A+")

    # Counterfactuals: adding M28's unsolved -4,307 T non-split-root S3 mechanism!
    add_stack("Counterfactual C1: Q=900 + 1-Q shave + M28 S3(-4,307)", 900, dT_B3 - 4307,
              "COUNTERFACTUAL_UNSOLVED_S3", "Still +0.54B behind V23 304.332B unless inv6<=15 (-557 T) also added!")
    add_stack("Counterfactual C2: Q=889 #55-A+ + M28 S3(-4,307)", 889, dT_55A_full - 4307,
              "COUNTERFACTUAL_UNSOLVED_S3", "SMASHES Public SOTA 304.332B by -1.52B (302.814B)!")
    add_stack("Public SOTA Reference: Lavrentev V23 (Q=900)", 900, 315395.8 - T47_MEAN,
              "PUBLIC_LEADERBOARD_REFERENCE", "315,395.8 mean T/shot at Q=900 (reconciled by #51)")

    print("\n=== HEAD-TO-HEAD STACK COMPARISON (Q = 889 vs Q = 900 vs Q = 901) ===")
    for s in stacks:
        print(f"  {s['name']:60s} | Q={s['Q']:3d} | dT={s['delta_T_vs_#47']:+9.1f} | "
              f"T={s['projected_mean_T']:9.1f} | {s['projected_score_B']:9.4f}B | vs#47={s['delta_B_vs_#47']:+7.4f}B")

    cur_mem, peak_mem = tracemalloc.get_traced_memory()
    out = {
        "baseline_#47": {"Q": Q47, "static_T": T47_STATIC, "mean_T": T47_MEAN, "R0": R0, "score_B": SCORE47_B, "price_per_T_at_889": PRICE_889},
        "target_cutoffs": cutoffs,
        "disjoint_patches_Q889": patches_889,
        "head_to_head_stacks": stacks,
        "peak_heap_mib": round(peak_mem / (1024 * 1024), 3),
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nPeak Python heap: {peak_mem / (1024*1024):.3f} MiB | Wrote {OUT_JSON}")

if __name__ == "__main__":
    main()
