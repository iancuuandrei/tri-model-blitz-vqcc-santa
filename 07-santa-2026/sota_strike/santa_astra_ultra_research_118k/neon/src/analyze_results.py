import csv
import json
import math
import os
import statistics
from collections import defaultdict

ROOT = r"D:\tri-model-blitz\03-santa-2026-elf-calc"
PARENT = os.path.join(ROOT, "sota_strike", "santa_astra_ultra_research_118k")
NEON = os.path.join(PARENT, "neon")


def main():
    with open(os.path.join(NEON, "cohort_audit.json")) as f:
        audit = json.load(f)
    with open(os.path.join(NEON, "theory_diagnostics.json")) as f:
        tdiag = json.load(f)
    with open(os.path.join(NEON, "theory_bounds.json")) as f:
        tbounds = json.load(f)
    with open(os.path.join(NEON, "verified_cohort.json")) as f:
        vcohort = json.load(f)

    cohort_ids = list(audit.keys())
    print("=== VERIFIED COHORT SUMMARY (12 PUZZLES) ===")
    methods = sorted(vcohort.keys())
    for m in methods:
        rec = vcohort[m]
        ver_ok = rec["verifier"]["returncode"] == 0
        # Compute scratch total on solved
        s_tot = sum(audit[pid]["scratch_len"] for pid in rec["per_puzzle"] if rec["per_puzzle"][pid]["ok"])
        f_tot = rec["frontier_len_on_solved"]
        tot = rec["total_len_on_solved"]
        # Compare against C2 if available
        c2_delta = ""
        if "C2_per_target_mitm" in vcohort:
            c2_tot = sum(
                vcohort["C2_per_target_mitm"]["per_puzzle"][pid]["len"]
                for pid in rec["per_puzzle"]
                if rec["per_puzzle"][pid]["ok"] and vcohort["C2_per_target_mitm"]["per_puzzle"][pid]["ok"]
            )
            c2_delta = f" vs_C2={tot - c2_tot:+5d}"
        print(
            f"  {m:<26} solved={rec['solved_count']:2d}/12 tot={tot:5d} "
            f"vs_F={tot-f_tot:+5d} vs_S={tot-s_tot:+5d}{c2_delta} "
            f"rd/R={rec['pooled_readers_per_R']:.3f} ver={'PASS' if ver_ok else 'FAIL'}"
        )

    # Per-puzzle table
    print("\n=== PER-PUZZLE VERIFIED LENGTHS ===")
    show_m = [m for m in ["C1_smooth_cont_24", "C1_smooth_cont_30", "C2_per_target_mitm",
                          "J1_jimps_pure", "J2_coupled_layers", "J3_jimps_hybrid",
                          "F1_frontier_resynth_50", "F1_frontier_resynth_70", "F1_frontier_resynth_80"] if m in vcohort]
    hdr = f"{'id':<12} {'F':>4} {'S':>4} " + " ".join(f"{m[:7]:>7}" for m in show_m)
    print(hdr)
    for pid in cohort_ids:
        vals = []
        for m in show_m:
            pp = vcohort[m]["per_puzzle"].get(pid, {})
            vals.append(f"{pp['len']:>7}" if pp.get("ok") else f"{'FAIL':>7}")
        print(f"{pid:<12} {audit[pid]['frontier_len']:>4} {audit[pid]['scratch_len']:>4} " + " ".join(vals))

    # Load optional seedcheck if available
    seedcheck = None
    sc_path = os.path.join(NEON, "verified_seedcheck.json")
    if os.path.exists(sc_path):
        with open(sc_path) as f:
            seedcheck = json.load(f)

    # Load forensic summary
    forensic = None
    fd_path = os.path.join(NEON, "forensic_dag.json")
    if os.path.exists(fd_path):
        with open(fd_path) as f:
            forensic = json.load(f)

    # Build consolidated round1.json
    round1 = {
        "meta": {
            "specialist": "B (Number theory and constructive achievability)",
            "round": 1,
            "workspace": NEON,
            "reference_frontier_score": 123778,
            "reference_scratch_score": 134048,
            "cohort_ids": cohort_ids,
            "cohort_frontier_sum": sum(audit[pid]["frontier_len"] for pid in cohort_ids),
            "cohort_scratch_sum": sum(audit[pid]["scratch_len"] for pid in cohort_ids),
            "constraints": {
                "single_threaded": True,
                "gpu_used": False,
                "network_used": False,
                "offline": True,
                "native_verifier_checked_all": True,
            },
        },
        "cohort_audit": audit,
        "forensic_dag": forensic,
        "theory_diagnostics": tdiag,
        "theory_bounds": tbounds,
        "verified_experiments": vcohort,
        "verified_seedcheck": seedcheck,
    }
    out_path = os.path.join(NEON, "round1.json")
    with open(out_path, "w") as f:
        json.dump(round1, f, indent=2)
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
