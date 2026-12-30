# SPDX-License-Identifier: Apache-2.0
"""Quick 30s targeted verification of:
  1. H >= 0 + partial-h champions on j6_1: L=6 nh=3 (1 MAJ gate!) and L=7 nh=4 with ub=+1, cap=60!
  2. Track 0 (unchanged council58/p0.npy) with 4q_3and_cap60 (3 inner ANDs) and 4q_2and_q4_cap60!
"""
import os, sys, json, time
for e in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[e] = "1"
from pathlib import Path
import numpy as np
import warnings
warnings.filterwarnings("ignore", message="Unrecognized options detected:")

HERE = Path(__file__).resolve().parent
COUNCIL = HERE.parent / "council58"
SHORT = HERE.parent / "neon58_short"
for _p in (COUNCIL, COUNCIL / "engine", COUNCIL / "engine/vendor", SHORT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from short_parity import N
from verify_sweet_spots_v2 import verify_one

def main():
    ref = np.load(COUNCIL / "base.npy", mmap_mode="r")
    bank = json.loads((HERE / "milp_cubic_bank.json").read_text())
    p_idx = np.unique(np.r_[np.arange(2048), np.arange(0, N, 37)])

    # Exact 3-AND (p34, p35, p45) unclamped cubic matching (q+w)^3 to <= 1.0 U before cap=60!
    c_4q3 = dict(
        even_u=False, n_and=3, max_val=63, max_err=1.1,
        quarters={
            "0": {"1": 0, "m3": 0, "m4": 0, "m5": 0, "m6": 0, "m7": 0, "p34": 0, "p35": 0, "p45": 0},
            "1": {"1": 1, "m3": 3, "m4": 1, "m5": 1, "m6": 0, "m7": 0, "p34": 1, "p35": 1, "p45": 0},
            "2": {"1": 8, "m3": 8, "m4": 4, "m5": 2, "m6": 1, "m7": 0, "p34": 2, "p35": 1, "p45": 1},
            "3": {"1": 27, "m3": 17, "m4": 8, "m5": 4, "m6": 2, "m7": 1, "p34": 2, "p35": 1, "p45": 1},
        },
    )
    # Exact 4q_2and shifted +1 on q=3 (fixes negative skew on p0.npy!)
    c_4q2_p0 = dict(
        even_u=False, n_and=2, max_val=63, max_err=1.3,
        quarters={
            "0": {"1": 0, "m3": 0, "m4": 0, "m5": 0, "m6": 0, "m7": 0, "p34": 0, "p35": 0},
            "1": {"1": 1, "m3": 3, "m4": 1, "m5": 1, "m6": 1, "m7": 0, "p34": 1, "p35": 0},
            "2": {"1": 8, "m3": 8, "m4": 4, "m5": 2, "m6": 1, "m7": 1, "p34": 2, "p35": 1},
            "3": {"1": 27, "m3": 18, "m4": 8, "m5": 4, "m6": 2, "m7": 1, "p34": 2, "p35": 1},
        },
    )
    bank["4q_3and_cap60"] = c_4q3
    bank["4q_2and_p0_shift"] = c_4q2_p0

    cands = [
        ("j61_L6_h3_i7_4q2and_Hge0_cap60", "j6_1",    761.75, 6, 3, 7, "4q_2and_orig",     +1, 60),
        ("j61_L6_h4_i7_4q2and_Hge0_cap60", "j6_1",    761.75, 6, 4, 7, "4q_2and_orig",     +1, 60),
        ("j61_L7_h4_i7_4q2and_Hge0_cap60", "j6_1",    761.75, 7, 4, 7, "4q_2and_orig",     +1, 60),
        ("T0_p0_L6_h6_4q3and_cap60",       "p0_base", 769.75, 6, 6, 7, "4q_3and_cap60",    +1, 60),
        ("T0_p0_L6_h6_4q2and_p0shift",     "p0_base", 769.75, 6, 6, 7, "4q_2and_p0_shift", +1, 60),
    ]
    out = []
    for name, fmode, fcost, L, nh_k, max_i, cname, ubf, fcap in cands:
        res = verify_one(name, fmode, fcost, L, nh_k, max_i, cname, bank[cname], ubf, fcap, ref, p_idx)
        if res is not None:
            out.append(res)
    if out:
        v2_p = HERE / "verified_sweet_spots_v2.json"
        existing = json.loads(v2_p.read_text()) if v2_p.exists() else []
        by_name = {r["name"]: r for r in existing}
        for r in out:
            by_name[r["name"]] = r
        v2_p.write_text(json.dumps(list(by_name.values()), indent=2) + "\n")
    print(f"Extra verified: {len(out)} / {len(cands)}", flush=True)

if __name__ == "__main__":
    main()
