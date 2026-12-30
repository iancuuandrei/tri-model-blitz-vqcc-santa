# SPDX-License-Identifier: Apache-2.0
"""Audit all #144 near-miss targets: exact metrics, chains, free batches, and compiler structure."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import numpy as np

SRC144 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_144_rtx5050_bank98_on_15m96_17m20_12x111")
SRC143 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_143_neon_car5quad_cache89_priority66_compiler")
OUT_DIR = Path(__file__).resolve().parent

sys.path.insert(0, str(SRC143))
from guard143 import peak_rss_bytes, setup_apache_paths

setup_apache_paths()
from v10_mega_compile_v143 import compute_walk_score, inspect_batch_structure
from dfthcsos.scoreinfra import dfthc_math as dm, reference as ref

TARGETS = [
    ("11_127_35_H4full", (11, 127, 35), "work/11_127_35/H4full/scale/scale3.npz", "work/11_127_35/H4full/config.json"),
    ("11_127_35_H1_m18", (11, 127, 35), "work/11_127_35/H1_m18/scale/scale3.npz", "work/11_127_35/H1_m18/config.json"),
    ("11_127_35_H2B3", (11, 127, 35), "work/11_127_35/H2B3/scale/scale3.npz", "work/11_127_35/H2B3/config.json"),
    ("11_127_37_H6_5xL12", (11, 127, 37), "extensions/11_127_37_H6_5xL12_relax/step0.npz", "work/11_127_37/H6_5xL12/config.json"),
    ("11_127_37_H12_9f_mix", (11, 127, 37), "extensions/11_127_37_H12_9f_mix_relax/step1.npz", "work/11_127_37/H12_9f_mix/config.json"),
    ("12_111_35_B1fit_12", (12, 111, 35), "extensions/12_111_35_B1fit_12_regrow/step1.npz", "work/12_111_35/B1fit_12/config.json"),
    ("11_127_35_H3", (11, 127, 35), "extensions/11_127_35_H3_regrow/step1.npz", "work/11_127_35/H3/config.json"),
]


def main():
    r144 = json.loads((SRC144 / "results.json").read_text(encoding="utf-8"))
    print("=== ALL 18 ARMS IN #144 ===")
    for arm in r144["arms"]:
        m = arm["metrics"]
        print(
            f"  {arm['shape']:9s} {arm['name']:18s} | e1={m['error_1']*1000:6.3f} e2={m['error_2']*1000:6.3f} "
            f"lam={m['lambda_eff']:7.4f} Egap={m['E_gap']:.6f} | nom_ccx={str(arm.get('nominal_ccx')):>5s} "
            f"| {arm['status']:14s} | {arm['table']}"
        )

    # Load cached reference from #144 fci_cache if available, else raw
    sys.path.insert(0, str(SRC144))
    import fcicache90
    raw_ref = fcicache90.reference(ref)
    fixed = ref.load_fixed_shifts()
    S = dm.symmetric_from_lower(fixed["Hsym_lower"], 76).astype(float)
    beta = float(fixed["H1_I"].item()) - np.trace(S) / 2.0

    audit = {}
    print("\n=== DETAILED AUDIT OF TARGET NEAR-MISSES ===")
    for label, shape_rbc, rel_npz, rel_cfg in TARGETS:
        npz_path = SRC144 / rel_npz
        cfg_path = SRC144 / rel_cfg
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        # Also check selected_partition.json if present
        sp_path = cfg_path.parent / "selected_partition.json"
        chains = json.loads(sp_path.read_text(encoding="utf-8")) if sp_path.exists() else cfg["chains"]
        with np.load(npz_path, allow_pickle=False) as z:
            q = z["angle_words"].astype(np.uint8)
            w = z["W"].astype(np.float64)
            h2i = z["H2_I"].astype(np.float64)
            e = z["tree_edges"].astype(np.int64)
        v = dm.evaluate_dfthc_angle_words(
            q, w, h2i - w.sum(1), S, beta, raw_ref, brot=7, tree_edges=e, energy_upper=ref.UPPER_ENERGY
        )
        A, n_ang = q.shape
        batches_info = []
        constrained_cols = set()
        for ch in chains:
            for b_idx in range(ch["start"], ch["stop"]):
                constrained_cols.add(b_idx)
        free_batches = [b for b in range(15) if b not in constrained_cols]
        # Note: chain start batch is ALSO a root (has no incoming follower constraint), only outgoing!
        # Wait: even better, check exact transition structure of each batch k=0..14!
        print(f"\n--- {label} ({shape_rbc}, A={A}) ---")
        print(
            f"  OFFICIAL: e1={v['error_1']*1000:.6f} e2={v['error_2']*1000:.6f} "
            f"lam={v['lambda_eff']:.6f} Egap={v['E_gap']:.6f} Lambda={v['Lambda']:.4f}"
        )
        print(f"  chains: {[(c['start'], c['stop'], c['mode'], c.get('first_k')) for c in chains]}")
        print(f"  completely_free_batches (not in any chain): {free_batches}")
        nom_ccx = 0
        for k in range(15):
            prev = np.zeros((A, 5), dtype=np.uint8) if k == 0 else q[:, 5*(k-1):5*k]
            nxt = q[:, 5*k:5*(k+1)]
            st = inspect_batch_structure(prev, nxt)
            batches_info.append(dict(k=k, m=st["m"], L=st["L"], car=st["carrier_family"], ph=st["n_planted_high"]))
            # Nominal cost from #143 verified price table
            if A == 1473:
                if k == 0:
                    c_est = 278.0  # #148 B0
                elif st["m"] == 30 and st["L"] == 15:
                    c_est = 270.0
                elif st["L"] == 12 and st["m"] <= 16:
                    c_est = 176.0
                elif st["L"] == 8:
                    c_est = 132.0
                elif st["L"] == 15 and st["m"] == 22:
                    c_est = 235.0
                elif st["L"] == 15 and st["m"] == 20:
                    c_est = 225.0
                elif st["L"] == 15 and st["m"] == 18:
                    c_est = 215.0
                elif st["L"] == 15 and st["m"] == 16:
                    c_est = 203.0
                else:
                    c_est = 270.0
            elif A == 1408:
                if k == 0:
                    c_est = 273.0
                elif st["m"] == 30 and st["L"] == 15:
                    c_est = 262.0
                elif st["L"] == 12 and st["m"] <= 16:
                    c_est = 169.0
                elif st["L"] == 15 and st["m"] == 20:
                    c_est = 221.0
                else:
                    c_est = 262.0
            else:
                c_est = 270.0
            nom_ccx += c_est
        sc = compute_walk_score(shape_rbc, nom_ccx, v["lambda_eff"])
        sc_4694 = compute_walk_score(shape_rbc, nom_ccx, 46.94)
        print(f"  Batch (m, L): {[(b['k'], b['m'], b['L']) for b in batches_info]}")
        print(
            f"  Est CCX/pass = {nom_ccx:.1f} -> PROJ Score(@cur_lam={v['lambda_eff']:.4f})={sc['walk_score']:,.0f}, "
            f"(@46.94)={sc_4694['walk_score']:,.0f} (vs #148=255,449,772)"
        )
        # Also inspect stage history from results.json for this arm
        for arm in r144["arms"]:
            if f"{arm['shape']}_{arm['name']}" == label:
                stages = arm.get("stages", {})
                best_e2 = sorted(stages.items(), key=lambda kv: kv[1]["metrics"]["error_2"])[:4]
                best_max = sorted(stages.items(), key=lambda kv: max(kv[1]["metrics"]["error_1"], kv[1]["metrics"]["error_2"]))[:4]
                print("  Lowest e2 stages in #144:")
                for sk, sv in best_e2:
                    sm = sv["metrics"]
                    print(f"    {sk}: e1={sm['error_1']*1000:.3f} e2={sm['error_2']*1000:.3f} lam={sm['lambda_eff']:.4f}")
                print("  Lowest max(e1,e2) stages in #144:")
                for sk, sv in best_max:
                    sm = sv["metrics"]
                    print(f"    {sk}: e1={sm['error_1']*1000:.3f} e2={sm['error_2']*1000:.3f} lam={sm['lambda_eff']:.4f}")
        audit[label] = dict(
            shape=list(shape_rbc),
            A=A,
            official=v,
            chains=[(c["start"], c["stop"], c["mode"], c.get("first_k")) for c in chains],
            free_batches=free_batches,
            batches=batches_info,
            est_ccx=nom_ccx,
            proj_score_cur_lam=sc["walk_score"],
            proj_score_4694=sc_4694["walk_score"],
        )

    print(f"\nPeak RSS: {peak_rss_bytes()/1e6:.2f} MB")
    (OUT_DIR / "audit_nearmisses.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
