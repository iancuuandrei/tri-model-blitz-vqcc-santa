# SPDX-License-Identifier: Apache-2.0
"""Inspect #135 locking trajectories, topology selections, and #144/#111 reference bases."""
import json
import pathlib
import numpy as np

R135 = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_135_rtx5050_v9lock_sin2_24x63_sub244m")
R144 = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v10_144_rtx5050_bank98_on_15m96_17m20_12x111")
R111 = pathlib.Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v9_111_gpu_15x95_deepfollowers_and_24x63")

ev = [json.loads(line) for line in (R135 / "runs" / "events.jsonl").read_text().splitlines() if line.strip()]
by_tag = {}
for e in ev:
    by_tag.setdefault(e.get("tag", "?"), []).append(e)

print("All tags in #135 events.jsonl:", sorted(by_tag.keys()))

for tag in ["24_63_24", "26_63_20", "24_63_22", "D24_k2"]:
    print(f"\n================ {tag} ================")
    for r in by_tag.get(tag, []):
        k = r["kind"]
        if k == "topology":
            print(f"TOPOLOGY best={r.get('best')} splits={r.get('splits')}")
            for kk, vv in r.get("prices", {}).items():
                print(f"   {kk:14s}: start={np.round(vv['start'], 6).tolist()} end={np.round(vv['end'], 6).tolist()} cost={vv['cost']:.6f} sweeps={vv.get('sweeps')}")
        elif k == "input":
            print(f"INPUT: e2={r['e2']:.4f} raw={r['raw']:.4f} e2^2={r['e2']**2:.2f} E_gap={r['E_gap']:.6f} lam_eff={r['lambda_eff']:.5f}")
        elif k == "lock":
            j = r["j"]
            locked = r["locked"]
            print(f"  j={j:3d} locked={locked:6d} e2={r['e2']:7.4f} raw={r['raw']:7.4f} e2^2={r['e2']**2:7.2f} lam_eff={r['lambda_eff']:.5f} it={r['it']:5d} lm={r['lm']:3d} elap={r['elapsed']:6.1f}s")
        elif k in ("before", "grid", "grid_final", "one"):
            print(f"  {k}: { {kk: vv for kk, vv in r.items() if kk not in ('time','pid','rss_peak','allocated','reserved','max_reserved','max_allocated','kind','tag')} }")

# Also check grid / repair events for 24_63_24, 26_63_20, 24_63_22
for tag in sorted(by_tag.keys()):
    if any(tag.startswith(p) for p in ("24_63_24", "26_63_20", "24_63_22")) and tag not in ("24_63_24", "26_63_20", "24_63_22"):
        kinds = [r["kind"] for r in by_tag[tag]]
        if any(k in ("before", "grid", "grid_final") for k in kinds):
            print(f"\n--- subtag {tag} ---")
            for r in by_tag[tag]:
                if r["kind"] in ("before", "grid", "grid_final"):
                    print(f"  {r['kind']} j={r.get('j')} e2={r.get('e2'):.4f} raw={r.get('raw'):.4f} moves={r.get('moves')}")

print("\n=== #144 bases.json ===")
b144 = json.loads((R144 / "bases.json").read_text())
for k, v in b144.items():
    if isinstance(v, dict):
        print(f"  {k}: keys={list(v.keys())[:10]}")
        if "source" in v or "path" in v or "e2_mHa" in v:
            print("    ", {kk: vv for kk, vv in v.items() if kk in ("source", "path", "selected", "e1_mHa", "e2_mHa", "sha256", "shape")})
    elif isinstance(v, list):
        print(f"  {k}: list len={len(v)}")
        for item in v[:6]:
            if isinstance(item, dict):
                print("    ", {kk: vv for kk, vv in item.items() if kk in ("name", "shape", "source", "path", "e1_mHa", "e2_mHa", "selected", "exported", "table")})

print("\n=== #111 checkpoints ===")
if (R111 / "checkpoints").exists():
    for f in sorted((R111 / "checkpoints").glob("*")):
        print(" ", f.name, f.stat().st_size)
if (R135 / "inputs").exists():
    print("\n=== #135 inputs ===")
    for f in sorted((R135 / "inputs").glob("*")):
        print(" ", f.name, f.stat().st_size)
