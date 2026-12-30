#!/usr/bin/env python3
"""Generate unified patch, exact control vs neon58_skip comparison metrics, and results.json."""
import difflib
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CTRL = ROOT.parent / "chair" / "fusion36"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

import audit_cost


def make_patch():
    patch_parts = []
    for rel in ["front.py", "vendor/invsqrt_fc_narrow.py"]:
        a_lines = (CTRL / rel).read_text(encoding="ascii").splitlines(keepends=True)
        b_lines = (ROOT / rel).read_text(encoding="ascii").splitlines(keepends=True)
        diff = list(difflib.unified_diff(
            a_lines, b_lines,
            fromfile=f"a/{rel}", tofile=f"b/{rel}",
        ))
        patch_parts.extend(diff)
    patch_text = "".join(patch_parts)
    (ROOT / "skip_carry_fusion36.patch").write_text(patch_text, encoding="ascii", newline="\n")
    print(f"Wrote skip_carry_fusion36.patch ({len(patch_parts)} lines)")


def compare_control_vs_new():
    ctrl_kmx = CTRL / "output" / "invsqrt.kmx"
    new_kmx = ROOT / "output" / "invsqrt.kmx"
    ctrl_kmb = CTRL / "output" / "invsqrt.kmb"
    new_kmb = ROOT / "output" / "invsqrt.kmb"

    ctrl_audit = audit_cost.count(ctrl_kmx)
    new_audit = audit_cost.count(new_kmx)
    ctrl_stages = json.loads((CTRL / "output" / "stages.json").read_text())
    new_stages = json.loads((ROOT / "output" / "stages.json").read_text())
    ctrl_build = json.loads((CTRL / "output" / "build.json").read_text())
    new_build = json.loads((ROOT / "output" / "build.json").read_text())

    print("=== CONTROL (fusion36) vs NEON58_SKIP ===")
    print(f"  Q:               {ctrl_build['Q']} -> {new_build['Q']}")
    print(f"  Expected Tof:    {ctrl_audit['expected']:.4f} -> {new_audit['expected']:.4f} ({new_audit['expected']-ctrl_audit['expected']:+.4f})")
    print(f"  Static products: {ctrl_audit['static']} -> {new_audit['static']} ({new_audit['static']-ctrl_audit['static']:+d})")
    print(f"  Measurements:    {ctrl_audit['measurements']} -> {new_audit['measurements']} ({new_audit['measurements']-ctrl_audit['measurements']:+d})")
    print(f"  Operations:      {ctrl_build['operations']} -> {new_build['operations']} ({new_build['operations']-ctrl_build['operations']:+d})")
    print(f"  KMB bytes:       {ctrl_kmb.stat().st_size} -> {new_kmb.stat().st_size} ({new_kmb.stat().st_size-ctrl_kmb.stat().st_size:+d})")
    print(f"  Score Q*C:       {ctrl_stages['expected_score']:.6f} -> {new_stages['expected_score']:.6f} ({new_stages['expected_score']-ctrl_stages['expected_score']:+.6f})")
    print(f"  By kind ctrl:    {ctrl_audit['products_by_kind']}")
    print(f"  By kind new:     {new_audit['products_by_kind']}")
    print(f"  By prob ctrl:    {ctrl_audit['products_by_probability']}")
    print(f"  By prob new:     {new_audit['products_by_probability']}")
    print(f"  Affine rewrites: {len(ctrl_build['affine_rewrites'])} -> {len(new_build['affine_rewrites'])}")

    return {
        "control": {
            "Q": ctrl_build["Q"],
            "expected_toffolis": ctrl_audit["expected"],
            "static_products": ctrl_audit["static"],
            "measurements": ctrl_audit["measurements"],
            "operations": ctrl_build["operations"],
            "kmb_bytes": ctrl_kmb.stat().st_size,
            "kmb_sha256": hashlib.sha256(ctrl_kmb.read_bytes()).hexdigest(),
            "kmx_sha256": hashlib.sha256(ctrl_kmx.read_bytes()).hexdigest(),
            "rotation_equivalents": ctrl_stages["rotation_equivalents"],
            "direct_t": ctrl_stages["direct_t"],
            "expected_score": ctrl_stages["expected_score"],
            "products_by_kind": ctrl_audit["products_by_kind"],
            "products_by_probability": ctrl_audit["products_by_probability"],
            "affine_rewrites": len(ctrl_build["affine_rewrites"]),
            "stages": ctrl_stages["stages"],
        },
        "neon58_skip": {
            "Q": new_build["Q"],
            "expected_toffolis": new_audit["expected"],
            "static_products": new_audit["static"],
            "measurements": new_audit["measurements"],
            "operations": new_build["operations"],
            "kmb_bytes": new_kmb.stat().st_size,
            "kmb_sha256": hashlib.sha256(new_kmb.read_bytes()).hexdigest(),
            "kmx_sha256": hashlib.sha256(new_kmx.read_bytes()).hexdigest(),
            "rotation_equivalents": new_stages["rotation_equivalents"],
            "direct_t": new_stages["direct_t"],
            "expected_score": new_stages["expected_score"],
            "products_by_kind": new_audit["products_by_kind"],
            "products_by_probability": new_audit["products_by_probability"],
            "affine_rewrites": len(new_build["affine_rewrites"]),
            "stages": new_stages["stages"],
        },
        "delta": {
            "Q": new_build["Q"] - ctrl_build["Q"],
            "expected_toffolis": new_audit["expected"] - ctrl_audit["expected"],
            "static_products": new_audit["static"] - ctrl_audit["static"],
            "measurements": new_audit["measurements"] - ctrl_audit["measurements"],
            "operations": new_build["operations"] - ctrl_build["operations"],
            "kmb_bytes": new_kmb.stat().st_size - ctrl_kmb.stat().st_size,
            "expected_score": new_stages["expected_score"] - ctrl_stages["expected_score"],
        },
    }


if __name__ == "__main__":
    make_patch()
    cmp_data = compare_control_vs_new()
    (ROOT / "comparison_tmp.json").write_text(json.dumps(cmp_data, indent=2) + "\n")
