#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""
Hardened independent first-principles verifier & R36 Q=889 impact calculator.
Fixes all operational findings from adversarial review:
  - Uses independent first-principles GF(2^12) / Wronskian / GF(2^24) ground truth
    (cross-checked against #76 references).
  - Strictly rejects <= 0 or out-of-range bitmasks and header/count mismatches.
  - Exits with non-zero code (1) on ANY verification failure; never prints misleading OK.
  - Uses exact official Q=889 Toffoli weight (0.000941478 B / avg Toffoli) and excludes
    synthetic aligned166.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

os.environ["CUDA_VISIBLE_DEVICES"] = ""

FORGE_DIR = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_meta_flip_forge")
RES_DIR = FORGE_DIR / "results"
sys.path.insert(0, str(FORGE_DIR))

import build_verified_seeds as bvs

# Official scoring constant at Q=889, 0 errors, 102,400 shots: 0.000941478 B / avg Toffoli
B_PER_TOFFOLI_Q889 = 0.000941478

TARGETS: Dict[str, Tuple[int, int, int, int, int]] = {
    # target: (nx, ny, nz, baseline_R, sites_in_R36)
    "mul12": (12, 12, 12, 42, 2931),
    "wr12": (12, 12, 24, 62, 800),
    "mul24": (24, 24, 24, 99, 523),
}


def load_scheme_strict(path: Path, exp_nx: int, exp_ny: int, exp_nz: int) -> List[Tuple[int, int, int]]:
    lines = [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise ValueError(f"{path.name}: empty file")
    hdr = lines[0].split()
    if len(hdr) != 4:
        raise ValueError(f"{path.name}: malformed header '{lines[0]}'")
    nx, ny, nz, r = map(int, hdr)
    if (nx, ny, nz) != (exp_nx, exp_ny, exp_nz):
        raise ValueError(f"{path.name}: dims {(nx, ny, nz)} != {(exp_nx, exp_ny, exp_nz)}")
    if r <= 0 or len(lines) - 1 != r:
        raise ValueError(f"{path.name}: header R={r}, body lines={len(lines) - 1}")
    max_u, max_v, max_w = (1 << nx) - 1, (1 << ny) - 1, (1 << nz) - 1
    terms: List[Tuple[int, int, int]] = []
    for lineno, ln in enumerate(lines[1:], start=2):
        parts = ln.split()
        if len(parts) != 3:
            raise ValueError(f"{path.name}:{lineno}: expected 3 ints")
        u, v, w = map(int, parts)
        if u <= 0 or v <= 0 or w <= 0:
            raise ValueError(f"{path.name}:{lineno}: non-positive mask ({u}, {v}, {w})")
        if u > max_u or v > max_v or w > max_w:
            raise ValueError(f"{path.name}:{lineno}: out-of-range mask ({u}, {v}, {w})")
        terms.append((u, v, w))
    return terms


def eval_table(nx: int, ny: int, terms: List[Tuple[int, int, int]]) -> List[int]:
    tab = [0] * (nx * ny)
    for i in range(nx):
        bi = 1 << i
        for j in range(ny):
            bj = 1 << j
            acc = 0
            for u, v, w in terms:
                if (u & bi) and (v & bj):
                    acc ^= w
            tab[i * ny + j] = acc
    return tab


def main() -> int:
    gt_tables = {
        "mul12": bvs.independent_mul12_table(),
        "wr12": bvs.independent_wr12_table(),
        "mul24": bvs.independent_mul24_table(),
    }

    print("=== Hardened First-Principles Exhaustive Verification Report ===")
    any_failure = False

    for target, (nx, ny, nz, base_r, sites) in TARGETS.items():
        gt = gt_tables[target]
        cand_files = sorted(RES_DIR.glob(f"best_{target}_R*.txt")) if RES_DIR.exists() else []
        if not cand_files:
            print(f"  {target:8s} | base R={base_r:3d} | no new record yet (best={base_r})")
            continue

        target_failed = False
        best_r = base_r
        best_file = None
        verified_count = 0
        for cf in cand_files:
            try:
                cterms = load_scheme_strict(cf, nx, ny, nz)
            except Exception as exc:
                print(f"  [FAIL] {cf.name}: {exc}")
                any_failure = True
                target_failed = True
                continue
            ctab = eval_table(nx, ny, cterms)
            if ctab != gt:
                print(f"  [FAIL] {cf.name}: EXHAUSTIVE FIRST-PRINCIPLES TENSOR MISMATCH!")
                any_failure = True
                target_failed = True
                continue
            verified_count += 1
            r = len(cterms)
            if r < best_r:
                best_r = r
                best_file = cf

        if best_file is not None:
            saved = base_r - best_r
            # Single-target isolated projection (assuming full portability & before Kickmix integration)
            proj_b = saved * sites * B_PER_TOFFOLI_Q889
            status = "VERIFIED NEW RECORD" if not target_failed else "VERIFIED RECORD (with sibling failures)"
            print(
                f"  {target:8s} | {status} R={best_r:3d} (was {base_r}, -{saved} AND) "
                f"| PROJECTED isolated R36 delta: -{proj_b:.3f} B ({sites} sites) -> {305.6135 - proj_b:.3f} B | {best_file.name}"
            )
        elif target_failed:
            print(f"  {target:8s} | FAILED ({verified_count}/{len(cand_files)} valid; errors detected above)")
        else:
            print(f"  {target:8s} | base R={base_r:3d} | {verified_count} candidate(s) verified, none < {base_r}")

    if any_failure:
        print("[ERROR] One or more candidate files failed strict verification!")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
