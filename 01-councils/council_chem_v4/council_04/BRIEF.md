# Chemistry Scientific Council #4 — BRIEF (`2026-12-28`, Post-`#100` `259.43M` Official 3/3 Certified!)

## Live Certified Baseline & Active GPU Context
- **LIVE 3/3 OFFICIAL WSL CHAMPION (`#100`, `D-CHEM-0036`):** **`259,432,880.42` (`259.43M`)**, **`3,603` CCX/pass**, `11/127/37`, `Q = 405`, `T_nl = 6,439`, `T_walk = 13,645`, `λ_eff = 46.945769`, `e₁ = 19.9610 / e₂ = 19.9966 mHa`, `100%` cold-FCIDUMP (`0` `guarded.npz`, `0` `WSP`).
  - Loader table: `B0 = 281`, `B1,B2,B3,B6,B9,B11,B13 = 270`, `B4,B5,B7,B8 (m=20) = 225` (`follow100.py balanced_555`), `B10 = 178`, `B12,B14 (L=12) = 177` (`follow100.py priority_66 + flip7`: `8` low + `79` high + `90` writes!).
- **ACTIVE GPU STRIKE (`#101`, DO NOT USE GPU!):** Testing `10/127/43` (`H16 = 85`, `~255M`) and `9/127/48` (`H16 = 77`, `~248M`) on RTX 5050 via `γ=0 + refined tree + SHL1280 + relax98`.
- **THE STRATEGIC GAP:** Even if `#101` hits `~248M` on `9/127/48`, Public SOTA (`guarded.npz`) is `243.73M` and `#1` LB is estimated at `~175–195M`. Council #4 targets the **ONLY remaining uncracked structural walls** capable of unlocking **`< 235M → < 200M`**.

## Mandatory Hardware, Integrity & Schema Protocol
1. **CPU-ONLY (`0` GPU, `0` WSL, `0` `.kmb` builds, `0` Kaggle uploads!):** Always run heavy Python scripts via `python -I -B ..\guard.py check.py` (uses `limit.py` Mutex, 1 CPU core, `< 880 MB` RSS, `CUDA_VISIBLE_DEVICES=-1`).
2. **CLEAN-ROOM APACHE-2.0 ONLY:** ZERO `guarded.npz`, ZERO `WSP`. Include `# SPDX-License-Identifier: Apache-2.0` headers.
3. **100% QUANTUM-VALID CIRCUITS ONLY:** Every `HMR` must be standard Gidney X-basis measurement-based uncomputation (50/50 independent of address `a`); NEVER use Z-basis measurement of any function of `a`!
4. **STRICT LABELING:** Separate `CERTIFIED` (official 3/3 WSL), `VERIFIED` (exact unmodified `dfthc_math` / explicit gate-level bidirectional replay with mutations rejected), and `PROJECTED` (conditional score before full certification).
5. **DELIVERABLES PER SEAT (strictly inside your seat folder):** `REPORT.md`, `check.py`, `receipt.json`, `discovery.json` (validated against `D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\chem_v4_council\DISCOVERY_ARCHIVE\SCHEMA.json` SHA `d6535ed06ebc822938a92122c7aa9f9b9497d32f3acbba012529545144f8bcc6`).
   - Seat 1 Discovery ID: `D-CHEM-0038` (reserving `D-CHEM-0037` for live GPU `#101`).
   - Seat 2 Discovery ID: `D-CHEM-0039`.

## Environment Preamble (Required Before Running `guard.py`)
```powershell
$env:CUDA_VISIBLE_DEVICES = "-1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:NUMEXPR_NUM_THREADS = "1"
```
