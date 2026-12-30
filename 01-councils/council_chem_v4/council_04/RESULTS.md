# Chemistry Scientific Council #4 — Chair Synthesis (`2026-12-28`)

## Executive Summary (`2/2` Council Seats + `GPU #101` Complete; `39` LEGO Bricks `D-CHEM-0001..0039`)

| Source | Brick | Verdict | Headline Verified Result |
|---|---|---|---|
| **Live Champion (`#100`)** | `D-CHEM-0036` | **`CERTIFIED` 3/3 WSL** | **`259,432,880.42` (`259.43M`, `3,603` CCX/pass)** — `11/127/37`, `933.0 MiB` peak WSL RSS, `0` `guarded.npz`. |
| **Council 4 · Seat 1 (`Astra`)** | `D-CHEM-0038` | `VERIFIED` (`REVISE` B1, `GO` B0/L12/R10-R9) | **`3,598` CCX/pass** (`259.24M` `PROJECTED`, `-5` CCX: `B0=280`, `B10/12/14=176`). Proved `B1 >= 267` fixed-chart, `270/266/307` generic bilinear floors, and 2-layer ancilla impossibility at `230` CCX on dense tables (`< 2^-1480`). Verified generalized prefix compilers: `A=1,346` (`217/166`), `A=1,219` (`209/158`). |
| **Council 4 · Seat 2 (`Fable 5.2`)** | `D-CHEM-0039` | `VERIFIED` (`NO-GO` Λ, `NO-GO` D26, `NO-GO` naive `<200M`) | **Universal exact proof:** `Λ > 281.523686`, **`λ_eff > 46.786180`** (`#100` is only `0.34%` above floor!). **Closed `28/63/24 + D-CHEM-0026×15`** (`54.3%` bits removed, dominated by `m=20`, needs `230–760 mHa²` vs `84 mHa²`). Exhaustive `26,090`-shape scan leaves ONLY `B=95` (`15/95/29` → `~254.7M` projected) unmeasured on the current recipe. |
| **RTX 5050 Strike (`#101`)** | `D-CHEM-0037` | `VERIFIED` (`R10` first cold pass; `R9` SHL closed) | `10/127/43` passed 7-bit cold-FCIDUMP (`18.580 mHa`, `54.8 mHa²` headroom), `R10_L3fit` = `3,628` CCX = `264.13M` (`~261.8M` with `#100` compilers). `9/127/48` stalled at `e_c = 12.759 mHa` (`212k`), 64-wave probe `24.48 mHa` (gated off `SHL1280`). |

## Permanently Closed Dead Ends (Zero Colab Credits Wasted!)
- **`Λ` / `λ_eff` reduction:** Mathematically impossible below `281.5237` / `46.7862` under `verify.py`'s fixed `(S, β₁)` (`0.88M` total theoretical ceiling, `0.13–0.30M` practical polish).
- **`28/63/24 + D-CHEM-0026×15`:** Dominated at equal CCX (`201/480` bits kept vs `m=20`'s `330/480`); `28/63/24` with `#100`-style followers ties `#100` (`259.8–261.2M`).
- **Dense-table bilinear / 2-layer leaders `< 230` CCX:** Blocked by counting + `82`-ancilla bound (`< 2^-1480`).
- **Longer single-seed `V8` SHL1280 on `11/127/37` / `10/127/43` / `9/127/48`:** Flat frontier `252–266M`; `227k → 500k` on A100/H100 only yields `0.5–2.5M`!
- **`J >= 6`, `brot = 6 / 8`, `B <= 47`, `B >= 143`:** All closed by exact `SpinFreeData_V1` + chemistry bounds.

## The ONLY Two Genuine Scientific Doors Left (`< 243.73M` and `< 200M`)

1. **DOOR A — Crack the `130–175 mHa²` SHL Quantization-Tax Deficit (`9/127/45` `< 243M` Existence Proof!):**
   - Public `9/127/45` (`243.73M`, `3,210` CCX) spends `<= 195 mHa²` on quantization + loader structure *combined* (from continuous `14.31 mHa`), while our clean-room SHL recipe has a *better* continuous `9/127/48` (`12.76 mHa`) yet pays `282–307 mHa²` for the lock alone!
   - **Research question:** What *non-SHL* quantization algorithm (e.g., joint discrete QAT/STE/annealed soft-rounding, coupled `(U, W)` alternating discrete optimization, or block-wise lattice/coordinate quantization on `9/127/48` / `9/127/45`!) cuts the `1,143`-row quantization tax in half from `~294 → <= 150 mHa²`? If solved, our ALREADY-VERIFIED `#100` + `D-CHEM-0038` compilers (`B1 = 240`, `m=20 = 209`, `L=12 = 158` at `A = 1,219`!) immediately project **`< 243M` (`~241–244M`) 100% cold-FCIDUMP**!

2. **DOOR B — Don't-Care / Incompletely-Specified `GF(2)` Low-Rank Matrix-Completion Compiler (`< 200M` Entry Gate!):**
   - Fable 5.2 proved that on FeMoCo, **`54%` of all angle bits are soft / don't-cares (`*`)** (`21%` of words irrelevant; median row needs `>= 4` bits on only `26/75` words), costing only `10%` extra distortion! Uniform column-wise followers fail because the soft words sit at *different* `(row, angle)` coordinates!
   - **Zero-GPU CPU entry test:** Take `#100`'s real stiffness-derived per-bit don't-care mask (`~45–54%` `*` bits, verified `e₁, e₂ <= 19.8 mHa` for ANY completion of the `*` bits!) and test whether **`GF(2)` low-rank / bilinear / `M=16` / `M=32` matrix-completion** can fill the `*` bits so **ONE real leader compiles at `<= 170` CCX** (vs `270` CCX — a **`-100` CCX/loader = `-1,500` CCX/pass = `-57M` → `~202M`** paradigm shift!)!

3. **Optional Low-Risk Local Incremental Side-Bet (`B = 95`, `15/95/29`):** Only unmeasured shape cell (`T_nl = 5,751`, projected **`254.7M`**, range `251.8–260.0M`) — beats `#100` by `~4.7M` on RTX 5050 without touching Colab, but does NOT reach `243.73M` alone.
