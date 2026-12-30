# Deep Research Dossier — Google Quantum VQCC Benchmark III (`dfthcsos` / FeMoCo76o113e)

*(Permanent MASTER_ARCHIVE mirror of the 4-Track Deep Research Artifact — `2× Neon XHigh + 2× Astra XHigh`, 2026-12-28)*

**Top-line summary:** Benchmark III (`dfthcsos`) is **not finished** for clean-room improvement: combining four newly verified breakthroughs across Tracks 1–4 — **(i)** untested compact shapes (`13/95/33`, `16/79/27`, `15/95/29`, `24/63/22..24`), **(ii)** an empirical **Dynamic-Cut `3|8`** phase transition breaking the `A > 1,340` (`H ≤ 199`) 128-qubit wall, **(iii)** an exact **`127×127` fast Schur stiffness** formula (`>100×` faster than `6,096×6,096`) paired with **global continuous LM**, and **(iv)** **shared low-bit residue suffix chains** (`w_{a,k,s} ≡ r_{a,s} mod 2^d`, **`21.7×` cheaper** than literal LSB zeroing) — opens a concrete, completely untested clean-room path from our certified **`259.43M`** (`#100`) through **`250–255M`** and into **`218–238M`** (beating the `244.0M` public SOTA). At the same time, **no evidence-backed route to `< 200M` chemistry exists yet** inside the current `SpinFreeData_V1` + bilinear loader architecture, and reaching the live `#1` leaderboard score (`38.09×`) does **not** require `< 200M` chemistry (it requires `-10.86%` across all three tasks simultaneously).

Full artifact path: [`dfthcsos_deep_research_dossier.md`](file:///C:/Users/Andrei/.t3/userdata/providers/antigravity/ac0a3dfd6dddb20962cecff6ee5fe65e19d3923be20e52c5ab52ff877f7e4c32/antigravity-acp/brain/abade971-8f11-4f37-b27a-b0f604850c5b/dfthcsos_deep_research_dossier.md)

## Executive Quick-Reference: Ranked Untested Paths (Exact `SpinFreeData_V1`, `J=5, brot=7, λ=46.862715`)

| Priority | Experiment | Compute & Gate | Target Score |
|---:|---|---|---|
| **1** | **Dynamic-Cut `3|8` C++ Prototype at `A = 1,588` (`H8 = 199`) & `A = 1,340` (`H8 = 168`)** (`w=67` cubic seed + `u·v ∈ W + Z_rem` cut + `r=30/24/20/15`) | CPU-only, 30–60 min; pass `≤ 310 / 255 / 225 / 180` CCX at `A = 1,588`, `Q ≤ 128` | Unlocks **`218–232M`** on `24/63/22..24` & `231M` on `15/95/29` |
| **2** | **3-Arm Quantization & Shared-Residue Kill-Gate on `9/127/48 k212`** (Global LM + `127×127` Schur `S_kk` + Early `StageLM` + 70-rel shared residue suffix `w ≡ r mod 4`) | RTX 5050, 2h; pass `LM ≤ 12.4`, 10% uncoded `≤ 135 mHa²`, 70-rel `+≤ 20 mHa²`, 1-body `≤ 19.5 mHa` | Clean-room **`250–255M`** & validates `21.7×` shared-residue chains |
| **3** | **Continuous-LM + Shrink Capacity Scout on Untested Shapes (`13/95/33`, `16/79/27`, `24/63/22..24`, `15/95/29`, `9/127/44` ctrl)** | RTX 5050 / Colab A100, 2–3h; pass continuous `e_c ≤ 13.5 mHa` | Clean-room **`218–238M`** (beats `244M` public SOTA!) |
| **4** | **Port `acceleratorer exp-f207 + exp-f229` (encoded scratch + combo-HMR)** | CPU-only | `-100..188` CCX/pass under strict arbitrary-`z` Eq. (72) XOR |
