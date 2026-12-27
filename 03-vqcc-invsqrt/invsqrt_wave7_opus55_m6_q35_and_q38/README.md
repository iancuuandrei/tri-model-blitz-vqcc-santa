# invsqrt (n_p = 10), wave 7: Q = 38 scale-bit fold on the certified Q39, and an exact m = 6 / Q = 35 ledger (Opus 5.5)

Status 2026-12-26. **No new circuit was certified, and nothing was uploaded.** The certified clean-source best is
still the Q39 champion at 62,965.17 (`../invsqrt_astra_q35_clean/best/output/invsqrt.kmb`).

- **Stage 1 (Q = 38 fold): not doable as a netlist change.** I measured every way to take the k3 flag off its wire on
  the champion. None of them restores x for the 63 inputs with k3 = 1 at an affordable price. The break-even is 42.5
  Toffoli-equivalents. A Q38 V155 needs a generator redesign, not a fold patch. The evidence is in §1.
- **Stage 2 (m = 6, Q = 35): exact analysis done, no build.** The divisor does save one wire. The field stays at 24
  wires, so MAIN = 6 + 3 + 24 + 2 = 35 holds, but only with a k fold and an HO that holds no carry into MAIN. The
  ledger lands at **≈ 58.1–58.6k** only if record-level components exist for m = 6 (an HO at 48 pair bits, a MAIN
  head with one 11-input implicit sign, a 133-Toffoli END). None of those exists in clean form. With the components
  this project has measured, it lands at **≈ 69–71k**. So it does not robustly project below 58,500, and the
  multi-day build was not started (§2).

Everything below was measured on all 3,133,452 legal x unless a line says otherwise. The rows x < 4096 are used
where only the k3 inputs and their twins matter.

## 1. Stage 1: why the k3 fold does not take V155 to Q38

The base is the champion KMX (`stage1/champ39.kmx`, 20,853 ops, sha of the KMB `acc44a88…`). I used qhdl_bitsim
(manwithacat, Apache-2.0) as a library with my own tools in `tools/`.

**Where the width sits.** I recomputed liveness exactly (`analysis/champ39_live.npz`): 293 runs at 39, in clusters
2112–2224 (DIV1), 3487–4870, 5037–13429 (MAIN fwd + END + MAIN undo, 241 runs) and 13617–18383 (H1, DIV2 and DIV1
undo). The k flags are q23 = k0, q24 = k1, q34 = k2 and q35 = k3. They are untouched over [415, 6904) and
[7507, 20641). END (6904–7506) uses k3 about 75 times and has 15 runs at 39 of its own.

**Re-encoding.** `k_i ^= k3` (three CNOTs after NORM) maps k = 8, 9, 10 onto the patterns of k = 7, 6, 5. The
inputs that share a pattern with a k3 input are then exactly x < 4096. Every k3 input has a *twin*, an input with
the same n and the same pattern (x' = 4x, 64x, 1024x). The arithmetic of a twin pair is identical. So k3 can only
survive as a perturbation injected into the data, and it can only be recovered against a reference value. This is
true for any encoding.

**Fold candidates (`tools/relscan.py`, `careconst.py`, constancy table `analysis/champ39_const.npy`).**
- Before MAIN, exactly one data wire is a constant on all x: q29, DIV2's dividend LSB, constant 1 over ops 2505–3292,
  with its mirror at 16214–17691. Every other constant is a fresh carry-scratch wire. Folding into a carry is not
  exactly undone.
- No low-weight bit is constant on the care set. The only care-constant bits are n's low bits (q0..q9 before DIV1),
  and an LSB of n costs 2–8× the tolerance for k3 inputs (Δ(1/√n)/(1/√n) = 1/(2n) ≥ 2^-23).
- In H1 and at MAIN's input there is no copy or affine relation on any low N bit
  (`analysis/relscan_3900_5110.txt`).

**The q29 fold (`tools/foldlab.py`, `probe_q29.py`, with k3 put back by an oracle at END so that only the fold is
tested).**
- DIV2's measured-carry tail destroys the bit for x ∈ {1, 2, 4, 8, 16, 32, 58} (ops 4061–4081,
  `logs/s1_q29_lost_rows.txt`).
- DIV2's undo is not an exact inverse for *any* perturbed input. The difference never returns to q29: it covers
  q0–q4 and q25–q28 at 16214 and 10–20 wires by 17785 (`tools/inject_profile.py`).
- The full oracle run restores x on 0 of the 63 k3 inputs (`logs/s1_q29_fold_oracle_full.txt`).

**MAIN is generic, but there is no cheap reference.** Flipping N0 = q28 at op 5100 comes back exactly on [5101, 6441]
and [8561, 13961] (`logs/s1_main_mirror_q28_q0_q11.txt`). MAIN fwd, END and MAIN undo therefore form an exact pair.
The reference that the unfold needs, N0 as a function of the other wires on the care set, has support **17–18
wires** (`logs/s1_N0_reference_support.txt`), which amounts to a lookup. Even with an ideal fold, k3 at END entry has
support **14** (2,833 patterns, `logs/s1_k3_END_support_care4096.txt`). With a record-style care set (x < 256) the
support is still **11**. Recovering k3 four times (END in and out, MAIN-undo end, plus the H1/DIV-undo region) costs
far more than 42.5.

**Keeping k3 on its wire does not help either.** At cap 38 with k3 present, the generator's MAIN alone costs +197
(pebble-LP lane), and its H1 and END fail outright.

**What a Q38 V155 would need.** One of these, each a generator-level change:
1. A DIV2 that processes its dividend LSB exactly (the record keeps position 0 in every row), together with an END
   recovery on a tiny, structured care set.
2. An H1 that frees c0 before MAIN.
3. A MAIN head with a 24-wire field.

A cheap local observation also came out of this. In DIV1's 7-carry rows (for example ops 2112–2118) the top carry
lives on a fresh ancilla only to compute `q2 ^= q1 OR q37`. `CX q1 q2; CX q37 q2; CCX q1 q37 q2` does the same with
one Toffoli and no ancilla. This removes those runs' 39th wire at zero cost, but it does not touch the MAIN cluster.

## 2. Stage 2: the m = 6 architecture, exact numbers

Model: `stage2/m6.py`, own code. Q = isqrt(n >> 8) ∈ [64, 127], so 6 variable bits v; d = 2Q + 1 ∈ [129, 255];
centre c = 8d; δ = n − 64d²; √n = c(1 + u); and N = 2^27/(1 + u), so that Y = 2^6·N/d ≈ 2^36/√n.

### 2.1 Bounds (`stage2/analysis/bounds.txt`)

| quantity | exact range over all x |
|---|---|
| δ = n − 64 d² | [−32,576, 32,700] (16 bits signed) |
| t = √n − 8d | [−8, 7.9997] |
| u = t/(8d) | [−7.7519e-3, 7.7515e-3] = ±1/129 (max \|u\| = 2^-7.011; m = 7: 1/257) |
| ε = δ/(64d²) | [−1.5444e-2, 1.5563e-2]; **δ/(16d²) = 4ε ∈ [−6.178e-2, 6.225e-2]** |
| CR: P = −2^26 u, C = 2^27 u²/(1+u) | P 20 bits signed; **C ∈ [0, 8,128.5]** (13 bits; m = 7 record ≤ 2,040) |
| DD: P = −2^26 ε, C = 2^27((1+ε)^(-1/2) − 1 + ε/2) | P 21 bits signed; **C ∈ [0, 12,161.2]** (14 bits) |
| HO pairs worth ≥ 1, ½, ¼ N-LSB | m = 7 record 35/42/48; **m = 6 (CR or DD) 48/56/63** (+37%) |

### 2.2 MAIN head: decision-table collisions (`stage2/head_cmp.py`, ideal dividend)

The dividend is capped at 2^27 + 2^20 − 1, which moves only 15 perfect squares by −1 LSB. Without the cap those
inputs break rows 18–16 artificially. The control of row t−1 is sign(R_t) with
R_t = (N mod d·2^(t+1)) − d·2^t. The table gives the least number b of top field bits for which
sign = f(v, top b bits of R mod 2^W). "fits" means the field holds R_t whole.

m = 7 (d = 257..511; reproduces wave 6's head theorem):

| control | W = 22 | W = 23 | W = 24 |
|---|---|---|---|
| R_19, R_18 | constant | constant | constant |
| R_17, R_16, R_15 | b = 1 | b = 1 | b = 1 |
| R_14 (row 13) | NONE: 136 keys, 356 x | **NONE: 136 keys, 356 x** | fits |
| R_13 (row 12) | NONE: 390 keys, 1,038 x | fits | fits |

m = 6 (d = 129..255):

| control | W = 22 | W = 23 | W = 24 |
|---|---|---|---|
| R_20, R_19 | constant | constant | constant |
| R_18, R_17 | b = 1 | b = 1 | b = 1 |
| R_16 (row 15) | NONE: 107 keys, 275 x | b = 4 | **b = 5** |
| R_15 (row 14) | NONE: 992 keys, 2,669 x | **NONE: 267 keys, 714 x** | fits |
| R_14 (row 13) | NONE: 921 keys, 2,454 x | fits | fits |

So m = 6 also needs a **24-wire field**. The bottleneck moves up one row, to R_15 at W = 23, and is about twice as
wide. At W = 24 the head has two cheap implicit signs (v plus one bit) and one implicit sign that needs v plus five
bits. For 57 of the 64 values of v that sign is constant. For the other 7 it is a single threshold on the 5 bits
(`stage2/head_table.py`). m = 7 has three 1-bit implicit rows. **The m = 6 width ledger is MAIN = 6 + 3 + 24 + 2 =
35.** It holds only if (a) one k bit is folded, which needs the fold that §1 shows is hard, and (b) the HO frees its
carry before MAIN.

### 2.3 Rotation LP: 33 and 32 fine rotations (`stage2/lp_m6.py`, exact all-x HiGHS cutting planes)

| word | 33 rot: margin, C_rot | 32 rot: margin, C_rot |
|---|---|---|
| ideal round(2^36/√n) | 487.4M, 222.00 | 353.3M, 217.16 |
| exact N, 26 exact MAIN rows | 454.1M, 222.47 | 322.0M, 217.76 |
| exact N, MAIN with 6 truncated tail rows (round carries) | 401.3M, 223.29 | 279.2M, 218.68 |
| + ±2 N-LSB HO/DIV error | 299.7M, 225.24 | 168.3M, 221.95 |
| + ±4 N-LSB (record-like HO error) | 145.0M, 230.08 | 11.5M, 239.31 |
| newgen DD configuration (its measured chosen DIVs + 20 exact / 6 tail MAIN rows) | 165M, 229.2 | – |

The brief's C_rot = 234.5 is pessimistic. With a well-rounded HO, 32 rotations work (≈ 218–222). With a record-like
HO, 33 rotations at ≈ 230 are the right choice.

### 2.4 Row counts, and continued root versus δ/d

| | CR (continued root, the record's line) | DD (direct δ/d, V155 and newgen) |
|---|---|---|
| DIV1 | ≈ 19 root rows on a register that grows (record m = 7: 17 rows, 332.5 Tof fwd+undo) → ≈ 360 | **20 rows of 7 Tof, measured 119 + 164 = 283** (newgen, all x) |
| DIV2 | P 20 bits → 20 rows ≈ 240 | **20 rows, measured 283** |
| HO | C ≤ 8,128, cube ≤ 62 LSB, 48 pairs | C ≤ 12,161, cube ≤ 156 LSB, 48 pairs |
| net | ≈ 35 Tof dearer in DIVs, slightly cheaper HO | **preferred at m = 6** |

### 2.5 The Toffoli ledger (fwd + undo)

The threshold is 35 × (Tof + C_rot + 0.25) < 58,597.44, so Tof + C_rot < 1,674.2.

| stage | clean components measured in this project | record-level, scaled to m = 6 |
|---|---|---|
| NORM + ROOT + CENTRE | 173 (newgen m = 6, verified) | 173 |
| DIV1 + DIV2 (DD) | 566 (newgen, verified) | 566 |
| HO (48 pairs + cube, carry freed before MAIN) | none exists; V155-style ≈ 270–350 and it holds c0, which forces Q36 | 143.6 × 48/35 ≈ 197 |
| MAIN (26 rows, 2 carries, head as in §2.2) | kit: 16 × (7 + 11) + tail ≈ 68 + head ≈ 110–130 ≈ 466–486 | 407.65 × 7/8 plus head penalty ≈ 360–375 |
| END (router, rotations, k-fold recovery) | astra Q36 level ≈ 230 (its Q35 END was 761) | 133 |
| k fold | astra FOLD_K ≈ 27 | inside END/NORM |
| **total Tof** | **≈ 1,730–1,800** | **≈ 1,430–1,445** |
| score at Q35 (C_rot 230) | **≈ 69–71k** | **≈ 58.1–58.6k** |

Verdict: m = 6 at Q = 35 would beat 58,597 only with record-level HO, MAIN head and END built for m = 6, and even
then only by 0–500 points. With the components we have, it is about 10k worse than the Q39 champion. I did not
build it.

## 3. Reproduce

Use the native Windows venv `D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe`.
qhdl_bitsim is found through `QHDL_SCRIPTS`, which defaults to the manwithacat-tools scripts folder.

- Stage 1: `tools/run_const.py stage1/champ39.kmx analysis/champ39_const.npy`, then `tools/probe_q29.py`,
  `tools/lost_rows.py`, `tools/mirror_all.py stage1/champ39.kmx 5100 28,0,11 10`, `tools/care_support.py`,
  `tools/gend_support.py`, `tools/gend_support256.py` and `tools/careconst.py`. Outputs are in `logs/` and `analysis/`.
- Stage 2: from `stage2/`, run `m6.py bounds`, `m6.py pairs`, `head_cmp.py 6 cap`, `head_cmp.py 7 cap`,
  `head_table.py`, and `lp_m6.py ideal | main26 | mainT 0 | noisyN 2 | noisyN 4`. Outputs are in `stage2/analysis/`.
  The LP needs SciPy/HiGHS and takes about 2–8 minutes per run on this loaded machine.

All code is Apache-2.0 and written by this project's agents. Two files come from earlier opus55 lanes:
`stage2/ref.py` (the exact verifier reference and LP helper) from the newgen lane, and `tools/depend.py` from the
pebble-LP lane. No compiled circuit was used as a build input. The official verifier was not run, because no
candidate qualified. Kaggle uploads: 0.
