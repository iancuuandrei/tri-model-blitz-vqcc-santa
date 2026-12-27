# Wave 7 — cold-from-raw-FCIDUMP (9,127,45) brot-7 strike: status report

**Bottom line: no all-GREEN submission was produced.** I could not bring a factorization trained
only from the raw FeMoCo FCIDUMP below the 20 mHa two-body gate at 7-bit angles. The best fully
quantized own table is at **e2 ≈ 67 mHa**; the gate is 20 mHa. Stage 2 (compiler), Stage 3
(proofs, official salts) and the clean-rebuild archive were therefore not run. Nothing was uploaded.

The sections below record what was built, what was measured, and why the remaining step is hard.
All numbers are from runs in this folder (logs under `work/` and `scratch/`).

## 1. What works (cold, raw FCIDUMP only)

| Stage | Result |
|---|---|
| Reference (`src/common.py`) | `work/reference.npz` built from the SHA-checked official FCIDUMP and fixed shifts with Google's own loaders. Content identical to the wave-6 cache (max abs diff 0). |
| Continuous fit (`src/run_fs.py` + vendored Apache-2.0 trainer `src/vendor_fs/`) | Byte-identical replay of the fadeshrink lineage on this machine. All 7 checkpoint SHA-256 match the sibling `expected.json`: fresh186, fresh155 17.083, fresh139 19.271, fresh127 18.595, polished 15.343, **polished2 14.2917 mHa (9×127×48)**. It then cuts to **c45 = 14.8316 mHa (9×127×45)**. My own trainer (`src/cont.py`) stalled at 21–26 mHa; the vendored CUDA-graph L-BFGS with its Kronecker block preconditioner is far stronger. |
| SOS gap (`src/sostrain.py`, `src/run_sos.py`) | A pure-e2 basin cannot reach the gap floor with tight offsets: min over s ≥ 1 of E_gap is **4.0874** (floor 3.914898). A joint (u, w, s) refit with a gap penalty closes it for **+0.13 mHa** of e2. `work/sos45.npz`: e2 14.9662 mHa, E_gap 3.915323, pos(h1') 1.677, **λ_eff 46.929**. |
| Tree (`src/tree.py::anneal_perm`) | A binomial (log-depth) tree on an annealed orbital permutation beats my MST/SA trees: Σ a² over one-body rows is 6.3 vs 7.4, projector damage 0.0499 vs 0.0523. |
| One-body (`src/onebody2.py`, C++ `src/sa1b.cc`) | The public one-body rows sit up to 87° (median 12.6°) away from the exact h1' eigenvectors: they use 54 near-degenerate gaps below 10 mHa. Greedy word search stalls at 28.4 mHa. SA with single and same-cluster pair moves, alternated with gradient co-adaptation of the offsets W at fixed E_gap, reaches **e1 = 18.81 mHa** at E_gap 3.91520 and λ_eff 46.932 on my basin, with the two-body part still continuous. |

## 2. The wall: 7-bit two-body quantization

| Method (my basin unless noted) | Result |
|---|---|
| Nearest rounding, then weight refit | 329 → **210–224 mHa** floor, on both the sibling and my own basins |
| Annealed periodic penalty | continuous e2 rises to 84 while the rounded e2 only falls to 118 |
| STE + Adam | oscillates around 380, ends at 196 |
| GPTQ / OBQ per group (exact Gauss-Newton, weights eliminated) | quantizing **one** group costs 28.8 mHa after a full refit (model 38) |
| Exact C++ coordinate descent (`polish2b.cc`) | correct, but too slow on delocalized rows |
| GPU exact local search (`src/gls.py`, fp32 scoring, ~3 s per full evaluation) | 222 → 76 mHa in 15 iterations, then slowing |
| Progressive quantization + local search (`src/pgls.py`), cheapest first | 14.3 → 14.6 (50%) → 19.7 (83%) → 27.0 (90%) → 38.4 (95%) → 50.8 (98%). Exact rounding of the last 2% of angles sends it to **208**. GLS then returns to 67.2 after 12 iterations; Metropolis SA reaches ~67.0. |
| Progressive, most-sensitive first (GPTQ act-order analogue) | 43.8 (5%), 48.0 (10%): worse |
| Interpolation pairs (drop 16 directions per group, duplicate the 16 most sensitive) | dropping 16 per group costs too much (B = 111 continuous floor ≈ 20+) |

**Diagnosis: the public 7-bit table is a razor-sharp, coordinated discrete optimum, not a robust
basin.** Tests on the external public table (for analysis only; never a build input):

- Uniform noise of ±0.125 step: the weights-free floor goes from 19.6 to **53.5 mHa**. ±0.5 step gives 194.
- Re-rounding its relaxation changes only 34 words; refit gives 26.6, and GLS recovers 19.80.
- A ±1 step on a random 5% of its significant words (1,649 of 32,156) gives **249.5 mHa**, or 143.5 after refit. GLS does **not** recover the optimum: it reaches 46.7 mHa after 8 iterations. Metropolis SA reaches 59.95 after 10 iterations.
- The same perturbation with the **public weights held fixed**, using small-batch exact descent (K = 64 moves per evaluation), reaches 36.6 mHa after 95 iterations. But the number of words that differ from the public table **grows** from 1,649 to 4,695. The search compensates instead of reverting, and walks into a different, shallower minimum.

So single-word exact local search (greedy or Metropolis) has a tiny basin of attraction around the
coordinated optimum. The landscape is glassy. Continuous-then-round methods start ~200 mHa away from it. Siblings saw the same
wall: their best 7-bit fixed-word floor was ~24 mHa, and their full pipelines landed at 30–37 mHa.
The public table also plants LSB relations on 50 of 75 columns, which points to a much stronger (or
much longer) discrete optimizer than anything available here.

## 3. Cost model checks (official `SpinFreeData_V1`)

| shape (brot 7) | T_heur | Q | score @ 4,080 CCX/pass, λ 46.93 | @ 3,450 |
|---|---:|---:|---:|---:|
| (9,127,45) | 6,422 | 405 | 277.2M | 253.2M |
| (9,127,48) | 6,658 | 405 | 281.6M | 257.7M |
| (10,127,45) | 6,830 | 407 | 286.3M | 262.3M |
| (9,128..143,45) | 6,837–6,884 | 407–423 | 286–299M | 262–274M |

4,080 CCX/pass is what the gl11 general-path compiler produced on an unstructured raw 7-bit fixture
(`chem_astra_gl11_dontcare_fullxor/raw_check.receipt.json`). B = 127 is a sharp sweet spot. So even an
**unplanted** feasible 7-bit table would score ≈277M, well below the existing all-green 8-bit result
(354M, `chem_astra_fadeshrink_sa10_sub225m`). Below 253M needs a planted table (~3,450 CCX/pass).

## 4. Files

- `src/`: all code. Reference, continuous driver, vendored trainer with its NOTICE chain, SOS
  training, trees, GPTQ, GLS/PGLS, C++ engines (`polish2b.cc`, `sa1b.cc`, `sa2b.cc`), one-body SA
  and co-adaptation, and `scratch/launch.sh` (WMI-detached launcher).
- `work/`: reference, continuous checkpoints (`fs/`), SOS basin `sos45.npz`, trees, PGLS
  checkpoints, logs.
- `scratch/`: R&D scripts and logs, including the public-table diagnostics (analysis only).

## 5. What would be needed

1. A discrete optimizer with a much larger basin of attraction than single-word moves. Candidates:
   Babai rounding on an LLL/BKZ-reduced lattice in the stiff subspace, multi-word moves (whole rows or
   row pairs), or very long parallel-tempering runs. Test it on the public-perturbation benchmark
   above first: recovering 19.6 mHa from the 5% perturbation is a cheap pass/fail check.
2. QAT inside the continuous schedule (quantize at the over-parameterized 186×56 stage and shrink
   while discrete), so the basin grows around grid-representable directions.
3. Only after (1)/(2) pass: LSB planting for the coded loaders (needed for ≤3,450 CCX/pass).
