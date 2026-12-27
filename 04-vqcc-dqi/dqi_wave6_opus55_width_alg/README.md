# DQI wave 6: width and stage-algorithm study (Opus 5.5)

**Result: no certified improvement.** The 310.896B circuit stays the best clean-source DQI decoder in this folder's scope. Nothing was uploaded and no official verifier run was needed, because no candidate beat 310.896B.

This folder contains measurements, proofs and reusable native tools. In summary:

- **Direction A (Q < 889) is blocked inside this architecture.** The 889 peak is saturated across every arithmetic stage. 83,708 Toffolis (25%) run at live = 889, in 1,347 separate runs. 723 of those runs have full affine rank, so no CNOT-only compression can free a wire there. The 889th wire in the middle stages is the gauge flag, and a counting argument shows it is required.
- **Your break-even rule is too optimistic.** Getting below 304.332B on width alone needs k ≥ 10 qubits at ΔT ≤ +425 T. A cost of 600·k T is not enough. See the frontier table below.
- **Direction B: the +19,745 T return premium is structural.** Each premium comes from erasing a *quotient*. Erasing a dividend costs a free bilinear phase; erasing a quotient needs an inverse. Measurement-based uncomputation (MBU) cannot move that cost. The Chien scan sits at the degree floor of 11 T per position; an additive FFT only speeds up the CNOT evaluations, which are already free.
- **New native tooling.** A bit-parallel kmb simulator reproduces the official default-salt draw of the 310.896B circuit exactly: 102,400 shots, 0 value errors and 0 phase errors, mean T 330,220.94 against the official 330,220.97. It also includes a reset-model profiler, a semantic profiler, an affine-rank tool, a fire census and a dumper. All run natively on Windows with no WSL memory use.

All numbers below are measured on `dqi_neon_elliptic_sub300b/v1_certified_310.896b/dqi_wave3_v1_q889.kmb` (sha `2ce1b507…`, 66,961,995 ops, static T 330,936) unless stated. The same profile was run on the 311.579B wave2 circuit (`8f4c8028…`).

## 1. Exact live-qubit timeline (Direction A)

Interval model: identical to `qhdl_lifetime_allocator` (unconditional R/HMR end a lifetime; registers always live). The tool is `tools/kmb_width_profile.exe`, which runs in 3 seconds on 67M ops.

| live > K | ops | Toffolis | share of T | runs reaching K+1 |
|---:|---:|---:|---:|---:|
| 864 | 39,561,778 | 317,492 | 95.9% | 106 |
| 870 | 30,277,637 | 251,037 | 75.9% | 565 |
| 875 | 20,221,673 | 180,200 | 54.5% | 649 |
| 880 | 15,018,728 | 148,960 | 45.0% | 1,117 |
| 885 | 11,944,808 | 139,748 | 42.2% | 1,481 |
| 887 | 11,396,809 | 128,265 | 38.8% | 1,653 |
| 888 | 8,098,685 | 83,708 | 25.3% | 1,347 |

The wave2 311.579B circuit has the same shape: 82,788 Toffolis at 889 in 1,346 runs, and 180,992 above 875.

### By stage

Columns: maximum live count, Toffolis with live above each threshold, and runs at 889.

| stage | max | >875 | >880 | >887 | at 889 | runs@889 |
|---|---:|---:|---:|---:|---:|---:|
| extract | 889 | 13,840 | 12,470 | 9,865 | 4,080 | 128 |
| terminal | 889 | 657 | 284 | 4 | 2 | 2 |
| synthesis | 889 | **27,720 (100%)** | 27,720 | 27,720 | 27,720 | 33 |
| converter | 889 | 23,700 | 22,360 | 19,564 | 19,212 | 293 |
| chien | **875** | 0 | 0 | 0 | 0 | 0 |
| converter_return | 889 | 40,881 | 25,773 | 20,947 | 20,472 | 357 |
| synthesis_return | 889 | 11,022 | 9,736 | 7,627 | 6,619 | 329 |
| terminal_return | 889 | 1,711 | 1,043 | 666 | 175 | 23 |
| extract_return | 889 | 60,669 | 49,574 | 41,872 | 5,428 | 182 |

### What occupies the 49 private wires

At peak there are 49 private wires: 840 + 24 + 1 + 24 = 889.

- **24-bit projective carry, q840–q863.** It is allocated in `geometry`, live from extract to extract_return, and never reset in between. Its low half (λ, q840–q851) is a working coefficient in every middle stage.
- **Idle high half.** The high half (q852–q863, "the unscaled other coordinate" of `gauge_prefix`) has **zero references** in terminal, synthesis, converter, chien, converter_return and synthesis_return. Its only touches are the 12 CSWAPs of the gauge return in terminal_return (ops 54,328,319–330, controlled by q874, which is then HMR'd). It is 12 bits of pure storage across about 30M ops.
- **Gauge flag** `[c_low = 0]`, live from the gauge to the gauge return.
- **24 temps.** Their lifetimes run 7 to 75 ops; they are rolling workspace for kernels.

Every stage boundary holds exactly 864 live bits (840 + carry), plus the flag where it is live. All 20 boundary snapshots have **full affine rank** over 2,048 official shots, so there is no linear redundancy (`tools/rank_analysis.py`).

### Semantic liveness (sampled, not proven)

Method: `kmbsim zero` over 2,048 official shots, then `kmb_semantic_profile.exe`. Under this model, live = 889 only in extract (2,504 T) and extract_return (2,428 T). All middle stages reach at most 888.

The missing wire is the gauge flag (q874), which was 0 in every sampled shot. It is **not** removable. It equals 1 whenever c_low = 0, with probability about 2⁻¹² per shot. On 82,944 official default-draw shots I measured **25 shots with the flag set** (rate 3.0×10⁻⁴), which projects to about 31 value errors per draw if the flag were dropped. The 2,048-shot sample simply missed it.

**Counting proof that the flag is required.** The end node needs a nonzero K-scalar λ: `deferred_scale(S66, λ)` and the K-chain at 0 use λ as their projective scale. The carry ranges over L* = GF(2²⁴)*, which has 2²⁴ − 1 = 4095·4097 elements. The flag-free target set {(λ ∈ K*, other ∈ K)} has only 4095·4096 elements. No injective flag-free gauge exists, and any linear choice of λ vanishes on a 12-dimensional subspace, giving failures at rate 1/4096. Both λ = N(c), which is 4097-to-1, and λ = c_low ⊕ f(c_high) also fail.

### Affine rank at all 1,347 runs at 889

Each run start was snapshotted over 2,048 shots (`tools/snap_rank.exe`).

- **723 runs have full rank** (deficit 0): every synthesis run, 100 of 293 in converter, 181 of 357 in converter_return, 231 of 329 in synthesis_return, 64 in extract and 109 in extract_return. CNOT re-synthesis cannot free a wire at any of these points.
- 624 runs show a linear deficit of 9 to 24 wires. Temps there hold affine copies, but these runs are not binding.

Reaching Q = 888 therefore needs all three of the following, and the first is impossible under the K*-scale end-node interface:

1. Removing the gauge flag.
2. Running about 545 middle-stage full-rank kernel instances with 23 temps.
3. Narrowing the extract and extract_return full-rank runs.

**Free but useless observation.** In the forward extract, the previous tail flag `E` is idle from its CSWAP until the next node's HMR (`confluent_ext.prefix`). Moving that HMR earlier is a zero-T width cut for nodes 10–16. It cannot change Q while the middle stages hold 889.

### Break-even frontier

This uses the exact score Q²·T·R with R = 1.1912604648 and T₀ = 330,220.968.

| Q | k | ΔT for the same score | ΔT to beat 304.332B | ΔT to beat 300B |
|---:|---:|---:|---:|---:|
| 888 | 1 | +744 | −6,243 | −10,855 |
| 885 | 4 | +2,992 | −4,043 | −8,686 |
| 881 | 8 | +6,024 | −1,075 | −5,760 |
| 879 | 10 | +7,556 | **+425** | −4,282 |
| 877 | 12 | +9,099 | +1,935 | −2,793 |
| 875 | 14 | +10,652 | +3,455 | −1,295 |
| 873 | 16 | +12,215 | +4,986 | +214 |
| 869 | 20 | +15,375 | +8,079 | +3,263 |

The rule to apply is ΔT < about 745·k − 6,970, not 600·k. In practice k ≥ 10 is needed even at near-zero T cost.

To put that in context: in the 900-qubit ablation, 11 *extra* qubits bought only 1,539 T. That is about 140 T per qubit at the margin, against the 745 T per qubit that a width cut must undercut.

## 2. Return asymmetry, converter and Chien (Direction B)

Per-stage mean T from the native full official default draw:

| stage | forward | return | premium |
|---|---:|---:|---:|
| extract | 56,407 | 61,485.19 | +5,078 |
| terminal | 6,546 | 7,650.88 | +1,105 |
| synthesis | 27,720 | 36,165.91 | +8,446 |
| converter | 42,456 | 47,572.14 | +5,116 |
| **total** | | | **+19,745** |

### Why the premium exists

A forward step that divides works like this. It computes q = d·n⁻¹, then erases the dividend d by HMR. The phase debt (−1)^{m·d} = (−1)^{m·(q·n)} is bilinear in live registers, so a Clifford CZ network pays it for free.

The return must instead erase the quotient q given d and n. Its debt, (−1)^{Tr(μ d/n)}, or an exact uncompute q ⊕= d·n⁻¹, needs n⁻¹ again. This is exactly the measured 239 T affine-quotient phase per extract node and the 340 T head recovery per synthesis node (33 × 256 = 8,448).

MBU cannot remove this. The value whose phase is owed, q, exists only before the HMR, and the outcome is known only after it. Paying in the forward is impossible because the return's random outcome does not exist yet. q never reappears later in the return either: the head is consumed into the node data. Keeping n⁻¹ across the scan costs 12–24 qubits per site, at 745 T per qubit.

The remaining slack against the argued family floor (one L-inverse plus one L-product per recovered head, about 9.5k in total) sits in extract_return and converter_return, roughly 10k. Every component there is already attributed to the reciprocal and phase-settlement kernels in `dqi_astra_extract_10k_sub304b/ANATOMY.md`.

### Chien

The scan is 44,217.8 T on this draw, or 10.98 T per position.

- f_j = [B(x_j) = 0] · Tr(c_j C(x_j)) has degree 13, so the phase needs at least 11 Toffoli-like gates per position (degree − 2).
- Two positions cannot share any partial AND of their zero-test forms. Let V_j = {Tr(μ B(x_j))}. If Tr(μ B(x_j)) = Tr(μ′ B(x_j′)) for all B, comparing the coefficients of B₀ and B₁ forces μ = μ′ and μx_j = μx_j′, so μ = 0. Hence V_j ∩ V_j′ = 0.
- An additive FFT or Cantor basis only changes the CNOT schedule of evaluations that are already 0-T. Batching points needs products, which cost more T.
- What remains is the classical selector. One more degree of freedom is worth an estimated 30–40 T at a 4096× classical op cost. Quadratic free phases (extra LFSR syndromes) are worth about 33–44 T. Both are below the "structural" bar.

### Converter

This circuit's converter is 90.0k T forward plus return, against the 900-qubit frontier's 81.5k. That gap is real, but the frontier's re-emitted converter has no source. The kit's documented converter (jakedamico `kit-convert.md`) is worse, at 124k.

The usual algebra is C = A·(U² + zV²) mod B, from the half-Euclid on (O, E). Any route that holds U and V for the scan needs 105 words against 70, so it is storage-dead. Pushing the product into the scan costs +12 CCZ per position, which is +48k T.

### K-multiplier (the one 1%-per-Toffoli lever)

Prior flip-graph walks for a 41-term bilinear form found nothing in 1.85×10¹² flips, and below 99 for the L-product nothing in 5.8×10¹¹ (jakedamico `brief-2-kernels.md`). The mixed (non-bilinear) model between 34 and 41 is open but unsearched at n = 12. That is the only route I found to −3.5k T per removed AND. It was not attempted here.

### Never-firing Toffolis

Across 2,048 shots (`kmbsim fire`): 546 unconditional and 104 conditional Toffolis are active but never fire, and 418 conditional ones are never active. All are tail-test zero ladders and their CSWAP lowerings in extract and terminal (and their returns), plus conditional converter_return gates. They fire only at low error weight; P(weight ≤ 23) = 1.8×10⁻³, or about 190 shots per draw. They are **not** removable.

## 3. Tools (Apache-2.0, native Windows, no WSL)

Build with `g++ -O2 -march=native -std=c++20`.

| file | purpose |
|---|---|
| `tools/kmbsim.cpp` | 256-shot bit-parallel simulator with these modes. `verify`: value and phase errors, mean T, per-stage T. `zero`: zero-after bits per reference. `snap`: full wire state at chosen ops. `fire`: per-Toffoli firing census. About 3.8 s per batch of 256 shots, about 22 min per 51,200 shots per process. |
| `tools/gen_inputs.py` | Writes shots using the **unmodified official sampler**, imported read-only with a 30-line GF2Field stand-in. Seeds are derived exactly as `verify()` derives them, so shots equal the official ones for a given circuit hash and salt. |
| `tools/kmb_width_profile.cpp` | Reset-interval live profile: histograms per stage and level, run census, live-set snapshots and run-start lists. |
| `tools/kmb_semantic_profile.cpp` | Sampled semantic profile from `kmbsim zero` output. |
| `tools/snap_rank.cpp`, `tools/rank_analysis.py` | Affine GF(2) rank of snapshots. |
| `tools/kmb_wire_stage_refs.cpp`, `tools/toffoli_index.cpp`, `tools/kmb_dump.cpp` | Per-wire and per-stage reference census, Toffoli ordinal map and a text dumper. |

**Validation.** Over 400 batches, the official default-salt shots for `2ce1b507…`: 0 value errors and 0 phase errors; mean T 330,220.937 and 330,220.949 for the two halves (official 330,220.968). The small difference comes from the conditional Toffolis behind HMR outcomes: kickmix's RNG is not reproduced, and both halves reuse the same HMR seed stream. Use this as a fast prescreen; the official verifier remains the authority.

## 4. Files

- `results/results.json` holds every number above.
- `results/width_310896.json` and `results/width_311579.json` are the reset-model profiles.
- `results/semantic_310896_2048.json` is the sampled semantic profile.
- `results/wire_stage_refs_310896.tsv` holds per-wire per-stage references (all / Toffoli-control / Toffoli-target / reset).
- `work/` holds intermediate files: inputs, zero bits, snapshots, `rank889.txt`, `runs889.txt` and the fire census. The 0.85 GB input files can be deleted.

No external `.kmb` was copied or modified. The circuits analysed are the two in-house source builds named above, read in place.
