# DQI [4095, 4025, 71] — Opus 5.5 algorithmic strike (target: below 304.51B)

Status: **target not reached.** Nothing here was uploaded to Kaggle, and no official verifier file was modified.
Everything below was measured locally: kickmix-engine 0.6.0 (official sampler and seeds) for screening, and the
unmodified official `verify_submission_dqi.py` for certification (§5).

## 1. Clean-source baseline (QV2), rebuilt byte-exact

| Item | Value |
|---|---|
| Generator | QV2 m4 kit (Matt Liston, Apache-2.0) on Syed Asad Ali's v12 DQI decoder (Apache-2.0), from `acceleratorer-vqcc/src/dqi/qv2_m4/kit` |
| Emit step | `rebuild.py --no-sandbox` produced `full.kmb` (sha256 `e5f9cc11…`, 889 qubits, 333,740 static Toffoli-like gates) |
| Post-passes | `tools/postpass.py`: the kit's own retain → andmerge → rankmerge sequence, run on local ext4 storage. I stopped the kit's in-place post-pass because `/mnt/d` wrote at about 0.5 MB/s, so its GB-sized text files would have taken hours |
| Output | `dqi.kmb` sha256 **`3c03fa53dd86be8e2ea3caa5d37597d371bc49426605a57a6ae8d31adc3c2ef3`** (identical to upstream), 889 qubits, 333,684 static Toffoli-like gates |
| Default-salt draw (engine) | PASS, **3 value errors**, mean T = 333,238.01, score **317.509B**, the parent brief's "QV2 = 317.51B" |
| Same circuit with 0 failed shots | 1.19126 × 889² × 333,238 = **313.74B** |

### Failure census (engine, official sampler, 102,400 shots per salt)

| Salt | Value errors | Phase errors | Mean T | Score |
|---|---:|---:|---:|---:|
| default | 3 | 0 | 333,238.01 | 317.509B |
| `opus55-s1` | 1 | 0 | 333,237.94 | 315.177B |
| `opus55-s2` | 0 | 0 | 333,238.14 | 313.736B |
| `opus55-s3` | 1 | 0 | 333,238.05 | 315.177B |

That is 5 failed shots in 409,600, about 1.25 per draw. Each failed shot costs about 0.46% of the score.
`tools/failure_determinism.py` replayed every failing syndrome in all 256 lanes, with 3 simulator seeds and random
masks. **All five fail in 256 of 256 lanes.** The failures depend only on the input. They are not phase-repayment
errors: the cause is degenerate values in the data path. The weights are 28, 30, 31, 34 and 35. The kit's own word
models (`src/dqi_end/confluent_model.py` and `src/dqi_math/model.py`) decode all five patterns generically: no zero
pivot, an admitted converter profile, all quotients of degree 1. The degeneracy therefore sits in an
implementation-level chart or kernel that those models do not represent. Raw data: `results/qv2_failure_census.json`.

**Localisation** (`tools/stage_roundtrip.py`): sub-circuits were compiled from the tagged netlist and run on a
256-lane batch, with the 5 failing syndromes in the first lanes and 251 ordinary verifier draws as controls.

| Sub-circuit | Failing lanes | Control errors | Verdict |
|---|---|---:|---|
| everything except the scan | 5 of 5 fail | 0 | valid cut: the scan is not involved |
| key forward + key return only (conversion, finish and scan removed) | 5 of 5 fail | 0 | valid cut: **the failures are inside the key-equation block** (extractor, end node and synthesis round trip) |
| extractor + gauge only | — | 86 | invalid cut: the stages exchange held state, so this test means nothing |
| extractor + gauge + end node | — | 99 | invalid cut, same reason |

The rate fits roughly 150–200 unguarded GF(2^24) zero divisors at probability 2⁻²⁴ each (for example the 33
unguarded norm-preserving closings in the synthesis return, the extractor's per-node L-divisions, and the jet
inversions). The rate also follows from the economics: guarding a site costs about 22 T, while one failed shot
costs about 1,530 T-equivalent, so the kit leaves them unguarded.

## 2. Stage profile of the 889-qubit clean-source decoder

The profile comes from a tagged rebuild: `tools/make_tagged_component.py` produces `component_tag.py`. It contains
the same gates (333,740 static) plus INFO_TAG markers, and was emitted inside bubblewrap with a private `/tmp`.
`tools/region_profile.py` then counts gates and live qubits for each region. Toffoli-like counts below are static:
CCX + CCZ + CSWAP, including classically conditioned gates. The peak is the largest number of live qubits within
the region.

| Stage | Toffoli-like | Peak Q | Note |
|---|---:|---:|---|
| syndromes → 35 node values (public geometry) | 0 | 840 | linear |
| confluent extractor, forward | 56,308 | 889 | node k costs about 2,910 + 359·(k−1) T: an L-product triangle |
| gauge | 23 | 875 | |
| end node, forward | 6,596 | 889 | |
| synthesis, forward (33 calls) | 27,720 | 889 | exactly 660 K-products at 42 T each |
| **conversion + projective finish, forward** | **43,632** | 889 | |
| **scan** (4,026 point tests × 11) | **44,286** | **875** | per-position floor, see §3 |
| **finish + conversion, return** | **49,032** | 889 | 46,314 unconditional + 2,718 conditional |
| synthesis, return | 36,168 | 889 | +8,448 vs forward (33 head recoveries ≈ 256 T each) |
| end node, return | 8,048 | 889 | |
| gauge, return | 22 | 877 | |
| confluent extractor, return | 61,905 | 889 | +5,597 vs forward |
| **total** | **333,740** | **889** | mean executed: 333,238 |

* Forward is 134,279 T and return is 155,175 T, so the return costs **20,896 T more** than the forward pass.
* **Conversion in both directions costs 92,664 T (27.8%)**, the largest single block. The extractor costs 118,213 T,
  synthesis 63,888 T, the scan 44,286 T and the end node 14,644 T.
* Width: every stage except the scan reaches 888 or 889. The scan peaks at 875, so a narrower circuit would need
  every key-equation stage and the conversion to be narrowed together.
* Against the 900-qubit public line (`e00da566`, 315,398 T, published as outputs only):

| | QV2 (889 qubits) | 900-qubit line |
|---|---:|---:|
| conversion | 92.7K | 81.5K |
| extractor | 118.2K | 109.6K |
| end node / entry and exit | 14.6K | 7.7K |
| synthesis | 63.9K | 73.1K (QV2 is cheaper) |

Raw data: `results/qv2_stage_profile_coarse.json` and `results/qv2_stage_profile_segments.json` (per extractor
node and per scan coset).

### What it takes to get below 304.51B
With 0 failed shots (R = 1.191260): at Q = 889, T ≤ 323,438, which is **−9,800 Toffolis (−2.9%)**. At Q = 900,
T ≤ 315,580. A frontier-level conversion (81.5K instead of 92.7K) ported to 889 qubits would on its own bring T to
about 322.1K, or about 303.2B with 0 failed shots. The expected failures (about 0.75 a draw, +0.35%) would cost
most of that margin.

## 3. The proposed levers, checked against this decoder
1. **Montgomery batched inversion: negative here.** A GF(2^12) inverse costs 58–63 T. Montgomery's trick replaces
   n inversions with 1 inversion plus 3(n−1) products at 42 T, so 58 + 126(n−1) > 58n for every n ≥ 2. The
   decoder's inversions are also data-dependent in sequence: each pivot depends on the previous one.
2. **Skipping discrepancy steps by RS symmetry: does not apply.** Odd discrepancies vanish only when
   S_{2i} = S_i², which needs binary error values (BCH). Here the error values are uniform in GF(2^12)*, so no
   Berlekamp–Massey or Euclid step is redundant.
3. **A Chien scan under 45,045 T: already at the floor, at 44,286 T.**
   * For each position, the phase is a monomial of degree 13: the 12 zero-test literals of B(x) times the masked
     parity. With a closing CCZ that costs exactly 11 Toffoli-like gates.
   * The 12-bit forms of B(x) at distinct x span independent subspaces, so no first-level AND can be shared between
     positions. Cyclotomic cosets do not help either: B has GF(2^12) coefficients, so B(x²) ≠ B(x)².
   * 70 positions are already removed by the 840 free linear phases. The adaptive classical gauge removes zero-mask
     positions. Three more positions could be removed by free quadratic Laurent-coefficient phases (s₀, s₁, s₂ of
     N/D at ∞), worth 33 T, but only if D is monic. In QV2, D carries an explicit leading coefficient d₃₅, so s₀ =
     n₃₄/d₃₅ is not a quadratic form.
   * A probabilistic zero test on fewer bits would need about 27 or more bits of margin over 4,025 positions, which
     is impossible with a 12-bit word.
4. **measure-first / measure-out / retain: already exhausted.** QV2's build runs retain (−52 T), AND-merge (−4) and
   rankmerge (−0), and the kit records no measure-first sites.
5. **The converter's preimage-window placement: no gain.** `tools/make_variant_component.py` and
   `tools/variant_build.sh` rebuilt QV2 with forward windows {17, 14, 11, 8} instead of {17, 14, 11}. The result
   has the same 889 qubits and 333,740 static T: no change.

## 4. The remaining lever: conversion (the Forney step), restated

Write C ≡ N·(D′)⁻¹ mod D. In characteristic 2, D = Ẽ² + zÕ² and D′ = Õ². Taking square roots of the coefficients
(free), R = K[t]/(D̂(t)) with s = Ẽ/Õ = √z. Split N̂ = F(y) + tG(y) with y = t². Then

  Ĉ = N̂/Õ(y) = [Q(F) + y·Δ(G)] + t·[Q(G) + Δ(F)],  where X = Q(X)·Õ + Δ(X)·Ẽ and deg Δ(X) ≤ 16.

So the converter is **two half-size Sylvester (Bézout) solves** with respect to (Õ, Ẽ), followed by a free
recombination (derivation in `notes/conversion_algebra.md`). Costed with in-place evaluation-domain shears (m points for a degree-(m−1)
product, two scratch words), a clean half-Euclid implementation comes to about 1,800 K-products in both directions,
or about 85K T. That is no better than QV2. The 900-qubit line's 880 field products imply additional structure: its
projective finish already replaces a 4,641-T Hankel step with 17 L-products, computing a product with a quantum
polynomial modulo the fixed node modulus by CRT at fixed points.

The open problem that would reach sub-304B at 889 qubits is the same transformation applied to the Bézout solve
itself: keep the remainder sequence from being recomputed four times (convert down and up, unconvert down and up),
or fold the second payload into the first. No construction for either was found in this session.

## 5. Circuits produced and their certification

| File (`circuits/`) | sha256 | Q | Mean T | Default salt (UNMODIFIED official verifier, 102,400 shots) | Engine salts s1 / s2 / s3 |
|---|---|---:|---:|---|---|
| `qv2_rebuilt_3c03fa53.kmb` | `3c03fa53dd86…2ef3` | 889 | 333,238.01 | PASS, 3 value errors, **317.509B** | 1 / 0 / 1 failed → 315.18 / 313.74 / 315.18B |
| `qv2_inv19_5da9ba52.kmb` | `5da9ba522ae2…5ffe` | 889 | **333,234.14** | PASS, 1 value error, **315.174B** | 0 / 0 / 0 failed → 313.73 / 313.73 / 313.73B |

* The engine (kickmix-engine 0.6.0) and the official verifier agree exactly on both default-salt runs: the same
  failed shots, mean T and score.
* **`qv2_inv19`** is the rebuilt QV2 with James Barlow's Apache-2.0 19-Toffoli GF(2^6) inverse leaf
  (`manwithacat-voodoo/qv/qv_inverse19_pass.py`). The leaf was placed at all 4 statically clean sites the template
  finder locates in QV2: Syed's v12 has 108 sites, QV2 had already removed the rest. The genuine improvement is
  **−3.9 Toffolis a shot**, which is −0.0012% of cost.
* Its default-salt score of 315.17B beats QV2's 317.51B **mainly because its draw holds 1 failed shot instead of
  3**. Both circuits share the same data path and therefore the same failure rate. Pooled over 8 draws that rate is
  6/819,200 ≈ 0.75 failed shots a draw, with an expected cost of about 314.8B for either circuit. Stating it plainly:
  the expected cost improves by 0.001%, and the rest of the 0.74% difference on the default salt is the draw.
* A phase-fold scan (identities ID-011/012, `qhdl_phase_fold.py`) finds only 2 more sites worth 4 T, so it was not
  applied. Retain, AND-merge and rankmerge are already part of the QV2 build.
* **Neither circuit reaches 304.51B.** The 0-failure floor of this decoder line is 313.73B. Getting under 304.51B
  needs about −9.8K T at 889 qubits, which means a new conversion or extractor (§2, §4).

## 6. Operational notes
* `/mnt/d` wrote at about 0.5 MB/s under the shared load, so the kit's post-pass (several 1 GB text files) could not
  finish there. The heavy intermediates went to a private local-ext4 scratch directory,
  `~/opus55_alg_sub300b_tmp` inside WSL. That directory was deleted at the end; every result was copied here.
* At about 20:00 the WSL VM stopped under memory pressure from several concurrent heavy jobs, mine and other
  agents', and restarted. Afterwards, at most one GB-sized job of mine ran at a time. The CPU cap was ≤ 3 threads
  throughout.
* No official verifier or kickmix file was modified. Nothing was uploaded.

## 7. Reproduction (WSL)
```
python3 <kit>/rebuild.py --official <data/official> --python <venv>/bin/python --out <dir> --no-sandbox   # emit
python tools/postpass.py --code <dir>/build/code --official <data/official> --full <dir>/build/full.kmb \
       --work <local-ext4-dir> --out-kmb <out>/dqi.kmb                                                  # passes
python -m kickmix_engine verify dqi <out>/dqi.kmb --threads 2                                           # screen
python <data/official>/verifiers/dqi/verify_submission_dqi.py <out>/dqi.kmb --max-workers 2            # official
# inverse19 variant (4 sites): voodoo/qv/qv_inverse19_pass.py <out>/dqi.kmb <old template> <new leaf> <inv19dir>
#   then qhdl_edit.edit_file(<out>/dqi.kmb, <inv19dir>/inverse19.qed, <out>/dqi_qv2_inv19.kmb, ...)  -> 5da9ba52...
# stage profile: tools/make_tagged_component.py + tools/region_profile.py; census: tools/failure_census.py
# variant_build.sh copies its code dir from $HOME/opus55_alg_sub300b_tmp/tag/code: first copy qv2_build/build/code
# there (the post-build, runtime-patched files; component_*.py drop the non-idempotent on-disk edits).
```
Credits: Syed Asad Ali (original v12 builder; his NOTICE asks to be named first), Matt Liston (QV2 kit), areebbb
(retain), team ThemBones (hoisted prefix), James Barlow (kickmix-engine and voodoo tools). Apache-2.0.
