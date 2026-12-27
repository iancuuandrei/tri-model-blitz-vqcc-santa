# DQI [4095, 4025] — conversion_v2 (Opus 5.5): failure root cause, module integration, verified −251 T variant

Status: **the brief's targets were not reached.** Not reached: conversion ≤ 80K, mean T ≤ 320K, score < 300B, 0 errors
over 512,000 shots. What this folder delivers:

1. a verified, clean-source variant of the grand-fusion decoder: **−251 Toffolis per shot at the same Q = 889**;
2. the exact root cause of the deterministic failures, with a measured negative result for the one built-in fix knob;
3. a product census showing where the wave-2 modules can and cannot apply in this decoder.

Nothing was uploaded to Kaggle, and no official verifier or kickmix file was modified.

## 1. Result

| Circuit | sha256 | Q | static T | mean T (default draw) | official default salt (unmodified verifier) | official 3 salts |
|---|---|---:|---:|---:|---:|---|
| grand fusion `dqi.kmb` (base) | `5b53c3b0…` | 889 | 333,424 | 332,790.77 | 313,315,245,505 (0/0) | default only (0/0); engine 3 salts 0/307,200 (its receipts) |
| **`circuits/dqi_conv_v2_87a02f18.kmb`** | `87a02f18…` | 889 | **333,173** | **332,539.68** | **313,078,843,281 (0/0)** | default 0/0 · A 2 value errors · B 0/0 |

* **Strict improvement on identical shots.** Both circuits were run on the same 5 explicit-seed draws (512,000 shots,
  `results/sameshots_*`). The failure sets are **identical shot for shot** (4 value errors: batches 176, 161, 214 and 85), and
  the variant's mean T is lower by exactly **251.000** in every draw. The two changes alter Toffoli counts, not values.
* **The base fails as often.** Its 0 failures in 8 hash-seeded draws (its own 3 salts plus my 5) were luck. On the
  shared seeds it fails 4 times. Pooled across the variant's 10 draws (1,024,000 shots) there were 6 failures,
  about 0.6 per draw. Any new circuit hash gets new shots, so its default draw has roughly a 50–60% chance of 0 failures.
* The zero-failure score improves by 0.236B (−0.075%). The gap to 304.51B is unchanged in kind: at Q = 889 the mean T
  must stay below 323,438, so another **−9,101 T** is still needed.

### The two substitutions (source hooks applied to the grand-fusion generator, `tools/hook_combo.py`)
| Site | Before | After | Saving | Width |
|---|---|---|---:|---|
| converter centre `held_phase_splice.center`, 8 frames × 2 directions: `p_U[k] ^= q[k]·t_U`, `p_V[k] ^= q[k]·t_V` | 4 × 42 T | one 2×2 outer product `(q0,q1)×(t_U,t_V)`, **154 T** (`tools/outer2x2.py`) | 16 × 14 = **224** | unchanged |
| end node forward `endnode.SeqEnd.forward`: `Ui ^= p1·d1`, `t1 = p0·d1 + p1·d0` | 3 × 42 T | one dual-number jet `(p1,p0)×(d1,d0)`, **99 T** (`tools/dualjet.py`) | **27** | unchanged |

Both tensors are the wave-2 files (`outer2x2_gf12_R154.txt` sha `000626d4…`, `dualjet_gf12_99T.txt`), **re-verified here from
scratch** against kickmix `GF2Field(12)` (modulus 0x1053, the circuit's field) on all 576 basis pairs. That check is complete,
because the maps are bilinear. The 154-T module was also checked on 8,192 random dirty-target simulator shots (0 value errors,
0 phase flips). Moving the products is safe: the two `tau` calls touch neither `s`, the other payload's `t`, nor `p`, so they
commute with the intervening `sigma` and `t`-updates. The jet replaces three products with the same values on the same targets.

## 2. Corrections to the brief's premises (all checked in source)
* **`notes/conversion_algebra.md` is not new.** Its two half-size solves against (Õ, Ẽ), done in the square-root domain, are
  what the decoders already do:
  * v7 (`transpose_handoff_outer.py` + `transpose14_core.py`): square roots of D and N, A = D[::2], B = D[1::2], then a
    recursive half-Euclid with the even and odd parts of N as two right-hand sides;
  * the grand fusion (`emit_finish_member.finish_map` + `walk`/`fwalk`): the same split, then deflation at 8 fixed
    quadratic places. That already applies the note's §5 fixed-modulus CRT principle to the solve.

  There is nothing new to implement, and 92.7K → ≤ 80K needs a new algorithm, not this restatement.
* **The grand fusion's 0/307,200 was a favourable draw.** The verifier seeds each draw from the circuit's sha256. The
  grand-fusion file fails **all 5** isolated syndromes (5/5 lanes, 0 control errors; `results/replay_grand_fusion.json`).
* **The wave-2 modules mostly have no matching site** (§4). The 216-T terminal jet needs 48 fresh qubits at the final
  cells, where only 24 are free at Q = 889. The extractor's 166-term paired kernel computes (u·Z, u·Z²), which already
  beats wave-2's 177-T (Z·n, Z²·n). The (X·n, X·conj n) pair has no site.

## 3. The deterministic failures: root cause
Method:
1. A traced build (`tools/spy.py`, PEP 669 `sys.monitoring`) adds INFO_TAGs only, so it has the same 333,485 gates.
2. Spy-qubit probes (`tools/spyprobe.py`) copy call operands with CX onto fresh qubits; the original computation is unchanged.
3. The probe circuit runs on the failing syndromes plus 251–254 control lanes, and the per-lane values are read from the
   engine's state dump.

| Failing input (source) | First zero operand | Stage | Controls zero there |
|---|---|---|---|
| QV2 census default/b49/s219 (w30) | `inv2` x = e/n + √c1 at node 9 (`inverse_deferred`) | extractor fwd | 0/251 |
| QV2 census default/b128/s237 (w28) | pivot n at node 4 (slot 7) | extractor fwd | 0/251 |
| QV2 census default/b279/s244 (w35) | pivot n at node 1 (slot 1) | extractor fwd | 0/251 |
| QV2 census s3/b60/s50 (w34) | `inv2` x at node 10 | extractor fwd | 0/251 |
| QV2 census s1/b83/s56 (w31) | pivot n at node 7 (slot 13) | extractor fwd | 0/251 |
| this variant, salt A (w31) | Y0 (`P0 = 1/Y0`, first site) | extractor fwd | 0/254 |
| this variant, salt A (w34) | `multi_div` divisor (place division in `walk`) | converter fwd | 0/254 |

* Every failure is a **zero input to an unguarded GF(2^24) inversion**. These are implementation-chart quantities:
  carry-scaled pivots and the x words. The kit's word model has nonzero pivots at the same nodes
  (`tools/model_pivots.py`, `tools/relate_pivots.py`), and the circuit values are not a GF(2)-affine function of the model's.
* There are 57 such sites in the forward stages: 33 in the extractor and 24 in the converter (`results/` census). At
  2^-24 each that predicts **0.35 failures per 102,400 shots**. Observed: QV2 6 in 8 draws; this variant 6 in 10 draws
  (5 salts plus 5 explicit seeds); the base 4 in 13 draws, and on the shared seeds the same 4 as the variant. That is
  about 0.3–0.6 per draw. The excess over 0.35 is consistent with non-uniform values at some sites, or Poisson noise.
* Mirrored-boundary snapshots (`tools/stage_snapshots.py`) agree: 4 of the 5 QV2 inputs break in the key-equation block,
  and the w35 input (pivot zero at node 1) also breaks the converter round trip.
* **The built-in knob does not fix it** (measured). The build already supports `--first-tail N` (zero test plus swap and
  head-ripple slots; the grand fusion uses 17). With `--first-tail 1`: +1,272 static T at the same Q, and the
  5 lanes still fail on 3 seeds (`results/replay_fft1_raw.json`). The return path rebuilds earlier flags as
  `E_prev = E AND zero(head)`, which holds only for monotone low-weight tails. An isolated early zero breaks it.
* **Economics.** A real fix needs per-site guards and non-monotone flags at all 57 sites: about 57 × (23 + 24 + 45) ≈ 5K T,
  and likely extra qubits (a rough estimate). The expected failure penalty at 0.5 failures per draw is ≈ 0.22% of score,
  about 700 T-equivalent (k = 1 costs +0.459%, k = 2 costs +0.85%). So a fix would *raise* the expected score. This matches the kit authors' choice to leave these sites unguarded.

## 4. Where the Toffolis go, and why the multi-output modules mostly don't apply
Product census of the traced build: 6,083 field products. The 42-T GF(2^12) products dominate the converter
(`logs/spy_summary.log`, `tools/spy_attrib2.py`):

| Converter, per direction | products × T | structure |
|---|---:|---|
| `xform` in `walk` (deflation c ← (A + r·B)/m in evaluation coordinates) | 400 × 42 = 16,800 | one pointwise product per evaluation point; for 2 payloads the head enters as a point-dependent value `h(p) = h0 + p·h1` |
| `apply_row < cross` | 110 × 42 = 4,620 | dot products with point-dependent output fan-out (1, p_i) |
| GF(2^24) products (99 T) | 92 / 116 | 1-sided (shared divisor or shared c) |

A 2×M outer product needs the **same two scalars** for every word. `xform` and `cross` mix the two payload heads with
point-dependent coefficients. As a trilinear form that is "4 scalars × M words, mixed per point". It is not the pair70 or
outer2x2 tensor, and rewriting it as one doubles the products. 1-sided sharing gives no gain (wave-2's own census: 42 T/product).
The only true 2-sided sites found are the 2×17 border, which already uses pair70, the converter centre and the end-node
jet; this variant now uses the last two.

## 5. Verification
* **kickmix-engine 0.6.0**, official sampler path, 5 salts × 102,400 shots (`results/verify_fo23_engine/`):
  default 0/0 · A 2 value errors · B 0 · C 0 · D 0. Mean T is 332,539.73.
* **Google's verifier, unmodified**: `verify_submission_dqi.verify`, default spec, no explicit seed, 1 worker. The digests
  of the verifier file `f14274bc…` and kickmix.so `c66b3216…` are checked first (`tools/official_run.py`;
  `results/verify_fo23_official/`):

| salt | status | value / phase errors | mean T | score | engine on the same shots |
|---|---|---|---:|---:|---|
| (default) | PASS | 0 / 0 | 332,539.6764 | **313,078,843,281.16** | identical |
| opus55-conv-v2-A | PASS | 2 / 0 | 332,539.7696 | 315,740,596,440.35 | identical |
| opus55-conv-v2-B | PASS | 0 / 0 | 332,539.8238 | 313,078,982,029.67 | identical |

* The base `dqi.kmb` was also run on the same 5 salt names with the engine (`results/verify_base_engine/`): 0 failures,
  mean T 332,790.69. Its shots differ from the variant's because the hashes differ.
* Identical-shot comparison: 5 explicit seeds (`results/sameshots_variant/`, `results/sameshots_base/`). The failure sets
  are identical and ΔT = −251.000 per shot in every draw.
* Failing inputs replayed on both circuits: all 7 fail on both, and all 251–254 control lanes pass on every seed
  (`results/replay_*.json`).

## 6. Reproduction (WSL; keep jobs < 3 GB: the WSL VM crashed once at about 6 GB beside other agents' jobs)
```
bash tools/rebuild_variant.sh                     # grand-fusion source.zip -> fo23 -> lower.py -> specialize -> 87a02f18...
MEMBER=fusion PATCH_HOOK= bash tools/rebuild_variant.sh   # control: reproduces 7c7d9376 (raw) and 5b53c3b0 (final) exactly
python tools/verify_engine.py circuits/dqi_conv_v2_87a02f18.kmb results/verify_fo23_engine --threads 2
python tools/official_run.py circuits/dqi_conv_v2_87a02f18.kmb results/verify_fo23_official/official-0.json --salt ""
# failure analysis: spy build (PATCH_HOOK=tools/instrument_hook.py), spy_compact.py (run with native Windows Python),
#   spy_zero.py / probe_extract_inverses.py on census JSONs, replay_failures.py, stage_snapshots.py + compare_snapshots.py
```
Environment: `tools/env.sh` (venv Python 3.13, official kickmix.so, kickmix-engine 0.6.0 wheel from the grand-fusion folder).
Scratch kept in WSL ext4: `~/opus55_conv_v2/gf_root/.../dqi_astra_q889_grand_fusion/` holds members `fusion` (byte-exact
base rebuild, post-passed), `fo23` (this variant, post-passed) and `fspy` (traced build used by the probes; compact trace
copied to `results/spy_compact/`).

Credits: Syed Asad Ali (v12 decoder; named first per his NOTICE), Matt Liston and contributors (QV2 m4 kit), the
grand-fusion build's authors, James Barlow (kickmix-engine, qhdl tools: `qhdl_kmb.py` is used by `tools/kmbcut.py`),
gf2-rank-forge wave 2 (outer2x2 and dual-jet tensors). Apache-2.0.
