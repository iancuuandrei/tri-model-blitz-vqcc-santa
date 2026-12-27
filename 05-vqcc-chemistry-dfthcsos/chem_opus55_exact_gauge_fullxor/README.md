# dfthcsos (FeMoCo76o113e): exact sign gauge + full-XOR loaders

Sub-agent run, 25 December 2026. All new code in this folder is Apache-2.0 (`base/LICENSE`, `base/NOTICE`).
Nothing under `data/official/` was modified, no external KMB was used as input or output, nothing was uploaded,
and CPU work was pinned to at most 3 cores (`taskset -c 20-22`).

## Outcome

| | CCX / pass | Score | Status |
|---|---:|---:|---|
| Starting point `chem_astra_fullxor_sub3200` | 3,551 | 256,674,014.98 | certified (3 salts) |
| **This folder: `subs/final3533`** | **3,533** | **255,990,765.61** | **PASS on 3 salts, 234,048 shots** |
| Full-XOR SOTA (exp-f229) | 3,415 | 251,511,662 | target **not met** (119 CCX short) |
| Public SOTA (non-full-XOR) | 3,217 | 243,995,920 | target **not met** |

Each CCX per pass is worth 37,958.30 score points (λ_eff = 46.862097, Q = 405).

The certified gain comes entirely from the five 3|8 loaders. The exact sign gauge, row/bank permutations, batch
re-ordering and dead-word holes were analysed and measured. None of them can lower the mixed rank below what the
table already achieves (section 1). The ten coded 4|7 loaders and the numerical table are byte-identical to the
starting point.

## 1. What the exact sign gauge can and cannot do

**Gauge group.** For a Givens-tree row, every choice of radius signs `s ∈ GF(2)^75` gives an encoding of ±u. For edge
`k = (p, q)`, `a_k = s_k ⊕ s_first(q)` negates the sine and `b_k = s_k ⊕ s_next(p,k)` negates the cosine. So the word
maps to `w, −w, 64−w, w+64 (mod 128)` for `(a,b) = (00, 10, 01, 11)`. Both `s ↦ a` and `s ↦ b` are unitriangular, which
gives 2^75 encodings per row (2^74 with the global sign fixed). `eg/gauge.py` implements this. The decoded vectors are
unchanged up to sign to within 7.8e-16 on all 1,219 rows.

**Effect on bits.** Bit 6 flips with `a_k`. The low six bits are negated mod 64 when `a_k ⊕ b_k = 1`. `bit6 ⊕ bit5`
flips with `b_k` on generic words. Bit 0 is invariant.

**Budget.** One binary choice per row and position can make at most one delta column pure or dependent: about
1,128 constraints per column, against 1,219 rows × 75 choices. That caps the gauge at about 75 rank units in total,
plus slack from the 2,315 dead words.

**The table already spends it.** `bit6 ⊕ bit5` equals one bank function (304 rows = 19 whole banks) at all 75
positions, so bits 5 and 6 are mixed-equal in every delta. That is 5 rank units per loader, 75 in total. Measured
rank sums over the 15 loaders (`runs/gauge_evidence.json`):

| Encoding | Σ mixed rank |
|---|---:|
| original | **385** |
| `bit6 ⊕ bit5 = 0` everywhere | 450 |
| canonical `bit6 = 0` | 456 |
| random sign gauges (8 trials) | 474 |

The only freedom left that keeps this structure is flipping `b` along whole residue classes (all 15 positions of
a slot at once). Those flips must themselves form pure `P(h) ⊕ Q(l)` patterns, which gives about 460 global
parameters and no per-row budget.

**Bit 0 is planted, not gauge-dependent.** LSB patterns are mixed-identical along the runs `[5–24]`, `[25–34]`,
`[35–54]`, `[55–74]` (`eg/look3.py`). The run boundaries are exactly loaders 0, 1, 5, 7 and 11, the rank-30 loaders.
Each of the 25 LSB families must be introduced once, so 25 impure columns is the minimum. No row permutation or
commuting-edge re-ordering can remove them. The starting point's own screens agree: within-factor shuffles give 455,
bank permutations leave 385 unchanged, and none of 564 commuting swaps improved.

**Dead-word holes.** Giving the run-final coded loaders their dead words (k = 4, 6, 10) did not change their costs
(229, 229, 228). Their batches hold only 5 to 48 dead words per position, and the C-4 tail solver needs about 30 to
60 holes per output. Running engine38 with `--dead` on the 3|8 loaders also changed nothing.

## 2. Compiler structure that bounds the result (measured)

* **Q is not loader-bound.** Q = 40 + 43 + 35 + max(90, **287**, 82): inner state-prep temporaries dominate, so any
  loader width up to 128 is free.
* **C-4 (4|7) costs are structural.** Group costs are `[38,38,36,36]` (r = 24) and `[38,38,36,33]` (r = 23).
  A 6-output group needs `W = ker φ` with codim ≤ ~14 to contain enough rank-1 directions, so it costs at least
  `dim W / 2 = 38`. Only a column kill (75 equations per output) shrinks it, and that needs a pool of at least 75
  products. Seed sweeps return identical costs (`runs/sweep47_*.log`).
* **Counting bound for 4|7 products:** m ≥ 1127·r/(178 + r) = 134 (r = 24) and 129 (r = 23). C-4 uses 145–150.
  The exp-f229 lineage reaches 131–138, starting from public-netlist decompositions that this folder may not use.
* **3|8 overhead.** 96–99 products against a generic bound of ≈93. High-AND creations run 155–157 against a floor
  of 144, split as ≈10 junk ANDs spent building engine38's first window plus ≈3 re-creations
  (`base/wintrace.py`). The live set is capacity-bound at 77. The cut bound (max carry 57–58 < 86) is not binding,
  and product re-ordering after the early block found nothing (`base/winclimb.py`).

## 3. What changed: engine38 cut budget on the 3|8 loaders

The starting point built its 3|8 seeds with `VQ_E38_BUDGET=17`. A larger cut search (2^20 to 2^24; early block 27, since 30 and 33 were worse) builds the first
window with fewer junk ANDs. The baseline window rescheduler (3 seeds × 6 protect values) then runs on the original
table, whose batches 0, 1, 4, 5, 6, 7, 10 and 11 the coded runs never touch, so the new plans drop into the
certified family unchanged.

| k | starting CCX | new CCX | saved | engine38 budget | high creations | products |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 260 | **256** | 4 | 2^24 | 153 | 99 |
| 1 | 256 | **254** | 2 | 2^22 | 153 | 97 |
| 5 | 258 | **254** | 4 | 2^22 | 153 | 97 |
| 7 | 257 | **252** | 5 | 2^24 | 152 | 96 |
| 11 | 257 | **254** | 3 | 2^22 | 153 | 97 |
| coded 2–4, 6, 8–10, 12–14 | 2,263 | 2,263 | 0 | — | — | — |
| **total** | **3,551** | **3,533** | **18** | | | |

### Why exp-f229 encoded-wire erasure and exp-f228 omitted-product retention were not ported

Both techniques remove CCX spent *reversing* updates. In exp-f228/f229 these are the five products that their
82-wire cache, derived from public netlists, keeps XOR-encoded in other scratch wires and has to un-encode before
cleanup. f229's gain, 3,458 → 3,415, is exactly the removal of that reversal: it measures combinations of encoded
wires and repairs their signs with Z/CZ instead.

Our coded C-4 loaders have no such reversal. All 79 cache ANDs and every fan-out product are already erased by HMR
with a CZ repair on their two live control forms. The 3,484 HMR phases in the certified family are all proven zero,
and no CCX is spent on uncomputation, so there is nothing for encoded-wire erasure to remove.

The 3|8 analogue (exp-f207: XOR the three 2-bit low monomials into high wires, widening the window from 77 to 80/81)
costs up to 3–4 CCX per encoding switch, and exp-f207 needed three blocks per loader. Against our remaining ≈9
creations of overhead per 3|8 loader, that nets about 0 to 5 CCX each. It was costed but not built.

## 4. Why 3,414 and 3,216 were not reached

From 3,533, reaching 3,414 needs 119 more CCX and reaching 3,216 needs 317. With gauge,
permutation and holes giving 0 (section 1), the remaining headroom with bilinear constructions is:

* coded 4|7 loaders moving from C-4 to the counting bound (79 + 134 at r = 24, 79 + 129 at r = 23): 2,263 → about
  2,105, i.e. about 16 each. This needs a joint (non-group) tensor decomposition of the 76 × 15 × r mixed tensor,
  which is outside the C-4 paradigm.
* 3|8 loaders moving to the 4 + 144 + 93 ≈ 241 floor: 1,270 → about 1,205, i.e. about 13 each.

Both at their bounds would give roughly 3,310: past 3,414, not past 3,216. Going below 3,216 at full XOR
needs non-bilinear structure (mixed products as controls, encoded low monomials) of the kind the exp-f198/f207/f227
lineage built on top of public netlists.

## Verification

`runs/cert.sh NAME CHOICES` assembles the family, emits fresh KMB with Google's kickmix, and reads every file back.
It then proves each loader symbolically over all 1,219 contract addresses with 35 independent incoming word
variables: XOR identity, clean scratch, every HMR phase coefficient zero, 0 word controls (including CX), 0 Z_POW.
It runs the 6 negative controls (all rejected) and finally Google's unmodified verifier from a private tmpfs copy,
with hashes logged (`verify.py` `0775be7a…`, FCIDUMP `e5a48af7…`, kickmix.so `c66b3216…`), on salts `''`,
`fe76-source-xor-a` and `fe76-source-xor-b`.

| Salt | Shots | Score | Result |
|---|---:|---:|---|
| `empty` | 78,016 | 255,990,765.61 | PASS |
| `fe76-source-xor-a` | 78,016 | 255,990,765.61 | PASS |
| `fe76-source-xor-b` | 78,016 | 255,990,765.61 | PASS |

All three runs share canonical digest `4047869da3388d9a660d57d8f739f523751c4ae19b0c2e3699037d0f425533d5`. Archive `subs/final3533.zip` has SHA-256 `d32b52edfe1da4fcc9eada7d5e945b979b8d8d5c3ee99484a27ca2c6739f16e9`. error_1 19.999999989601 mHa, error_2 19.999993924079 mHa, λ_eff 46.862097009446: bit-identical to the starting point, since only loader circuits changed. Max loader width is 128.

## Reproduction (WSL2, from this folder)

```bash
bash runs/wsl.sh $HOME/opus55_venv/bin/python build38.py          # engine38 (adds --k with --dead)
CPUS=20 bash runs/wsl.sh $HOME/opus55_venv/bin/python r38.py 0 22 27     # one 3|8 loader at budget 2^22
python eg/select38.py                                               # pick cheapest plan per 3|8 loader
bash runs/cert.sh final3533 "$(cat runs/choices_3533.json)"                   # emit, prove, negatives, 3 salts
```

## Layout and provenance

`base/` holds the planner, emitter, prover and verification wrapper copied from the certified starting point
(Apache-2.0, see its NOTICE). Changes: `build38.py` accepts `--k` with `--dead`, `window.py` takes a table,
`fast_verify.sh` uses an absolute official path, and the new drivers are `pipe.py`, `r38.py`, `sweep47.py`,
`winclimb.py`, `wintrace.py` and `holes.py`. `eg/` holds the gauge and rank analysis. `runs/` holds logs and
candidate plans. `subs/` holds the certified families. The numerical seed and planner lineage are credited in
`base/NOTICE`: Ertuğrul Özer's Apache-2.0 factorization via manwithacat/vqcc-apache-public-picks, the jakedamico
planner with any-context's engine38 and team ThemBones' group step, and Syed Asad Ali for the hyperplane cache.
The exp-f229/f228 READMEs were read for comparison only. No public netlist or plan reconstructed from one was used.
