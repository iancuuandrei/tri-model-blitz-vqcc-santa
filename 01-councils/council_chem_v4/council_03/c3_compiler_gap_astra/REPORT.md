<!-- SPDX-License-Identifier: Apache-2.0 -->
# D-CHEM-0032 · Exact ANGLE loaders for FeMoCo76o113e

**VERIFIED • GO for the exact J=5 patch.** Unchanged #89 angle words, **3,803 CCX/pass**, 9 below #94 and 14 below #89. The selected family is `real_j5` in the receipt. The gain comes from scheduling, high-address interpolation and phase repair. The tested nonlinear sharing strategy lost.

**CERTIFIED • supplied reference only.** #89 has 3,817 CCX/pass and scores 267,477,822.73494348. The #94 comparison uses the supplied count of 3,812. **PROJECTED • 266,945,642.03** uses the unchanged normalization. No chemical refit, official simulator run, submission binaries or upload.

## A · VERIFIED · GO for the decoder, NO-GO for the tested three-factor rule

| Real transition | High CCX | Low CCX | Mixed writes | Total | #94 |
|---|---:|---:|---:|---:|---:|
| B0 | 181 | 4 | 96 | 281 | 282 |
| B1 | 170 | 4 | 96 | 270 | 271 |
| B4 | 79 | 11 | 147 | 237 | 238 |

The 15 selected counts in k order are 281, 270, 271, 271, 237, 238, 271, 237, 237, 271, 237, 237, 271, 237, 237. B5 is the only 238-CCX follower left in this search. B7 and B10 use the low-bit permutation (0,2,1,3).

**One missing bank value.** The 1,472 complete rows leave only address 1,472 in the final bank. For high functions on the complete banks choose a linear functional T. Represent f by (f,Tf) and force T on the address wires, gauge and retained prefix. A write with output mask s and high controls f,g puts fg into the pure-high residue. If d is the vector of table bits at low address zero, the remaining tail equation is

```
T(d XOR sum s(fg)) = d_tail XOR sum s(Tf)(Tg).
```

The left T acts columnwise on complete banks only. Eliminate linear constraints, then solve the small quadratic system by bit-parallel enumeration. Keep each high product in the resulting hyperplane. This removes one otherwise independent high column. B1 locks 12 pairs starting at live dimension 68, then streams without a stall. B4 emits 7, 6 and 36 writes from its last group as 3, 4 and 5 nonlinear low wires become live. The remaining high ranks after the first two waves are 91 and 85. B4 uses seed 143 and delays monomial 5, then 15.

**Exact restricted bounds.** Center the complete-bank tensor on both axes. With a full low decoder, pure high intermediates and no mixed feedback, each write contributes at most two high vectors, both in the high history. Each high CCX adds at most one independent vector. At M=8 the centered high rank is 183. Including the free high wires gives rank 184. Thus B1 needs at least (184−14)+4+ceil(183/2) = **266**, B0 at least (184−9)+4+92 = **271**. For B4 in the three specified disjoint M=16 groups each rank is 91. This gives (92−13)+11+3×46 = **228**. The high components of B1 and B4 attain their individual bounds. These restrictions explain most of the gap to the counting floor. They do not bound unrestricted circuits. The counted 185 CCX floor is for incompressible XOR tables and need not be tight for this particular input.

**Mixed feedback test.** Split 4+3+4 from the low end. Factor the coefficient of low bit 0 over the three middle bits. Keep each of seven products of that bit and a nonempty middle monomial alive, feed it to 10 or 11 top-controlled CCXs, then erase it. The top-independent part fans out by CX. For middle masks 4–7 the last top row is unconstrained. Each top-controlled write adds at most rank one to the centered coefficient matrix for its fixed mask. The measured ranks 11, 11, 11, 10, 10, 10, 10 are attained on both batches. Thus this split adds exactly 73 controlled writes and seven shared products. With identical remaining groups B1 goes from 308 to 388 and B4 goes from 250 to 330. This ablation holds the rest of the decoder fixed and does not establish optimality for all depth-two circuits.

## B · VERIFIED counts and PROJECTED scores · NO-GO for J=4 and J=3

Exact repacking keeps the physical 7-bit words in order, including clearing the padded lane at J=4. The repacked transitions have no invariant linear word directions. Reusing the five-lane sign controls would be invalid. At M=16 the singleton high monomial can be released before mixed writes. No high cache eviction is needed then.

| J | K | Clean | 3+8 | 4+7 in 5+5+5 | 4+7 in 8+7 | Best projected score |
|---|---:|---:|---:|---:|---:|---:|
| 4 | 19 | 89 | 5,016 | **4,902** | untested | 303,385,894.42 |
| 3 | 25 | 96 | 5,775 | 5,775 | **5,475** | 319,078,420.38 |

`SpinFreeData_V1` at (11,127,37,76,10,7) gives T = 335+4,154+1,950 = 6,439 and Q = 83+287+7J. Score = (T+2×CCX/pass) Q λ with λ = 46.9295152761559 inferred from #89.

**Synthetic only.** Each GF(2) parity is confined to bits 0–2 across lanes. Delta fixtures impose bank-only syndromes on increments. Planted fixtures impose a common bank-only syndrome on consecutive endpoints, counting the constrained zero loader once. The latter exposes r additional controls after the first load. The two designs use different placements of the constrained transitions. J=4 rejoins the real table after its prefix. J=5 uses real leader increments between or after synthetic transitions. Equal check counts do not imply equal chemistry.

| Checks/row | J=4 r×loads | J=4 delta / planted | J=5 r×loads | J=5 delta / planted |
|---|---|---:|---|---:|
| 64 | 4×16 | 4,454 / 4,397 | 8×8 | 3,813 / 3,769 |
| 64 | 8×8 | 4,446 / 4,405 | 8×8 | 3,813 / 3,769 |
| 80 | 8×10 | 4,332 / 4,275 | 10×8 | 3,742 / 3,683 |
| 96 | 6×16 | 4,214 / 4,140 | 12×8 | 3,650 / 3,542 |
| 96 | 8×12 | 4,218 / 4,145 | 12×8 | 3,650 / 3,542 |
| 128 | 8×16 | 3,990 / 3,885 | — | untested |

At each matched total J=5 wins after charging Q. Even a low projected score for a synthetic table is only a resource comparison. Chemical accuracy and normalization for those tables are unmeasured.

## C · VERIFIED · NO-GO for extra controls in the tested families

For each loader eliminate all 1,015 square-free degree ≤2 monomials containing a word bit, including word times selector. The endpoint difference has rank 1,015 on B0 and 945 at every k=1..14. The 70 surviving functions are spanned by the five gauges, their 10 pair products and their 55 selector products. There is no extra quadratic invariant modulo address-only functions.

For each follower all 255 nonzero checks u annihilating the mixed output were tested. Put d = u·(x XOR y). Then (1 XOR d)(u·w) is direction invariant. None of the 2,040 masked values centered into the original mixed column span. One exact reversible masked update per follower cost 244 CCX, except B7 at 245. The gate uses an output mask orthogonal to u. Erasing a low parent before its cubic child cost +0.5 expected magic in each of 15 probes. These conditional CCZ gates repair only the phase.

## D · VERIFIED · REVISE for 281, NO-GO for ≤255

B0 starts with 35 zero word wires only forward. The reverse input is the full first batch. A fixed invertible chart selects 21 coordinates that preserve each 16-row bank's rank. A bank-dependent linear map then expresses the other 14 bits through those 21. A reversible shear clears them on both endpoints. Borrowing all 14 for the central oracle, then undoing the shear, costs **374+237+374 = 985** CCX.

On the #94 cache, eight retained directions leave 70 pending columns and quadratic rank 114 over 185 banks. One conditional cubic phase term suffices for **281 CCX plus one CCZ_IF**, expected 281.5. Preserving one combination of pending and future columns during the last five releases instead yields **281 CCX** with purely quadratic repairs. No sampled conditional savings enter the selected score.

## Reproduction and scope

From this directory set CUDA_VISIBLE_DEVICES to -1 and OPENBLAS_NUM_THREADS, OMP_NUM_THREADS, MKL_NUM_THREADS and NUMEXPR_NUM_THREADS to 1. Run `python -I -B ..\guard.py check.py`. The [receipt](receipt.json) pins inputs, compiler sources and kernels by SHA-256. The script reuses the Apache-2.0 #94 Windows CPU plane, steering and circuit routines. The only chemistry input is #89 submission.npz.

The receipt keeps the 14 large integers in `graph_masks` exactly. For PowerShell readers, `ConvertFrom-Json` can reject them. `[System.Text.Json.JsonDocument]::Parse((Get-Content .\receipt.json -Raw))` preserves their digits through `GetRawText()`.

The [gate archive](circuits.jsonl.gz) holds 355 trace records. Each was decoded, replayed on 2,946 directed inputs and checked for selection, clean workspace, output and zero coefficients for every fresh HMR outcome. Maximum ANGLE width 128, no Z_POW, 1,045,830 transitions and 3,195 rejected mutations. The last operand of each phase gate is a classical outcome index. The test proves reachable-state behavior for the emitted gate vocabulary. Peak working set 186,728,448 bytes under the serial one-core guard. [D-CHEM-0032](discovery.json) passed the supplied JSON Schema.

