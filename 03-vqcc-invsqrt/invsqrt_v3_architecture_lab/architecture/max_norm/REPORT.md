# One product saved by transporting the recoded scale flag

**Closed Q36 candidate.** Expected score **59,833.13499727** versus **59,869.13499727** on source-rebuilt key13. The gain is exactly 36 points. The fixed public comparator is still 1,309.92376 points ahead. The candidate does not reach 59,600. No official salts, uploads or upstream changes.

| Complete circuit | key13 | candidate |
|---|---:|---:|
| Expected products after rewrites | 1,424 | 1,423 |
| FOLD_K forward + reverse | 1 + 9 | 0 + 9 |
| NORM forward + reverse | 52 + 42.75 | 52 + 42.75 |
| ROOT, CENTRE, DIV1 forward + reverse | 193 + 216.5 | 193 + 216.5 |
| END including routing and restoration | 132.5 | 132.5 |
| Measurements | 1,225 | 1,222 |
| Operations | 21,966 | 21,946 |

All remaining stage product counts match. Both use 33 fine rotations at 238.781527702 equivalents and one T at 0.25. The minimum margin is 37,825,881 units of 2^-64 turns at x = 183. The closed score is 36 × (1,423 + 238.781527702 + 0.25).

## What to keep

Let R = [x ≤ 15], T = [x ≤ 3], J = R XOR T, G = [x ≤ 63], A = k mod 2. In key13, the three exceptional words dispatch at k = 8. Therefore J = [k = 9] = G AND A has 12 positive inputs, and I = G XOR J = [k = 8] has 51. Carrying R in place of J would corrupt x = 1, 2, 3. The original source already turns P9 from R into J when it XORs P10 into P9. Preserve the result instead of erasing it.

The assembler swaps J from q30 into the clean q35 at operation 394. No instruction touches q35 during 395 through 2579 inclusive. ROOT has the room. In CENTRE the last carry is MAJ(1,b,c) = b XOR c XOR bc. XOR it directly into the top target with two CX and one CCX, using the zero-cost width idea from neon_width. The emitted operands are b = q13, c = q32 and target q14. This removes one simultaneous carry allocation and its mirrored erasure. Both ROOT and CENTRE now peak at 36 including J. Reserve q35 only in forward DIV1. The separate reverse allocator receives its original bank including q35, preserving all carry schedules.

At 2580 swap q35 into clean q26. XOR G to obtain I. FOLD sets the three low scale bits to min(k,7), XORs I and J into D0 and D1, and applies the same quarter turn on J. This replaces the sole forward product. Both SWAPs and all CX are actual emitted operations. The 9-product inverse and 9.5-product END classifier are unchanged. END routing still costs 102.5.

All positions here are zero-based in the emitted candidate KMX, excluding the 23 register directives. The exact cuts and full-domain populations are in [cuts.json](cuts.json).

| Measured expression | HMR operation and wire | Where the same value pays the sign |
|---|---|---|
| G | 2591, q29, b174 | 17500, Z q29 |
| I | 2592, q26, b175 | 17499, Z q32 |
| A | 7963, q22, b172 | 17508, Z q22 |
| G | 7967, q19, b173 | 17501, Z q29 |

The earlier HMR of J in NORM disappears. The two CENTRE top-carry measurements disappear as well. There is no new measurement of J. The new I follows the same sign path as the former AND. The inverse erases its rebuilt I with a CZ on inverted A and G as before.

## Where recovery is cheap

* R appears on q30 at cut 106 and J at 136. Without the transported q35, both flags cost exactly one product at ROOT, CENTRE and DIV1 entry. J = q29 AND q22, R = q29 AND (q22 XOR q0). On G, only the exceptional words have odd normalized mantissas. Both identities were checked on every x. The no-affine witnesses are in [cuts.json](cuts.json).
* At FOLD entry without q35, J still costs one. R now costs exactly two to compute on a fresh output. No quadratic suffices. A construction is R = q29 AND (L XOR AB), with affine masks (L,A,B) = (2694796901,52298576984,37301184), bit 0 denoting the constant and bit j+1 denoting qj. The inner expression only needs to fit x ≤ 63. Form it in a temporary with one product, write the output with one product, and erase the temporary by HMR with Z/CZ corrections. This is a separate recovery result, excluded from the measured score.
* At DIV2, RECOVER, BM_HEAD, unscale and reverse FOLD entry, **each** of R and J needs at least **three** products for stand-alone recovery from the simultaneous wires. These cuts are 2593, 4441, 4442, 6561 and 17135. Reverse FOLD includes the three retained DIV2 carries. More empty wires at RECOVER alone do not remove the bound.
* At 7896 END has recovered G and A. Its next CCX writes J on q20, reused in routing cleanup and unscale. In reverse NORM after the exceptional recode, q29 AND q22 gives R at cut 21600.

**Proof of the lower bounds.** Fix the all-zero measurement history. An XOR/AND circuit with t products has Boolean degree at most t+1. Replacing the first product by a fresh variable leaves t−1 products, and substituting its quadratic form back raises degree by at most one by multilinearity. A CSWAP uses one such product. The witness lists in [degree3.json](degree3.json) have even size and zero parity on every degree ≤ 3 monomial of the current wires, yet odd parity on the target. Each row is a legal x. [certify.py](certify.py) separately replayed the 54 degree 1–3 certificates on 5,953 distinct inputs, including the arithmetic masks above. The obstruction applies to computing a fresh bit on this fixed branch. It gives no unconditional expected-cost bound for adaptive recovery and no bound against joint synthesis, changing the incoming representation or a phase-only repair.

**Next decisive test.** At reverse FOLD, synthesize G and I jointly on the 255 saturated inputs with the three low carries and retain the existing sign interface. A replacement must beat nine products including the saturation guard, temporary erasures and carry retirement, restore both D bits, and stay at Q36. No gain there is claimed.

## Evidence and reproduction

* Rebuilt control SHA-256 `27ff6f0e634fc544fa5d6c06cd45815756f70b02a00781f3ab9c1c85e8045737`. [Control and parity checks](control.json)
* [Candidate KMB](candidate/output/invsqrt.kmb) SHA-256 `5bcabb82b4bbe13415e13b36874d6097309350ce592af4ce8b43ed08da305bf6`. [Source diff](candidate.patch), [stages](candidate/output/stages.json), [cost](candidate/output/cost_proof.json)
* [Domain](candidate/output/domain.json) and [six affine rewrites](candidate/output/affine_proof.json) verified for all 3,133,452 legal inputs. [Measurement proof](candidate/output/measurement_proof.json) covers all eight outer assignments and all local repairs, zero residual signs, x restored, scratch clean.
* [Local vqk](candidate/output/vqk.json) passed all 3,133,452 inputs at one shot per x, one CPU thread, score 59,833.10200108. This is a sampled local screen.

Run from this directory in PowerShell. The scripts use the frozen source and local qhdl paths from experiment.py, overridable by KEY13 and QHDL_SCRIPTS. The first command rebuilds the isolated copy and runs the full source checks.

```powershell
python -B experiment.py
python -B probe.py
python -B degree3.py
python -B certify.py
$kmb = (Get-Item -LiteralPath 'candidate/output/invsqrt.kmb').FullName.Replace('\','/')
$path = (wsl.exe wslpath -a $kmb).Trim()
wsl.exe --exec env OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 /mnt/d/tri-model-blitz/00-alphaevolve-arena/sota_infra/bin/vqk verify invsqrt $path --threads 1 --shots-per-x 1
```
