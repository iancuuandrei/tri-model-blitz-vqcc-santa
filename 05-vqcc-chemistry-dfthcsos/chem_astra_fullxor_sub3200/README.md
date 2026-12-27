# Real FeMoCo76o113e full-XOR loader search

**256,674,014.98207676, 3,551 CCX per pass.** Google's unmodified local dfthcsos verifier passed all three salts in WSL2. The 3,414 and 3,216 targets remain unmet. No competition upload was made.

The chemistry-only submission is [best.zip](best.zip). Its 16 members are listed in [best.receipt.json](best.receipt.json) with their SHA-256 digests. The circuit proofs, ranks, costs and hashes are in [RESULTS.json](RESULTS.json). [source.zip](source.zip) contains the generator, numerical seed, intermediate source plans, licenses, and verification records. It contains no KMB or compiled code. [SHA256SUMS.txt](SHA256SUMS.txt) covers both archives and the extracted family.

## Admission

| Salt | Shots | Score | Result |
|---|---:|---:|---|
| Empty string | 78,016 | 256,674,014.98207676 | PASS |
| fe76-source-xor-a | 78,016 | 256,674,014.98207676 | PASS |
| fe76-source-xor-b | 78,016 | 256,674,014.98207676 | PASS |

All 234,048 shots used the same canonical submission digest `b1be50425f65e1f0f90eb640f4dd5daaa51d3b48575193ac9fa9fb099051797b`. Each call to the original verifier loaded the reference independently. The [hash manifest](official-inputs.json) covers the original verifier modules, kickmix, FCIDUMP and fixed shifts. The WSL wrapper copies these files byte for byte into a private, process-scoped tmpfs under the working directory. The verification module hash is `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d`.

* Shape (9,127,45), 76 orbitals, J = 5, seven-bit words, 11 selection bits, 35 persistent word bits. Q = 405. The heuristic contributes 6,422 Toffolis. The two loader passes contribute 7,102, giving 13,524 total. The family has 669,827 operations and reaction depth 2,025.
* The verifier returned 19.999999989600527 and 19.99999392407913 mHa for the one- and two-body errors, λ_eff = 46.862097009445804, Λ = 282.43169232694913 and E_gap = 3.9148980495810974 Ha. The one-body margin is about 1.04 × 10⁻¹¹ Ha. Numerical portability to another LAPACK build is untested.
* Every newly emitted KMB was read back for [symbolic verification](best.proof.json). The state model tracks 1,219 truth-table entries plus 35 independent incoming-word variables. No word qubit is a control, including for CX, and no Z_POW occurs. Measurement targets are scratch only. Each distinct HMR result has its own phase coefficient. All 3,501 coefficients vanish on every contractual address. The output identity includes the original address, zero scratch and XOR with each specified batch delta for every incoming word. Addresses 1,219 through 2,047 are outside the contract.
* [Six negative controls](best.negative.json) were rejected, including a pair of canceling word-controlled gates. [The qhdl audit](best.qhdl.json) covers retain, measure-out, measure-first and recolouring for all 15 files. It found zero static Toffoli savings. Every recolouring had the same width, passed the equivalence check and passed the independent full-XOR checker.

## CCX breakdown

| k | Starting CCX | Final CCX | Width | Cache / window | Output products |
|---:|---:|---:|---:|---:|---:|
| 0 | 262 | 260 | 128 | 4 + 157 | 99 |
| 1 | 260 | 256 | 128 | 4 + 155 | 97 |
| 2 | 234 | 227 | 126 | 11 + 68 | 148 |
| 3 | 232 | 224 | 126 | 11 + 68 | 145 |
| 4 | 235 | 229 | 126 | 11 + 68 | 150 |
| 5 | 260 | 258 | 128 | 4 + 157 | 97 |
| 6 | 236 | 229 | 126 | 11 + 68 | 150 |
| 7 | 262 | 257 | 128 | 4 + 157 | 96 |
| 8 | 235 | 227 | 126 | 11 + 68 | 148 |
| 9 | 232 | 224 | 126 | 11 + 68 | 145 |
| 10 | 232 | 228 | 126 | 11 + 68 | 149 |
| 11 | 263 | 257 | 128 | 4 + 156 | 97 |
| 12 | 235 | 227 | 126 | 11 + 68 | 148 |
| 13 | 232 | 224 | 126 | 11 + 68 | 145 |
| 14 | 232 | 224 | 126 | 11 + 68 | 145 |
| **Total** | **3,642** | **3,551** | **128 max** | | |

The improvement is 91 CCX per pass and 3,454,205.170566231 score points. At this λ_eff and Q, each CCX per pass costs 37,958.298577651105 points. Reaching 3,414 requires 137 more cuts. Reaching the requested 3,216 requires 335. The rounded 243.996M threshold would allow 3,217 but the exact reference of 243,995,920.04753435 requires 3,216.

## Compiler and limits

The numerical starting point is the supplied guarded archive. Attribution is in [NOTICE](NOTICE) and [provenance.json](provenance.json). The initial circuit inputs were generated locally from its angle words. No externally precompiled circuit or extracted public plan was used. The output retains the original tree, U, W and offset arrays. It changes 1,043 words only where the incoming tree amplitude is zero. The largest observed absolute change in any decoded component was 3.56 × 10⁻¹⁶.

Ten loaders use the new 4|7 planner. The low basis needs 11 ANDs. A parity hyperplane V containing the last-bank coordinate lets the high cache omit one direction. The planner solves the first three contractual low cells of that bank and uses the rest as padding. It finds 68 independent high products orthogonal to V. For a fixed binary relation space the GF(2¹⁶) Lovász rank oracle is randomized. Its pairing is checked over GF(2) by explicit reconstruction. The outer search over relation spaces, order, and dead-cell assignments is heuristic.

The solver enumerates possible last-row syndromes to find enough paired low features. Changing a feature within its fan-out updates the high controls by the inverse basis transformation. This preserves the mixed tensor while changing the parity of the pure bank residual. The search closes the missing V coordinate separately for each group. Earlier products can also serve later outputs. The last groups use simultaneous column and row constraints, with a third row selected from the nullspace of the first five blocks. On odd-dimensional groups an extra feature provides a linear system for the missing bank parities. The chosen loader 9 solution eliminates two low directions jointly. The selection step keeps adjacent dependent deltas together.

The five remaining loaders use a 3|8 sliding window. The scheduler retains dense quadratic combinations so scratch can be erased using conditional quadratic sign repairs. It refits the linear layer after rescheduling. The emitter computes fan-out products on a clean scratch wire and measures them while both control forms remain live. Relative to the starting family this costs more measurements and increases reaction depth from 1,245 to 2,025.

The five fixed 3|8 covers each require 144 independent high directions beyond the free bank bits and constant. They currently create 782 high products in total. With those covers and all ten 4|7 loaders fixed, even an ideal schedule creating only 720 high products would give 3,489 CCX. This conditional count says nothing about alternative decompositions. Hitting 3,414 also requires a change to the covers or the numerical encoding.

[Gauge tests](gauges.json) found a sum of 385 mixed-output ranks on complete banks. Re-encoding every word with bit 6 equal to bit 5 preserved decoded vectors up to sign and raised this to 449. All 24 arbitrary within-factor shuffles and 24 factor permutations tested gave 455. Permuting complete banks within a factor preserved 385. None of the 564 tested commuting edge swaps lowered it. A [discrete parity trial](planted.json) reduced the last rank from 23 to 22. After a projected W refit the errors were 38.6295 and 21.2560 mHa, so the trial was excluded. These are finite screens.

## Replay in WSL2

Use a fresh extraction two levels under the VQCC root, alongside the original run. The scripts need the installed official data, kickmix, g++, Python 3.13, NumPy with bitwise_count and SciPy. Set VQ_PYTHON if the default local interpreter differs. Run with Python assertions enabled. The wrapper limits affinity to CPUs 10 through 12 and sets numerical libraries to one thread. Use CPUS=10 for single-core affinity.

```bash
bash replay.sh emit
bash replay.sh solve
bash replay.sh rebuild
bash replay.sh screens
```

The first command serializes the final plans and reruns the proofs, three official salts and qhdl checks. The second runs the solvers starting with the locally generated 3|8 seed plans and compares each final plan and numerical array. The third rebuilds those initial plans from the supplied guarded NPZ using the vendored C++ sources and repeats synthesis and verification. The last command reruns the gauge and planted-relation screens. It reads the local numerical reference or reconstructs it from the official data.

The initial 3|8 seed generation ran under WSL2. The accepted plan search also ran with a Windows build of the parity solver. An independent WSL2 [solver replay](rebuild-check.log) matched all 15 plans and all numerical entries. [The serialization check](regeneration.json) compared all 16 regenerated members byte for byte against the accepted ZIP. The single combined rebuild command was not run a second time from a fresh extraction. The output archive is specific to dfthcsos. Google data and runtime files are not redistributed.
