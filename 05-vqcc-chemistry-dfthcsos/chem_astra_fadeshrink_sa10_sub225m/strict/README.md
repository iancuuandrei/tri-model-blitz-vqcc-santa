# FeMoCo76o113e full-XOR results

The **3,398 CCX** family scores **250,866,395.29969615** on Google's local dfthcsos verifier. That beats the recorded exp-f229 score by 645,267.17 and the supplied compiler by 5,048,453.71. The ten 4|7 loaders use an Apache-2.0 numerical calibration derived from public text plans. Those plans trace back to netlists. The **3,467 CCX** family scores **253,485,517.90155405** without that calibration. Use this second result when external netlist ancestry is excluded.

Both families were compiled from source. Neither build reads a public KMB. No reference KMB was copied, patched, submitted or uploaded. Neither local result establishes a worldwide rank or a portfolio score.

| Family | 3\|8 | 4\|7 | CCX/pass | Local cost | Evidence |
|---|---:|---:|---:|---:|---|
| Supplied Astra | 1,273 | 2,258 | 3,531 | 255,914,849.01 | Supplied proof and report |
| exp-f229 | 1,247 | 2,168 | 3,415 | 251,511,662.47 | Reference report only |
| [Winner](winner.zip) | 1,217 | 2,181 | **3,398** | **250,866,395.30** | [Receipt](winner.receipt.json) Â· [Proof](winner.proof.json) |
| [Strict](strict.zip) | 1,217 | 2,250 | 3,467 | 253,485,517.90 | [Receipt](strict.receipt.json) Â· [Proof](strict.proof.json) |

The two archives contain only the 16 chemistry files under dfthcsos/. [Source](source.zip) includes the compilers, numerical inputs, licensing, logs and reproduction instructions. [Strict source](strict-source.zip) omits the public calibration and defaults to the strict build. [RESULTS.json](RESULTS.json) ties the measurements to their hashes. [anatomy.csv](anatomy.csv) provides individual loader counts and reference search decisions.

## Where the 116 CCX went

The smaller ten account for 90 of the difference. The other five account for 26. The new winner spends **13 more** than f229 on the ten and **30 fewer** on the five. The improvement over f229 comes from the latter group.

| k | Split | Supplied | f226 | f227 | f228 | f229 | Gap | Strict | Winner |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3+8 | 256 | 244 | 244 | 244 | 244 | 12 | 245 | 245 |
| 1 | 3+8 | 255 | 257 | 251 | 251 | 251 | 4 | 243 | 243 |
| 2 | 4+7 | 227 | 224 | 224 | 224 | 220 | 7 | 227 | 221 |
| 3 | 4+7 | 223 | 219 | 219 | 219 | 214 | 9 | 222 | 216 |
| 4 | 4+7 | 229 | 225 | 225 | 224 | 222 | 7 | 227 | 221 |
| 5 | 3+8 | 255 | 254 | 251 | 251 | 251 | 4 | 243 | 243 |
| 6 | 4+7 | 229 | 224 | 224 | 224 | 219 | 10 | 227 | 221 |
| 7 | 3+8 | 253 | 254 | 251 | 251 | 251 | 2 | 243 | 243 |
| 8 | 4+7 | 227 | 224 | 224 | 224 | 220 | 7 | 227 | 221 |
| 9 | 4+7 | 224 | 218 | 218 | 218 | 213 | 11 | 223 | 215 |
| 10 | 4+7 | 226 | 218 | 218 | 218 | 213 | 13 | 224 | 215 |
| 11 | 3+8 | 254 | 253 | 250 | 250 | 250 | 4 | 243 | 243 |
| 12 | 4+7 | 227 | 224 | 224 | 224 | 220 | 7 | 227 | 221 |
| 13 | 4+7 | 223 | 218 | 218 | 218 | 213 | 10 | 223 | 215 |
| 14 | 4+7 | 223 | 218 | 218 | 218 | 214 | 9 | 223 | 215 |
| **Total** | | **3,531** | **3,474** | **3,459** | **3,458** | **3,415** | **116** | **3,467** | **3,398** |

### Reference architecture

[audit.py](audit.py) read all 55 files from exp-f226 through exp-f229 and src/chemistry in the local acceleratorer-vqcc reference. [audit.json](audit.json) records their hashes, Python function names, reported measurements and per-loader metadata. The four manifest and package pairs agree on all member hashes, the verification reports agree with the counts, and unchanged members have matching hashes across the steps. Earlier experiments supplied the algorithm definitions. The archived experiments depend on a separate Maoxin123 input. They were not rerun here. In particular the 3,415 figure is the archival receipt, not a local replay or independent proof of their files.

* **3+8 reference.** Loader 0 keeps the previous 244-CCX member. For 1, 5, 7 and 11, f226 includes the first group in the initial high-wire encoding. It joins constraints for the next outputs, avoiding three temporary high-product evictions. For low bits x0, x1, x2 and t=x0 x1, f227 injects x0 x2, x1 x2 and t x2 by conjugating a CCX with linear fan-out. The first injection also supplies the linear output contribution. CX propagates the encoded coefficients and resetting a wire clears them. High-only operations require zero added low coefficient where used. The suffix keeps address wires and ten late scratch wires clear. Charging the last group to the same encoding and solving quadratic signs saved 15 CCX across these four loaders.
* **4+7 reference.** Five address monomials with masks 3, 5, 6, 9, 10 replace borrowed sign differences. The compiler retains 77 of 82 original cache products, bringing the live scratch to 82. The omitted zero-based products **77, 78, 79, 80, 81** are the five final point labels. In the compiler's formal indexing these are coordinates 124 through 128. Their form is a point selector times a linear form in earlier wires. The common factor need only agree within the subset being rebased. The input archives do not include the earlier binary operands, so the exact high masks cannot be read from these records alone.
* **f228.** For a selected pivot x0 y, replace selected xi y by (xi XOR x0)y. Change the downstream pivot coefficient to the XOR of all selected coefficients. With retained coefficients u and omitted coefficients v, a block needs uM=v over GF(2). The first block omits one direction, reducing its cost to four switches. Two more blocks cost five each and restoration costs five. Loader 4 alone improves by one.
* **f229.** Shuffle the last two groups, fit the terminal group on scratch only and test subsets kept encoded. With K kept, the price is 19 minus the population count of K. Choose a scratch XOR whose truth table lies in the span of 1, singles and pairs of the address and previously admitted wires. Install the triangular basis with CX and measure in reverse, cancelling each coefficient by conditional NEG, Z and CZ. Reject a stalled basis. This saved 43. The reference fan-out routine uses target-to-target CX. Our stricter proof excludes every such control, even a cancelling pair.

| k | f229 batches before termination | Basis mask | Keep | Trial | Switches |
|---:|---|---:|---:|---:|---:|
| 2 | 3, 38, 44, 38 | 29 | 29 | 86 | 15 |
| 3 | 3, 39, 44, 32 | 3 | 31 | 0 | 14 |
| 4 | 3, 39, 44, 37 | 13 | 17 | 21 | 17 |
| 6 | 3, 40, 44, 36 | 12 | 31 | 4 | 14 |
| 8 | 3, 39, 44, 37 | 23 | 29 | 22 | 15 |
| 9 | 2, 35, 44, 36 | 10 | 31 | 31 | 14 |
| 10 | 1, 43, 43, 30 | 26 | 31 | 0 | 14 |
| 12 | 3, 39, 43, 38 | 11 | 15 | 1 | 15 |
| 13 | 1, 37, 44, 35 | 1 | 31 | 104 | 14 |
| 14 | 1, 35, 44, 37 | 8 | 15 | 9 | 15 |

### New 3+8 synthesis

The five loaders use only the angle table. The construction in [solve143.py](solve143.py) needs **143 bank ANDs + 4 low ANDs + 96 output ANDs**. Loader 0 needs two extra sign products. No public controls or schedules are used in this path.

1. For a=8h+l, remove the pure row and column of the mixed table, leaving seven low coordinates per output. A product (y(l)+A(h))(z(l)+B(h)) with output fan c supplies the two mixed features câŠ—y and câŠ—z. The 151 complete nonreference banks span 151 of the 210 coordinates. In [relation.cc](relation.cc), start with 14 equations in their 59-dimensional annihilator. A new equation keeps a candidate plane when both syndromes vanish. Its survival indicator is one quarter of 1 plus the three Walsh characters at the two syndromes and their XOR. Search successively up to 18 equations and select 96 independent pairs spanning 192 dimensions. Recover the two high vectors by elimination for every bank. Reconstruct the partial bank on its two nonreference low points.
2. Bank 152 contributes only l=0,1,2. [pad.py](pad.py) imposes a common parity on all 32 five-bit functions, the other three high bits and the two mixed sections of every independent output. This leaves 57 dimensions after fixing the final parity coordinate. The extra pure high term AB from each product makes the 30 l=0 residuals quadratic in that parity. [pad.cc](pad.cc) checks them together by updating all 30 bits in Gray order. Verify each returned parity and resolve the final bank coefficients. The resulting high span has dimension 152 including the constant and eight address bits. Its 143 extra directions are generated exactly once, attaining the dimension bound for these covers.
3. [subalgebra.cc](subalgebra.cc) fixes outer factors a,b, then searches over functions x,y of the five low bank bits. In (a+x)(b+y), xy already lies in the five-bit algebra. Solving modulo this algebra is linear. Target the first 27 output planes. [narrow.cc](narrow.cc) removes four scaffold directions, constraining both control vectors and checking the remaining quadratic residues after restriction. The first window costs 22 scaffold and 54 directed creations.
4. [finish.cc](finish.cc) schedules the remaining 67 creations and appends four quadratic functions as deferred demands. These four need not occupy the first window. They generate a terminal tower of quadratic signs that permits exact HMR erasure. The zero-fan dummy demands in the planner create no output gates. A dedicated clean temporary supplies fan-out.

### New 4+7 synthesis

The **winner** reads [spaces.json](spaces.json). Each calibration consists of two canonical binary subspaces over the 1,219 addresses and one 77-bit high projection. They were calculated from Jake D'Amico's Apache-2.0 text plans of Aaron Flouro's team, which were extracted from public netlists. The [NOTICE](NOTICE) preserves attribution. The source archive includes neither those plans nor any external circuit. This provenance is why a separate strict result is reported.

[spaces.py](spaces.py) finds the three exceptional low columns from the cache space. Outside them the product controls separate into a low function and a bank function. A mixed cache product of the form (X+Î´p)(Y+Î´q) reveals Y at p and X at q. Solve these restrictions and test the pure high product in the remaining high span. The cache uses 11 low, 44 or 47 pure high, 24 or 21 mixed products, and eight point labels. Only two labels stay resident.

[recover.py](recover.py) projects the augmented numerical space onto the 12 remaining low coordinates and finds rank-two components by intersecting the kernels of random low contractions. For each, the two mixed vectors determine the opposite high vectors. Point-by-point lifts complete the controls. For rank one, enumerate lifts of the fixed side and solve linearly for its partner. One high projection seeds the rank-zero equation. The actual local 35-bit table determines all output coefficients and point residuals.

The live register has 81 scratch wires plus 11 address bits. The 82nd scratch wire stays free for fan-out. [compose.py](compose.py) stores six omitted point coordinates as XORs into this register. At each change, it solves for the other factor only on the active point, requiring zero response on the pivot direction. The final encoding leaves every address unmodified. [erase.cc](erase.cc) screened **194,859 shuffled orders** including **5,001 feasible terminal systems per loader**. After twelve complete bases, non-improving trials may stop their closure check at rank 37. Only complete bases were eligible for emission. Each selected loader spends 81 resident products, 5+6+6 updates and 117, 118 or 123 output products. The exact schedules are in [stats.json](numeric/plans/stats.json). These are measured results for this construction, without a claim of global optimality.

The **strict** build uses the same 3+8 compiler and the local C-4 plans from Neon. [c4.py](c4.py) executes their mathematical forms, checks every change against exact zero incoming amplitude, and rebuilds each dependent delta. This changes 1,347 of 91,425 words. The supplied 1,043-edit and 1,065-edit candidates are also checked in [gauge.json](gauge.json). There are 2,315 zero-amplitude positions in the guarded table. The quoted 1,043 is a count of edits in a particular seed. We never splice incompatible neighbouring deltas. The supplied C-4, holes, last-block, meet and chronological methods inform these alternatives. Their savings cannot simply be summed on the same loader.

## Gauge and verification

With the tree root fixed, each row has 74 freely chosen internal radius signs. For each edge, let a be the incoming sign XOR the sine child's sign and b the incoming sign XOR the cosine child's sign. The new integer word is ((âˆ’1)^(a XOR b) w + 64 b) modulo 128. Each transformed child then has its prescribed sign, and every leaf is unchanged. [gauge.py](gauge.py) checks all 512 local cases and tests the 74 individual sign choices plus twelve random per-row assignments. The maximum floating-point vector deviation was 8.89eâˆ’16. The best observed mixed-rank sum tied 385. Neither final family needed a sign change. The proof covers the symmetry. The compression search sampled 86 assignments out of the available sign space.

* Google's local verifier independently passed 78,016 shots on each of the empty salt, fe76-source-xor-a and fe76-source-xor-b for each final family. Each total of **234,048** excludes the kickmix-engine prescreen. The warm-cache prescreen used one thread and matched each final score and canonical digest. [Official inputs](official-inputs.json) identify the original verifier. Its SHA-256 is 0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d. The private RAM copy was compared byte for byte before running the unmodified code.
* The winner has 666,672 operations and reaction depth 1,246. All 15 loaders use 128 qubits, zero word controls and zero Z_POW. The proof carries 1,219 valid addresses and 35 independent incoming word variables. Every scratch wire returns to zero and selection is restored. Each of the 3,220 HMR outcomes has a vanishing phase coefficient on the entire domain. Addresses 1,219 to 2,047 are outside the contract.
* [verify_all.py](verify_all.py) checks the archives independently, treating words and address values in separate arrays. It rejects eight mutations per loader per family, including a removed nonzero correction, an inserted conditional sign and a cancelling pair of word controls. [Negative results](exhaustive-negative.json) record 240 rejections.
* The measured winner errors are 19.999999989600576 and 19.999993924079126 mHa. The one-body margin is about 1.04eâˆ’11 Ha. Portability to an untested numerical stack is unknown. The reference Î»_eff is 46.862092554506326. Here Î»_eff is 46.862097009445804. At 405 qubits and 6,422 heuristic Toffolis the score is Î»_eff Ã— (6422 + 2C) Ã— 405. A further 181 CCX would reach 3,217 and 243,995,943.26, below the rounded 243.996M threshold. A stricter 243,995,920 target requires 3,216 or less.

## Reproduction

Use an empty extraction of [source.zip](source.zip), WSL2, g++ with C++20 and the original competition installation. Set PROJECT to the absolute Linux path of 04-google-quantum-vqcc and VQ_PYTHON to a Python 3.13 environment with NumPy's bitwise_count. The independent replays used NumPy 2.3.5. Google kickmix is loaded from the official data root. The optional engine prescreen needs kickmix-engine on PATH and may use a local copy of its warm FCIDUMP cache under .cache/engine/fcidump. No compiler reads a submitted KMB.

- Run `bash rebuild.sh solve` for the calibrated winner. It compiles the native solvers, derives the point controls, runs the closure search, fits all 3+8 planes, emits all 16 files, proves them and compares their hashes with the admitted receipt.
- Run `bash rebuild.sh strict` for the independent C-4 alternative. Its inputs include the local C-4 plan texts. It skips the external calibration entirely.
- Run `bash rebuild.sh all` for both. Use `bash rebuild.sh admit` to repeat winner synthesis and full admission. The full source bundle supports both modes. In the strict-only bundle use the strict mode. Run sequentially with at most three CPUs. Each solver is single-threaded. Keep Python assertions enabled.
- [Winner replay](replay/rebuilt.rebuild.json) and [strict replay](replay-strict/rebuilt-strict.rebuild.json) record all 16 SHA-256 matches per family. The fresh source inputs contained no emitted winner plans, circuit binaries or compiled libraries. The working directories also contain earlier milestones. The receipts above identify the final artifacts.

No Kaggle upload was made. No score for a simultaneous three-benchmark submission was measured.
