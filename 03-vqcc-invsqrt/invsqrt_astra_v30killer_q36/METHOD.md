# Q36 inverse square root, n_p = 10

**The circuit passes the full numerical screen. It misses the cost target.** The two-thread local vqk score is **64,708.19741222**, compared with the supplied 68,838.58 baseline, the 62,965.17 official-verification trigger and the 58,597.44 public comparator. No official three-salt score exists for this digest. No upload was made.

- The 22 input bits encode integers from 1 through 3,133,452. All scratch must return to zero. The requested phase is 1/√x in turns, with relative tolerance 2⁻²⁴.
- The released circuit has 36 physical qubits and 22,135 operations. It used 1559.995365813805 measured Toffoli-like gates per shot. The all-branch expectation is 1560.
- The circuit uses 33 arbitrary rotations costing 236.4545623035 Toffoli equivalents and four direct T gates costing one additional equivalent. The expected score is 64,708.36424292. The one-shot-per-input draw differs because carry repairs depend on measurement outcomes.
- The screen covered 3,133,452 inputs with 0 failed shots. The worst error fraction of tolerance is 0.9998310336128 at x = 12. The minimum absolute slack is 53,630,208 units of 2⁻⁶⁴ turn at x = 355,827.

## Directional ledger

These are expected product charges after simplification. Each division includes residue recovery. The scale row joins the early scale encoder and its inverse with all terminal operations. The endpoint itself is counted once in the forward column. The frontier columns come from the supplied forensic report, whose cut points were inferred. The baseline uses the stage sums supplied in the task. The supplied 46 plus 49.5 split for NORM differs from the baseline source's 51 plus 44.5 and yields the same total.

| Stage | Baseline | Forward | Reverse | Build | Frontier | Δ from baseline | Excess over frontier |
|---|---:|---:|---:|---:|---:|---:|---:|
| NORM | 95.5 | 51 | 43.5 | 94.5 | 83.78125 | -1 | 10.71875 |
| ROOT | 70 | 35 | 35 | 70 | 70 | 0 | 0 |
| CENTRE | 18 | 9 | 9 | 18 | 18 | 0 | 0 |
| DIV1 | 342.5 | 150 | 183 | 333 | 332.5 | -9.5 | 0.5 |
| DIV2 | 257.5 | 122 | 133.5 | 255.5 | 241 | -2 | 14.5 |
| H1 | 213 | 64 | 89.75 | 153.75 | 120 | -59.25 | 33.75 |
| MAIN | 448 | 192 | 249.75 | 441.75 | 397.375 | -6.25 | 44.375 |
| END + scale | 232 | 172.5 | 21 | 193.5 | 126 | -38.5 | 67.5 |
| Total | 1676.5 | 795.5 | 764.5 | 1560 | 1388.65625 | −116.5 | 171.34375 |

The largest remaining excesses are 67.5 for END plus scale, 44.375 for MAIN and 33.75 for H1. The endpoint alone spends 11 on digit extraction, 16 on class recovery, 120 on routing and phase operations, 2 on class restoration and 21.5 on digit restoration. The early scale encoder and inverse add 23. With the released rotation and T charges, beating 57,800 requires fewer than 1368.100993 expected products. Even 1,375 with 232.23 rotation equivalents would cost 57,860.28 before any direct T charge.

## What was synthesized

The implementation adapts the Apache-2.0 continued-root fusion compiler and its local 64,960 successor. The source archive includes attribution and the license texts. No competitor KMB, KMX, gate stream or precomputed input tables are in the synthesis path. A restricted interval enumeration and PySAT generate the three differential frame decisions and four-product exit decision. Recursive affine partitions with quadratic interpolation handle digit reconstruction and the upper carry. A separate solver derives the lift from signed arithmetic. The carry scheduler constructs checkpoint schedules locally and searches for valid spill orders when the elementary partition fails. All scale projections are fitted in the build. The upper scale flag and the low class adjustments are repaid at earlier cuts of the inverse.

H1 evaluates a five-addend signed square with pair cutoff 13, a four-bit midpoint cube, offset −4 and a parity slot. The endpoint shares a product between neighboring high controls in each of two residue lanes. A reversible shear implements two-product decisions with a dirty destination. This implementation still pays for low digit selection, high routing and reconstruction. It did not realize the requested 126-product combined endpoint. The exact pass compares all affine suggestions against every legal input before accepting them. It removed 12 product gates. The fuller stage detail is in [build.json](output/build.json).

## Precision and taper experiments

The live full-domain LP used integer angle separation and an explicit realizable orientation. The denser cutoff-14, five-bit cube, offset −2 arithmetic admitted 33 rotations at 231.6617877 equivalents. Removing the lowest rotation increased the charge to 234.9576409 with the early scale steering. That alternative was a numerical trial only. The 224.5459 figure in the supplied report uses a different, fifth-order arithmetic map and lacks a costed reversible producer here. The selected cutoff-13 arithmetic gave a negative free-intercept margin in the tested 32-rotation fiber. The 232.23 figure is not the measured charge of this build.

The integer continuation sweep reproduced all original P values before trying alternative tapers. On the denser arithmetic, replacing the last four DIV1 multiplexers and the last DIV2 multiplexer by nearest-digit choices gave a relaxed margin near 31.0 million units. The same search on the emitted correction lost feasibility on the single DIV1 changes tested. In DIV2 the two final nearest-digit changes left a relaxed margin of about 17.5 million. The resulting angle penalty would exceed the six-product saving. These are local search results. They are not lower bounds on other arithmetic designs. Research drivers are in the surrounding workspace and are not generator inputs.

## Verification and provenance

1. [vqk](output/vqk.json) ran with two threads and one shot per x. [Kickmix](output/roundtrip.json) parsed the text and binary as equal and reproduced the KMB bytes. The external runtime and verifier hashes matched the pinned values. That check did not run the Google scoring program.
2. The independent [measurement proof](output/measurement_proof.json) processed all 3,133,452 rows and 1,301 measurements. It checked 248 local assignments across 103 conditional groups with at most 2 external bits per group. It verifies all branches by coefficient cancellation for the remaining independent signs, with 0 residuals and no differing data branches. It also checked the exact 64-bit phase and all 33 arbitrary controls. [Negative controls](output/proof_controls.json) detected both an altered phase repair and a dirty output qubit.
3. [Source rebuild](rebuild_receipt.json) from a new extraction of [source.zip](source.zip) verified 73 archive members. The raw KMX, optimized KMX, KMB, build ledger, synthesized programs, class orders and LP result reproduced byte for byte. The independent proof was repeated. See [SHA-256 digests](SHA256SUMS).
4. The local strict ledger supports L, G, X and O for this component. V remains unmet. The official gate was conditional on beating 62,965.17, and no official salt was run. There is no claim of cash-prize eligibility.

## Offline reproduction

Use the Windows environment documented in [the extracted instructions](rebuild/README.txt). In an empty directory extracted from source.zip, run `python -I -B -u generate.py`. The process compiles its own numerical helper and regenerates all intermediate data. To repeat the independent external screen use `vqk verify invsqrt output/invsqrt.kmb --threads 2 --shots-per-x 1`.

| Artifact | SHA-256 |
|---|---|
| [Circuit](output/invsqrt.kmb) | `80dd17a917462e433c2d192945adcb512bb972f1c8e50cd087036f228e285f29` |
| [Text](output/invsqrt.kmx) | `8cdc1a264532d2a8f6366564308b2eb8f99eb31f09da903397074029a4af1c4d` |
| [Source](source.zip) | `b2c8004d8253dbdbe57726b6c977f273d93ab179c7b0260e60e87b192cde6430` |
