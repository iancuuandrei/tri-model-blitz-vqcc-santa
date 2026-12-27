# DQI multiplication search and verified Kickmix primitives

**No unrestricted improvement was found.** The shortest verified decompositions in this experiment remain 14, 42, 17 and 33 terms. The four-independent-input product sum still costs 84 Toffoli gates. The 80-gate variant computes a different function on general inputs. No DQI score was measured and no submission was made.

This directory uses the request's A1–A4 labels. The local maoxin123 ledger orders the same targets differently. The search used locally reconstructed CRT, elliptic, tower and genus-two seed pools. The source of the challenge is the [local falsification ledger](../../../00-alphaevolve-arena/research/kaggle_public_sota/vqcc_qcc-33-795-open-challenge-falsification-ledger.md). The [local multiplier function](../../../00-alphaevolve-arena/research/sota_repos/google-vqcc-compilers/src/gf2_tower12.py#L132) describes the 42-CCX baseline. The header in that file also describes an older 54-CCX construction. Counts here are direct gate counts from our own emitted primitives.

## Results

| Request | Ledger | Field over base | Goal | Best terms found | Binary CCX | Main transitions | Extra genus-two transitions |
|---|---|---|---:|---:|---:|---:|---:|
| A1 | A2 | GF(4⁶) over GF(4) | 13 | 14 | 42 | 650,000,000 | 70,000,000 |
| A2 | A4 | GF(2¹²) over GF(2) | 41 | 42 | 42 | 650,000,000 | — |
| A3 | A1 | GF(8⁸) over GF(8) | 16 | 17 | 102 | 550,000,000 | 140,000,000 |
| A4 | A3 | GF(4¹²) over GF(4) | 32 | 33 | 99 | 550,000,000 | 140,000,000 |

The 17-term GF(8) lift costs 102 CCX. The cheaper 24-bit construction is the 33-term GF(4) lift. The genus-two A1 seed starts at 15 terms. Its separate search did not improve that count.

Independent-input dot searches used another 160,000,000 binary moves, 170,000,000 over GF(4) and 100,000,000 over GF(8). Their best lengths were 84, 28 and 14 respectively, all equivalent to 84 binary products.

The ten main logs report **3,180,000,000 accepted moves** across 5,000,877 restarts. These comprise 2,683,113,018 flips, 224,430,650 plus transitions, 31,634,496 explicit splits, 235,372,958 pair merges and 5,448,878 linear reductions. A split followed by a flip counts as those two separate algebraic operations. Rejected proposals and smoke tests are excluded. The graph code performed 31,836 full tensor and adjacency audits during the main runs. These are counts of operations, and visits can repeat.

**Restricted exclusions.** The finite searches exclude symmetric decompositions at the four targets whose projective set of input forms is stable under the base-field Frobenius or its scalar twists. A separate inverse-slice check excludes the 11-term binary two-product dot over GF(8) and the 16-term one over GF(16). These claims concern specific families. Arbitrary asymmetric formulas, symmetric supports without the imposed symmetry, mixed evaluation schemes and general nonlinear circuits remain open. See [derivations and finite checks](DERIVATIONS.md).

## Primitive interfaces

Each entry in [primitives](primitives) has both KMX and KMB encodings. Each circuit preserves all input bits and XORs the indicated quantity into arbitrary initial output bits. The gate set is CX and CCX only. Every register is little-endian. The count excludes no cleanup gates. The [manifest](primitives/manifest.json) records widths, gate counts and digests.

| Name | Operation accumulated | CCX | CX | Interface qubits |
|---|---|---:|---:|---:|
| [mul12_gf4](primitives/mul12_gf4.kmb) | a b | 42 | 435 | 36 |
| [mul12](primitives/mul12.kmb) | a b | 42 | 487 | 36 |
| [mul24](primitives/mul24.kmb) | a b | 99 | 2,586 | 72 |
| [mul24_gf8](primitives/mul24_gf8.kmb) | a b | 102 | 2,705 | 72 |
| [mul12_and_square](primitives/mul12_and_square.kmb) | a b and a², separate outputs | 42 | 522 | 48 |
| [mul12_reltrace64](primitives/mul12_reltrace64.kmb) | a b + (a b)⁶⁴ | 30 | 309 | 36 |
| [mul12_trace0](primitives/mul12_trace0.kmb) | P(a) P(b) | 40 | 451 | 36 |
| [dot12](primitives/dot12.kmb) | a b + c d | 84 | 834 | 60 |
| [dot12_trace0](primitives/dot12_trace0.kmb) | P(a) P(b) + P(c) P(d) | 80 | 726 | 60 |

- The 12-bit field K uses modulus 0x1053 and primitive element 2. Ordinary 12-bit products use q0–11 for a, q12–23 for b, q24–35 for the accumulator and optionally q36–47 for the square accumulator.
- The dot primitives use **a, c, b, d, accumulator** in that order, each 12 bits. This groups (a,c) on the left and (b,d) on the right.
- The 24-bit field uses K[Y]/(Y² + Y + 2048). A word is lo + Y hi with 12 bits per half. The three 24-bit registers occupy q0–23, q24–47 and q48–71. A decoder using another extension convention needs a basis conversion.
- The absolute binary trace in this K basis is bit 11. P(x) = x + 2048 Tr(x) clears that bit. The projected circuits agree with ordinary multiplication when the corresponding inputs have zero trace. For example, with a = 2048, b = 1 and c = d = 0, the projected output is zero while the ordinary sum is 2048. Using the 80-CCX circuit in place of a general four-input dot would be incorrect.
- The relative trace circuit writes the element in K coordinates. Its top output bit is always unchanged, so Kickmix reports a touched width of 35 on the 36-bit interface.
- Squaring is binary-linear. The extra square output uses 35 CX and zero additional CCX. Projecting the joint output back onto a b would recover any putative cheaper multiplier.

## Verification and reproduction

[Summary](results/summary.json) · [all factor lists](results/verified_tensors.json) · [all-pairs CSV](results/all_pairs.csv) · [official Kickmix replay](results/kickmix.json) · [positive and negative controls](results/controls.json)

1. All 217 retained factor files passed exact tensor checks. These include 131 mul12, 65 mul24, 18 full dot and 3 small dot files. Several files represent basis conversions or repeated samples. Equal-rank intermediates are sampled. Every saved improved result goes through full verification.
2. [all_pairs.cpp](all_pairs.cpp) used independent binary polynomial long division as reference and evaluated every one of the 16,777,216 input pairs for each of the 131 mul12 files. No mismatches were found.
3. [emit.py](emit.py) checks all bilinear coefficients, both Kickmix serializations and exact Boolean polynomials for every serialized output and preserved input wire. This also proves accumulator behavior and checks the square's linear component.
4. [simulate.py](simulate.py) loads the actual KMB files in the local competition Kickmix extension. Five 12-bit, two-input circuits each passed all 16,777,216 pairs with varying initial accumulators. Each 24-bit multiplier passed 8,192 simulations, and each four-input dot passed 131,072. Their exact tensor and symbolic checks cover the remaining inputs algebraically. Neither 48-input-bit family was exhaustively simulated.
5. [checks.py](checks.py) recovered deliberately split schemes for all four fields. The tests rejected a deleted CCX and a corrupted tensor and included positive support tests. No whole-decoder verifier was run.

From this directory in WSL2, run `bash run.sh all` for a rebuild, seed generation, search, symmetry tests and verification. Use `bash run.sh verify` for verification of existing results, or `bash run.sh symmetry` for the finite searches alone. `bash run.sh build`, `seeds`, `smoke` and `search` are individual stages. Compilation requires C++20 with AVX-512F and BMI2. The recorded search used WSL2 g++ 15.2, -O3 and -march=native on the AMD Ryzen 9 9955HX. The script runs at most three single-threaded search processes. It uses the existing project virtual environment and the competition's Kickmix module via [env.sh](env.sh). Temporaries and generated files stay in this directory.

The graph logs contain exact seeds, restart frequencies, transition counts, timings and audit counts. The files named sample contain changed equal-rank schemes. The hardware-specific executables are rebuildable. No full decoder cost can be inferred without checking call sites, register layouts and the complete verifier.

The local evidence archive contains the sources, the nine pairs of circuits, inputs, logs and SHA256SUMS. It excludes machine-specific binaries, temporary files, the external virtual environment and the competition's Kickmix library. Rebuild the binaries with `bash run.sh build` after extraction into the same project layout. Run `python -B pack.py` here to update the archive from a verified run.
