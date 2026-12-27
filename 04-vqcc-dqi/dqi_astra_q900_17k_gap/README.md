# DQI on 889 and 900 qubits

**312.344792B at Q = 889** with 331,759.996 charged Toffolis per shot, 332,413 static and 0 errors on 307,200 official shots. The speedup is 78.2451× against the archived Google sample. The zero-error admission rule passed. No upload was made.

The default draw used 1,030.741 fewer Toffolis than the previous 889-qubit source build. The 304.51B, 300B and 295B targets remain open. At this width and zero errors, beating 304.51B still requires more than 8,321.798 fewer Toffolis per shot.

## Unmodified Google verification

Each row covers 102,400 shots per circuit. Error counts give value or scratch errors first and phase-only errors second.

| Salt | T at 889 | Price at 889 | Errors | T at 900 | Price at 900 | Errors |
|---|---:|---:|---:|---:|---:|---:|
| Default | 331,760.033 | 312.344826B | 0 / 0 | 330,221.094 | 318.637260B | 0 / 0 |
| fusion-proof-A | 331,759.953 | 312.344751B | 0 / 0 | 330,221.051 | 318.637219B | 0 / 0 |
| fusion-proof-B | 331,760.003 | 312.344798B | 0 / 0 | 330,221.192 | 318.637355B | 0 / 0 |

The Rust AVX-512 prescreen and the unchanged official verifier agreed on each file, salt, error count, mean, maximum and price. These are 307,200 distinct shots per file. The mean is over three separately priced full draws. The same salt names give different samples because each file hash contributes to the seed. Zero observed errors leave an approximate one-sided 95% upper bound of 9.75 errors per million under the independent-shot model. Exceptional pivots and tail cases remain possible.

The selected circuit is dqi.kmb with SHA-256 `52a43ab6a02f3be98ebf64aa7da2988f72f0447f548f63f841d414cada44e750`. The actual compiler output is stack/local/first.kmb. Results are in results.json, width_stages.csv and receipts/combined. The wider control is stack/ablation/q900.kmb and its receipts are in receipts/combined900.

## What the public numbers support

The sources distinguish M28 at a projected 304.542759B, Aldemir's f49a1192 at 315,579.90 Toffolis and 304.510B, and Lavrentev's e00da566 at 315,398.49 Toffolis. The last mean implies 304.334619B on a clean draw. The parent-to-V23 difference is 17,392.2833 using the published decimals.

| Functional group | Parent charged | M28 ledger | Difference |
|---|---:|---:|---:|
| Extraction and end node | 132,704.042 | 122,342.00 | +10,362.042 |
| Polynomial synthesis | 63,885.945 | 67,361.00 | -3,475.055 |
| Numerator conversion | 91,958.226 | 82,789.00 | +9,169.226 |
| Chien scan | 44,242.561 | 44,162.39 | +80.171 |
| Unallocated between the M28 subtotal and V23 | | | +1,255.900 |
| Parent minus V23 | | | +17,392.283 |

These are analogous groups. The local column accounts for the complete default draw. The M28 ledger mixes one explicit dynamic count with three figures lacking a conditional execution split. An exact V23 stage attribution needs matching stage traces. See METHOD.md and source_history.json for the method, primary passages and limitations.

## What the extra 11 qubits changed

The combined 900-qubit ablation reuses the same arithmetic and the same three salt names. Its cache saved 891 static gates and its wider reciprocals saved 648, for 1,539 fewer static gates. It averaged **330,221.112 Toffolis and 318.637278B** in the unchanged official verifier, with 0 errors on 307,200 shots.

The wider build saved 1,538.884 charged gates against 8,060.130 needed to break even on this new baseline. It costs 6.292486B more. The corresponding break-even for the older Grand Fusion baseline is 8,085.172. The first 900-qubit control cut 1,477 static gates with 4,096 of 4,096 clean Rust checks. The first 889-qubit control had one value error over 307,200 shots.

## Algorithm changes

The combined build reduces static count by 1,011 versus the parent. A three-product terminal map saves 354 across nine sites. The GF(4) phase method saves 560, the new retained-child phase saves 85, zero checks share ten gates with inversions and one additional fresh reciprocal saves two. The full-label Chien selector measured 44,217.811 charged gates on the default draw, down from 44,242.561. The 55- and 56-term conjugate-pair kernels fail the required square identities. A simple whole-point streaming model of the 216-term jet needs at least 909 qubits.

## Reproduction and evidence

Use source.zip and REBUILD.md for a clean build. The source archive includes the Apache-2.0 implementation, upstream notices and the attributed mathematical witness. Official dependencies are external. The companion evidence.zip contains JSON receipts, circuit resource ledgers and the comparison. SHA256SUMS.txt identifies the deliverables.
