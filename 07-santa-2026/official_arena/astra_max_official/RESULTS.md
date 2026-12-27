# Santa 2026 calculator results

Local scored replay used **158,839 instructions**. It saved 59,064 (27.11%) against the supplied fused submission, improving 959 rows and regressing 0.

The differences from the supplied 123,796 notebook and 118,811 leader are +35,043 and +40,028. Lower wins. These comparison points came from the task. No Kaggle upload or live ranking is implied.

All 1,000 sample IDs matched. The largest program used 322 of 4,096 instructions and the largest decoded UTF-8 program used 4,649 of 131,072 bytes. The highest register index was 47. The replay checks every instruction, including any after full coverage.

## Official instruction accounting

The 26,902 requested values include four already in initial registers. That leaves 26,898 mandatory first writes and 131,941 other instructions. The independent and mixed groups account for 98,503 instructions (62.0%).

| Inferred family | Rows | First writes | Other writes | Add | Subtract | Multiply | Divide | Total | Saved |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| independent | 242 | 6,809 | 46,905 | 18,617 | 13,611 | 20,792 | 694 | 53,714 | 21,702 |
| mixed | 251 | 6,621 | 38,168 | 14,110 | 11,526 | 18,530 | 623 | 44,789 | 17,355 |
| multiplicative | 214 | 5,953 | 17,255 | 8,172 | 6,174 | 8,232 | 630 | 23,208 | 5,344 |
| shared | 277 | 7,474 | 29,597 | 12,289 | 9,575 | 14,125 | 1,082 | 37,071 | 14,663 |
| tiny | 16 | 41 | 16 | 35 | 5 | 6 | 11 | 57 | 0 |

Only practice has family and tier labels. The rules use target counts, starting values, decimal bands, smoothness and clustering, then compare ambiguous cases with scaled practice neighbors. They matched 193 of 200 practice families when excluding the queried row from its neighbors. Rules and thresholds were developed on this same practice set. This diagnostic cannot certify official family labels.

The ledger reports adjacent low-order finite differences, exact arithmetic and geometric triples, simple recurrence and small-affine matches, smoothness through 97, repeated differences, common factors, decimal bands and the largest same-residue count over a fixed list of moduli. A modular concentration alone does not establish a generator. Bits per operation divides the sum of target bit widths by program length. This descriptive ratio does not estimate entropy.

## Practice labels and bounds

| Practice family | Rows | Instructions | Lower bound | Excess |
|---|---:|---:|---:|---:|
| independent | 45 | 11,007 | 1,307 | 9,700 |
| mixed | 48 | 9,739 | 1,356 | 8,383 |
| multiplicative | 40 | 4,551 | 1,161 | 3,390 |
| shared | 51 | 7,137 | 1,428 | 5,709 |
| tiny | 16 | 50 | 36 | 14 |
| Total | 200 | 32,484 | 5,288 | 27,196 |

The supplied lower bound counts missing targets. The tiny search is exact over available-value sets, so some optimal lengths exceed that bound. The larger searches are heuristic. No optimality claim applies to their scores.

## Ten most expensive official rows

| ID | Inferred family | Targets | Maximum bits | Instructions | Saved |
|---|---|---:|---:|---:|---:|
| scored_0183 | independent | 32 | 60 | 322 | 133 |
| scored_0450 | independent | 32 | 60 | 321 | 128 |
| scored_0069 | independent | 32 | 60 | 320 | 136 |
| scored_0321 | independent | 32 | 60 | 319 | 129 |
| scored_0051 | independent | 32 | 60 | 318 | 137 |
| scored_0269 | independent | 32 | 60 | 318 | 143 |
| scored_0744 | independent | 32 | 60 | 318 | 140 |
| scored_0762 | independent | 31 | 60 | 318 | 124 |
| scored_0218 | independent | 32 | 60 | 317 | 140 |
| scored_0729 | independent | 32 | 60 | 316 | 139 |
