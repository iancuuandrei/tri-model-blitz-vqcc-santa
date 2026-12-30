# Astra 89 | V7-APEX certification

**3/3 PASS at 267,477,822.73494348** with the unmodified Google DF-THC verifier. Candidate B cleared the 267,500,000 target by **22,177.26505652**. It saves **6,801,731.18702832 points (2.47985%)** and **179 CCX per pass** against the 274,279,553.9219718 Astra 86 reference. These are local official-verifier results. No submission was uploaded.

[Release](release/best.zip) · [Standalone build kit](source.zip) · [Three-run summary](verify_logs/summary.json) · [Reproduction](README.md) · [Checksums](SHA256SUMS.txt)

## Official runs

| Salt | Result | Shots | Score | Wall time | Peak RSS in KiB |
|---|---|---:|---:|---:|---:|
| `""` | [PASS](verify_logs/verify_default.json) | 94,272 | 267,477,822.73494348 | [55.04 s](verify_logs/verify_default.time.txt) | 955,316 |
| `"allgreen89-A"` | [PASS](verify_logs/verify_allgreen89-A.json) | 94,272 | 267,477,822.73494348 | [58.16 s](verify_logs/verify_allgreen89-A.time.txt) | 955,808 |
| `"allgreen89-B"` | [PASS](verify_logs/verify_allgreen89-B.json) | 94,272 | 267,477,822.73494348 | [43.17 s](verify_logs/verify_allgreen89-B.time.txt) | 955,660 |

All three runs returned the same JSON over **282,816 total shots**, with three distinct seeds derived from the official submission digest and salts. The [UTC ledger](verify_logs/serial.tsv) shows nonoverlapping runs. Each invocation used taskset -c 0,1, ulimit -v 3145728 and one thread per math library. [Affinity and environment](verify_logs/affinity.txt) record these settings. All 28 [before](verify_logs/before.sha256) and [after](verify_logs/after.sha256) entries match. They cover the verifier, both package initializers, all four scoring modules, the FCIDUMP, fixed shifts, all 18 release members and best.zip.

## Why B won

| Candidate | Original CCX | Original modeled score | New CCX | New score | Evidence for new score |
|---|---:|---:|---:|---:|---|
| A · D/fitA/opt0x1 | 3,870 | 269,466,489.6012566 | 3,835 | 268,136,166.2870534 | Exact circuit checks and published chemistry |
| B · D/sweep8/c0x1 | 3,892 | 270,328,790.78796995 | 3,817 | 267,477,822.73494348 | Three official passes |

B started 22 CCX behind A. Its eight width-22 followers each saved eight CCX. The six noninitial leaders saved another 11 in total. The resulting 18-CCX advantage over optimized A outweighed B’s slightly higher effective λ. [Comparison plot](comparison.html) · [Input and reference hashes](verify_logs/provenance.json) · [Candidate selection](verify_logs/selection.json)

| Loader | A · before | A · after | B · before | B · after |
|---|---:|---:|---:|---:|
| 0 | 284 | 284 | 284 | 284 |
| 1 | 273 | 273 | 273 | 271 |
| 2 | 276 | 273 | 273 | 271 |
| 3 | 275 | 273 | 273 | 272 |
| 4 | 232 | 228 | 246 | 238 |
| 5 | 274 | 272 | 246 | 238 |
| 6 | 232 | 228 | 273 | 272 |
| 7 | 274 | 273 | 246 | 238 |
| 8 | 232 | 228 | 246 | 238 |
| 9 | 273 | 273 | 274 | 272 |
| 10 | 232 | 228 | 246 | 238 |
| 11 | 274 | 273 | 246 | 238 |
| 12 | 232 | 228 | 274 | 271 |
| 13 | 275 | 273 | 246 | 238 |
| 14 | 232 | 228 | 246 | 238 |
| **Total** | **3,870** | **3,835** | **3,892** | **3,817** |

The bounded search verified 56 complete loader trials for A and 52 for B. Every loader had at least two valid variants. The lowest CCX count won, with operation count breaking ties. See the [cross-check](verify_logs/preflight.json) and [frozen settings](src/schedules.json). These are best-found schedules. The search does not establish an optimum.

* A’s six width-20 followers joined the two single writes and delayed the last low monomial. Each uses 137 paired or shared writes, 11 low products and 80 high products.
* The bounded odd-cover searches on B did not produce the shared write. All eight width-22 followers reached 238 CCX with three 49-write groups and the delayed last monomial. The pure 16-address gauge avoids all ten eight-to-sixteen-row conversion CCX.
* B’s noninitial 3+8 leaders cost 271 or 272 each. The new algorithm chooses two phase-repair controls from a quadratic span that overlaps the pending writes, reducing early cache pressure. One experimental B0 schedule lacked enough independent controls. The verified 284-CCX B0 from the baseline search was retained. The [cache log](verify_logs/cache_B.jsonl) preserves the failed trial.
* The optional [A weight screen](verify_logs/scaling_A.json) tested 1,590 feasible rescalings with every angle fixed. The best modeled λ changed from 46.924984627980805 to 46.92498460287102, a modeled gain of about 0.14 points. It could not beat B. No alternate weights went into the release or the official runs.

## Chemistry and resources

| Measure | Official result | Limit |
|---|---:|---:|
| Error 1 | 19.8320519339654 mHa | ≤ 20 mHa |
| Error 2 | 19.927365414721385 mHa | ≤ 20 mHa |
| Λ | 283.2382873513619 | > 49 |
| Energy gap | 3.914912000000186 Ha | > 3.914898 Ha |
| Gap in domain | true | true |
| Effective λ | 46.9295152761559 | positive |
| Angle qubits | 128 | ≤ 128 |
| Largest wire or bit ID, #751951 | 187 | < 699,050 |
| Z_POW | 0 | 0 |

The 11 × 127 × 37 submission uses 7-bit words in batches of five. Each pass has 794,601 operations, including 1,969 HMR events. The walk uses 335 + 4,154 + 1,950 + 2 × 3,817 = **14,073 Toffolis**. The official resource count is **405 qubits** from 118 persistent and 287 temporary qubits. The score is effective λ × 14,073 × 405.

Compilation changed each reported error by **0.000 mHa** at three decimals relative to B’s published post-sign values. The maximum difference from that receipt was below 3 × 10⁻¹³ mHa. The circuit words match the published physical-word digest exactly. The sign rewrite preserves each orbital up to an overall sign, with a maximum numerical discrepancy of 8.05 × 10⁻¹⁶. No physical angle optimization or chemistry retraining took place.

## Independent checks and operating limits

The [standard-library audit](verify_logs/independent_zip_audit.json) decoded the raw ZIP, checked the little-endian arrays and independently reconstructed the orbitals. It verified 22,095 forward and 22,095 reverse transitions on the reachable inputs. It found zero word, selector, scratch and HMR phase errors, including the coefficient of every fresh measurement bit. It rejected 315/315 mutations and 30/30 additional single-address word and phase faults at address 1,472. The proof covers all legal addresses at their specified word boundaries.

The [initial build](verify_logs/build.json) and [source-only rebuild](verify_logs/clean_rebuild.json) generated all 18 files and the entire ZIP byte for byte. The source archive reproduced itself. Both numerical inputs are included for reproducibility. The isolated rebuild used the embedded original B table, newly compiled native libraries and the selected search indices.

The largest sampled Windows compiler process tree used 330,805,248 bytes. The highest recorded search or emission worker peak was 172,437,504 bytes. At most two single-worker searches ran at once, with Windows CPU affinity restricted to 10 and 12. Runtime and system threads were counted separately. WSL peak RSS was 955,808 KiB. The [cleanup check](verify_logs/cleanup.json) found zero remaining Astra 89 workers and zero scratch files. The task used zero GPU jobs and made zero uploads.

## SHA-256

| Item | Digest |
|---|---|
| [Release ZIP](release/best.zip) | `56dead3fce0e9b81216908f249087878a7b1f48d73140f905f197444882cc5c8` |
| [Source ZIP](source.zip) | `5abb4ce585a9101620258d657ab06766ba07fbf7d17e7558beab8f3d742bb2ae` |
| [Canonical NPZ](release/submission.npz) | `6d6a8f7ce09726c8ab0db448e6bd6e1982527512053750f97d82db89ec347422` |
| Official submission digest | `7d0fde249e8d90f6bf8076d7831b9d1557d2da83a469cae5dc039234bc369c52` |
| [Input B](inputs/B.npz) | `5d23a150f0227276f2cee526d8b7ced96af1dba0bdf8ebcc1a242b6c7ae45945` |
| Post-sign words | `e2260c4e92c1f3a6a17d0c42bedb13d9bb57d9448caa393a86aaefabdcc82f99` |
| Google verify.py | `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d` |
| [Full ASF license](release/LICENSE) | `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30` |
| Both snapshots | `dba7465aa2de31eb3461c5711181653dd83ce97a63fd16e0047d9d720cf3d6ed` |

[Full file inventory](SHA256SUMS.txt)

