# Real FeMoCo, 76 orbitals and 113 electrons

The requested 8 × 127 × 54 family was rejected on all three salts. The best accepted control scored **265,366,465.35635886** at 9 × 127 × 45. Neither benchmark was beaten. No upload was made.

## Official verification in WSL2

| Family | Salt | Official result | Verified shots |
|---|---|---|---|
| h69 | fe76-h69-53089 | FAIL | rejected |
| h69 | fe76-h69-81757 | FAIL | rejected |
| h69 | fe76-h69-98561 | FAIL | rejected |
| signed_control | default (empty) | 265366465.35635886 | 78016 |
| signed_control | fe76-source-xor-a | 265366465.35635886 | 78016 |
| signed_control | fe76-source-xor-b | 265366465.35635886 | 78016 |
| control | default (empty) | 278196370.2756049 | 78016 |
| control | fe76-source-xor-a | 278196370.2756049 | 78016 |
| control | fe76-source-xor-b | 278196370.2756049 | 78016 |

Google reported “error_1 = 219.7812 mHa > 20 mHa; error_2 = 192.0335 mHa > 20 mHa” for the requested family. It has no finite score. The full-precision values below were recomputed separately from the official FCIDUMP and stored words using Google's numerical evaluator.

| Family | Error 1, mHa | Error 2, mHa | Effective normalization | Loader CCX/pass | Loader width | Total Toffolis | Total qubits |
|---|---:|---:|---:|---:|---:|---:|---:|
| h69 | 219.7811647684 | 192.0334881980 | 90.2506597127 | 3217 | 119 | 13092 | 404 |
| signed_control | 19.9999999896 | 19.9999939241 | 46.8620970094 | 3780 | 127 | 13982.0 | 405 |
| control | 19.9999999896 | 19.9999939241 | 46.8620970094 | 4118 | 127 | 14658.0 | 405 |

The resource counts for h69 are static circuit counts plus the unchanged state-preparation formula. The two control families use the same numerical factorization with different encodings of the signed words. Both used all 15 loaders. All circuits were synthesized locally from source.

## Main findings

- The spectral floor drops from 4.125368 to 2.827788 mHa. This changes its squared contribution by 9.0223 mHa². The floor alone does not establish available rounding slack.
- The 120 masks were all recovered. The first six batches account for 79.1937% of the measured two-body sensitivity.
- For these coded words even unrestricted weights have a numerical lower bound of 153.724518 mHa on error 2. A constrained refit cannot satisfy the 20 mHa limit. The diagnostic refit raised error 2, so the lower-error weights were retained.
- Assuming an effective normalization of 46.865 gives a hypothetical cost of 247,876,858.32 at the actual loader count. The 233 million target would require at most 2,824 CCX per pass at that normalization.
- The deserialized loaders preserve every input word by XORing the intended delta. The proof covers all 35 independent target bits, every measurement outcome and all 2,048 selection inputs. Only the valid addresses specify the XOR value. There were no word controls or Z_POW gates. Using a dedicated scratch for multi-target fan-out cost one extra qubit.

## Neighboring shapes

The short screen used the same 17-stage uncoded schedule on all shapes. Each lower bound is specific to the rounded rows of that run. The primary 120-relation run used a separate 33-stage schedule. No global optimum is claimed.

| Shape | Spectral floor, mHa | Cone fit, mHa | Rounded, mHa | Fixed-word bound, mHa |
|---|---:|---:|---:|---:|
| 7 × 127 × 62 | 2.763121 | 31.674640 | 60.309785 | 42.631973 |
| 8 × 127 × 52 | 3.423388 | 18.180068 | 47.306214 | 33.608324 |
| 8 × 127 × 53 | 3.107321 | 17.767067 | 46.852417 | 33.386512 |
| 8 × 127 × 54 | 2.827788 | 17.605880 | 47.072090 | 33.572308 |
| 8 × 127 × 55 | 2.577245 | 17.389579 | 46.842023 | 33.445785 |
| 8 × 127 × 56 | 2.349458 | 17.353409 | 47.121794 | 33.683866 |

## Files and SHA-256

- [h69](./h69/) has canonical SHA-256 `b0b015634835c9a6f639a39f784e70e0cbd77865adfbe04148025bccfe2a01f1`. See the [proof](./h69.proof.json) and [receipt](./h69.receipt.json) for each loader.
- [signed_control](./signed_control/) has canonical SHA-256 `5b4fb616139a4cb779b0aaa44a264324355496cb3ceed22efa16b307b9da4e59`. See the [proof](./signed_control.proof.json) and [receipt](./signed_control.receipt.json) for each loader.
- [signed_control.zip](./signed_control.zip) has SHA-256 `4df54c2efcefc447a3f68edf921f9e85c13b8741164609acb169e2d659e0a60b`.
- [control](./control/) has canonical SHA-256 `4ea7a817dc2207ab582095f14717aa3b1fb7b5cd2d78d7cc617c304e42721154`. See the [proof](./control.proof.json) and [receipt](./control.receipt.json) for each loader.
- [control.zip](./control.zip) has SHA-256 `e1277659db99660b2ca7c440549ff73b7430d278ec959659989dc410f6e34593`.

Verifier SHA-256 `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d`

FCIDUMP SHA-256 `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`

The [combined evidence](./RESULTS.json) includes file hashes and salt seeds. See [methods](./METHOD.md), [replay](./replay.sh) and [source credits](./NOTICE).
