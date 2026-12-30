# Astra 86 | FeMoCo f10 certification

**3/3 PASS** with the unmodified Google DF-THC verifier. Each run scored **274,279,553.9219718** at **3,996 CCX per pass**. Relative to the full Neon 77 score of 276,907,958.5888368, this saves **2,628,404.6668650** points and 70 CCX per pass.

The score rounds to **274,279,553.92**. Its unrounded value is **0.0019718 above** the literal 274,279,553.92 limit. This release meets the two-decimal target. The bounded schedule search found no cheaper variant, so the release retains the requested 3,996 CCX fallback.

## Three serial runs

| Salt | Official JSON | Shots | Score | Peak RSS in KiB | Wall time |
|---|---|---:|---:|---:|---:|
| `""` | [PASS](verify_logs/verify_default.json) | 94,272 | 274,279,553.9219718 | [954,828](verify_logs/verify_default.time.txt) | 5:19.92 |
| `"allgreen86-A"` | [PASS](verify_logs/verify_allgreen86-A.json) | 94,272 | 274,279,553.9219718 | [955,196](verify_logs/verify_allgreen86-A.time.txt) | 4:49.41 |
| `"allgreen86-B"` | [PASS](verify_logs/verify_allgreen86-B.json) | 94,272 | 274,279,553.9219718 | [955,312](verify_logs/verify_allgreen86-B.time.txt) | 3:32.13 |

The [run ledger](verify_logs/serial.tsv) records disjoint start and finish times in UTC. The three seeds differ. All three raw JSON files are identical, covering 282,816 shots in total. The [summary](verify_logs/summary.json) binds these runs to the raw ZIP audit through the official submission digest.

The verifier uses the official `angle_k_0.kmb` through `angle_k_14.kmb` directory convention. Its CLI has no thread-count option. The wrapper accepts `--threads 2` and uses `taskset -c 0,1` with `ulimit -v 3145728`. All math libraries use one worker, CUDA is hidden and bytecode generation is disabled. See the [runtime settings](verify_logs/affinity.txt). The [before](verify_logs/before.sha256) and [after](verify_logs/after.sha256) snapshots match on all 26 entries, including the verifier, four scoring modules, raw FCIDUMP, fixed shifts and entire release.

An [earlier series](verify_logs/preliminary/summary.json) passed before the abbreviated license supplied with the reference compiler was replaced by the [full Apache 2.0 text](https://www.apache.org/licenses/LICENSE-2.0.txt). The [package comparison](verify_logs/package_comparison.json) confirms byte identity of all 16 official inputs. Both packages were independently built and audited. After the first series ended, the three salts were repeated on the final release. The table counts only this final series, with three distinct seeds.

## Chemistry and resources

| Check | Official value | Requirement |
|---|---:|---:|
| Error 1 | 19.723908863941 mHa | ≤ 20 mHa |
| Error 2 | 19.945672581267 mHa | ≤ 20 mHa |
| Λ | 283.23299728493214 | > 49 |
| E gap | 3.914912000000186 Ha | > 3.914898 Ha |
| Gap in domain | true | true |
| Effective λ | 46.9290739708963 | Positive |
| Angle qubits | 128 | ≤ 128 |
| Within angle cap | true | true |
| Largest wire or bit ID (#751951) | 187 | < 699,050 |
| Z_POW | 0 | 0 |

At R = 11, B = 127, C = 37, the 15 loaders use 11 selection qubits, 35 persistent word qubits and 82 temporary qubits. The walk costs 335 + 4,154 + 1,950 + 2 × 3,996 = **14,431 Toffolis**. The official total is 118 persistent and 287 temporary qubits, giving **Q = 405**. Each pass has 787,964 operations including 1,806 HMR events.

## Source and verification

- The [input record](verify_logs/provenance.json) pins the published Astra 78 cold-FCIDUMP table, its chemistry and width receipts, Astra 84 compiler sources and symbolic archive, Neon 77 native sources and baseline, and Google inputs. Reproduction begins with the hash-pinned numerical table. It does not retrain the factorization. The post-sign words match the published digest. The maximum orbital deviation is 7.77e-16 between reconstructed orbitals and 8.88e-16 against the supplied U after sign alignment.
- The [schedule probe](verify_logs/schedule_probe.json) tried one alternate schedule on each of 15 loaders in 109.41 seconds. Five tied and ten cost more. The retained B0 costs 284, B1–3 and B9 cost 273 each, and the ten followers cost 262 each. This finite search establishes no optimality claim.
- The [build](verify_logs/build.json) regenerated all 15 KMBs and the canonical NPZ byte for byte against Astra 84. The [clean rebuild](verify_logs/clean_rebuild.json) started with extracted source and the pinned table. Both native libraries were compiled anew, every decomposition was solved again, all 18 release members matched, the complete best ZIP matched and the source ZIP reproduced itself.
- The [standard-library audit](verify_logs/independent_zip_audit.json) decoded the raw ZIP with no NumPy, compiler, Kickmix or Google imports. It checked the little-endian arrays and the complete 22,095 forward and 22,095 reverse transitions, with zero word, selector, scratch or HMR phase errors. Every HMR coefficient vanished independently. The scope is the reachable state at each batch boundary for all legal addresses.
- All 315 adversarial mutations were detected. Each loader also rejected isolated word and phase errors affecting only address 1,472, giving 30 additional targeted checks. A [separate replay](verify_logs/reference_replay.json) with the original Astra 84 seeds rejected 315/315 mutations in the Neon 77 simulator. These suites overlap and are reported separately.
- The largest sampled Windows compiler tree was 332,103,680 bytes in the two release builds. The heaviest emission or audit worker peaked at 170,774,528 bytes. Windows allowed at most two CPUs and the compiler used one compute worker. Windows process counts reached 5 OS threads including runtime and system threads. The two-CPU computation cap was enforced. A literal two-OS-thread cap was exceeded. The [cleanup receipt](verify_logs/cleanup.json) confirms that the build and verifier processes exited and all scratch files were removed. No GPU work or uploads were performed.

## SHA-256

| Item | Digest |
|---|---|
| [Release](release/best.zip) | `c611b342904768813571a88ed4208191b49d722254552363705ba6347a4b3821` |
| [Source](source.zip) | `774189f55fecc46ac6a1f8c64e5a0b2463e39a85afe656623394a8b389f72abd` |
| Official submission | `446405675d113444476ddbc5646b8e5f94acb6cdf636c7f25a311b7cc13748d9` |
| Google verify.py | `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d` |
| Input NPZ | `0d869f4a68629c08ce24c9b7c1344e21a84247ee8d009ad34cc25d3d09c1c75f` |
| Post-sign words | `a0fc1726047db5366204dde1733497146a7bc68922b3d85c1727bbc4964513ac` |
| [Canonical NPZ](release/submission.npz) | `36ddeeec7dda80f60b7fd5e8c5d31f029119dd41a7b4752db66f3e812d4226c0` |

See [README.md](README.md) for reproduction and [SHA256SUMS.txt](SHA256SUMS.txt) for the file inventory.
