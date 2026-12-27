# Public comparisons and evidence

All five requested checkouts were inspected locally. Links pin the revisions used for the comparisons. The two other checkouts listed below provide file readers and the random stream for the native charge counter. No competitor netlist or circuit block is an input to the new arithmetic model.

| Source | Relevant evidence |
|---|---|
| [Acceleratorer, QV2 m4](https://github.com/Acceleratorer/quantum-circuit-compilation-clean/tree/00288db76fbf4d07421158e6fe9c076d19c45fd0/src/dqi/qv2_m4) | The compiler and its credits anchor the local architecture. The confluent model advances a projective carry and extracts two heads at a double node. The fixed source blocks show the two-payload quadratic descent, the timed phase payments and the held interpolation pencil. |
| [Quantum Voodoo](https://github.com/manwithacat/vqcc-quantum-voodoo/blob/2565454fe224b8561f6fd1b00a83e2bc7a624c5a/build/build_dqi.sh) | The DQI script runs Syed Asad Ali’s v12 generator and then an inverse replacement. The distributed template binaries were excluded. The local leaf search works from GF(8) truth functions. |
| [Google vqcc-compilers](https://github.com/google/vqcc-compilers/blob/7c53660d5f94435e6fa1e1f4510d1fb584cf6624/src/dqi_compiler.py) | The repository describes an independent entry. Its packed delta-log Berlekamp–Massey compiler keeps the original syndrome bank and shares coefficient storage between the active and prior rows. The reported packed key block alone is 2,965 qubits. Its exact reversible interface differs from the in-place phase task. |
| [Jake Damico, phase census](https://github.com/jakedamico/verifiable-quantum-circuit-compilation/blob/3ad3bc4beeadcc612335f5411025b5f95f2e9e55/docs/dqi/headroom.md) and [converter notes](https://github.com/jakedamico/verifiable-quantum-circuit-compilation/blob/3ad3bc4beeadcc612335f5411025b5f95f2e9e55/docs/dqi/kit-convert.md) | The historical 3fb3bafb43fe decoder has a charged converter split near 39,177 and 42,307. Its 900-wire scan holds 890 data wires. Those observations cannot be used as measurements of Wave 3 or M28. Its estimates point to fewer repeated field multiplications and to a change in the traversal. |
| [Shreyansh, December 24 experiments](https://github.com/shreyanshcode-web/google-quantum/blob/b967bfa5f8424aa2f58ce7f3de0ddae498242354/competition/RESEARCH_2026-12-24.md) and [column cache](https://github.com/shreyanshcode-web/google-quantum/blob/b967bfa5f8424aa2f58ce7f3de0ddae498242354/competition/decoder_cache.py) | Twelve recurring products can be tracked in six independent directions on a specific V23 window. Reported net savings are 5.12 and 4.57 per shot. Both draws still have value errors. This explains a local improvement, not a 7,000-gate gap. |

## M28 arithmetic

The source is Maoxin123's [public bundle](https://www.kaggle.com/datasets/maoxin123/vqcc-open-challenge-33794-bundle) and the cached Open Challenge ledger, lines 15–21 and 66–68. The cached text SHA-256 is 23b364277c2c4c61ea1341948ffdcbbef7c2fce744bbe0d8b041c691eaeb06ff. The ledger reports M15 with full default verification. Its M28 research file was measured with a streaming check of 1,024 shots and could not be loaded by the regular Kaggle reader. Its 304.542759B is a projection. Later Aldemir and Lavrentev variants have distinct identities. I found no evidence assigning a sub-285B result to an identified DQI implementation.

| Comparable group | Wave 3 default | Reported M28 | Difference |
|---|---:|---:|---:|
| Extraction plus terminal | 132,088.978 | 122,342 | +9,746.978 |
| Synthesis | 63,885.929 | 67,361 | −3,475.071 |
| Conversion | 90,028.199 | 82,789 | +7,239.199 |
| Chien | 44,217.863 | 44,162.39 | +55.473 |

The first three public figures have no matching per-shot dynamic split. Only Chien explicitly gives separate static and dynamic counts. The four values sum to 316,654.39, which would cost 305.546463B at 900 with zero failures. That exceeds the projection by 1,040.19 charged gates. Treating the ledger as a complete measured execution would give a contradictory total.

Two numerical checks narrow the interpretation. First, the reported S1 reverse excess is 10,976. If it shares the subtotal’s scope, the implied pair is 55,683 forward and 66,659 reverse. The local pair is 62,953 and 69,135.978. Most of the putative gain is therefore forward. Eliminating the local reverse premium is not the documented explanation. Second, M28 names 71 instances of a 15-AND six-bit inverse and 16 Hensel operations at 154. Even granting a 21-to-15 saving 71 times and a 168-to-154 saving 16 times gives just 650. This is a scale comparison, not a kernel correspondence. The current implementation already includes 154-gate centre products. The historical smaller field-product count is a reason to investigate the quotient traversal, but no unique derivation of the public M28 algorithm follows from these numbers.

## Reproducibility inputs

The local Wave 2 and Wave 3 file identities and default measurements appear in README.md. The audit references the original tagged ledger, default Google receipt and prior engine draw records. Their source digests are recorded in [provenance.json](provenance.json). The entry under data/official is the benchmark verifier. No verifier file was edited.

The read-only diagnostic uses two Apache-2.0 modules from [QHDL](https://github.com/manwithacat/vqcc-tools/tree/c2d4c3fa921de70157108fb6097aef6d26327ed3/scripts) and [the engine RNG](https://github.com/manwithacat/kickmix-engine/blob/166b61d2e0a7404ace8acf62a6f269105e6b97f1/src/rng.rs). Their notices and licenses are under vendor. The counters account.py, portable_profile.py and guard_replay.rs are inherited Apache-2.0 diagnostics from the local 900-qubit study. The Rust include path now refers to the vendored RNG. The classical control trace is diagnostic only. The new decoder, multiplier searches, FFT, scan simulation, interval counter, proof and report code are supplied under Apache-2.0.