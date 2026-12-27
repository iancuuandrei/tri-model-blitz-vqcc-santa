# DQI verification and limits

The decoder passed all three official draws on the same 889-qubit circuit. Mean cost was **310.367712 billion**, or **78.74×** the archived sample cost. The score exceeds the requested 290 billion by 20.367712 billion. The 304.332 billion comparison point also remains ahead.

| Official salt | Shots | Value errors | Phase errors | Mean charged gates | Cost in billions |
|---|---:|---:|---:|---:|---:|
| Default | 102,400 | 0 | 0 | 329,156.036 | 309.893220 |
| fusion-proof-A | 102,400 | 1 | 0 | 329,156.180 | 311.316585 |
| fusion-proof-B | 102,400 | 0 | 0 | 329,156.154 | 309.893331 |
| All three | 307,200 | 1 | 0 | 329,156.123 | 310.367712 |

The mean is the arithmetic mean of the three separately penalized scores. The reference cost of 24,439,463,583,672.93 is from the archived sample comparison in evidence.zip. On the default draw, the supplied Neon #8 receipt gives 310.895830 billion and 330,220.968 gates. The new circuit lowers that draw’s cost by 1.002610 billion and its mean by 1,064.932 gates. Different circuit hashes give different inputs even under the same salt. The original reference has just one official receipt in this comparison.

## Failure accounting

The two-thread kickmix-engine 0.6.0 sweep covered the same first three salts and two additional salts, fusion-proof-C and fusion-proof-D. Both additional draws had zero errors. All five passed, with **one value error and zero phase errors in 512,000 shots**. The error was at zero-based shot 71,573 of fusion-proof-A, batch 279, lane 149. The observed engine error rate was 1.953125 per million and the one-sided 95% upper bound was 9.26533 per million. These figures do not prove correctness on every valid syndrome. No specific pivot was attributed as the cause of the failed shot.

The engine and Google counts, errors and scores agree for each common salt. These are 512,000 distinct full-draw shots. The 4,096-shot smoke test, repeated default salt and replays are excluded from this total. The verifier counts a phase failure only when the syndrome and scratch are correct.

## Gate accounting

The final file contains 66,895,051 operations, 329,995 static Toffoli-like gates and 38,991 reaction depth. The supplied Neon #8 file has 330,936 static gates. The reduction of 941 gates comprises 283 in extraction, 253 in terminal processing and 405 in conversion across the two directions. Synthesis and Chien are unchanged. The polarized three-output converter already existed in the supplied reference. Counting its 1,056-gate saving again would double count it.

| Arithmetic | Forward mean | Return mean | Extra on return |
|---|---:|---:|---:|
| Extraction | 56,228.00 | 61,257.28 | 5,029.28 |
| Terminal | 6,420.00 | 7,523.87 | 1,103.87 |
| Synthesis | 27,720.00 | 36,165.94 | 8,445.94 |
| Conversion | 42,051.00 | 47,572.21 | 5,521.21 |

The single Chien scan costs 44,217.83 on average. Replaying the classical guards gives the exact reported gate totals on the first three salts. The return premium is 20,100.29. The zero-error, 889-qubit threshold is fewer than 308,026.263 charged gates. Removing the whole premium with no added work would project to 290.969314 billion even before any error penalty. This arithmetic is a hypothetical comparison.

## Search results

The minimum numbers of mixed AND gates with free corrections on both sides are 2, 4, 5 and 10 for GF(4), GF(8), GF(16) and GF(64). With only one free side the respective minima are 3, 6, 9 and 15. The first result rules out a 27-term GF(4096) lift through three degree-six products using the proposed rank-nine strategy.

The Wronskian construction has 50 mixed gates, with a matching lower bound in the specified 80-dimensional matrix space. The unrestricted interval is 35–50. The degree-one and degree-two polynomial products and their Hankel contractions have exact cross-ranks 165 and 275 under the fixed evaluation-site restriction. The unrestricted minima remain unresolved. METHOD.md gives the assumptions, proofs and correction costs. The independent CaDiCaL GF(16) witness used in the circuit can be regenerated with the scripts in source.zip.

## Reproduction and resource incidents

The source compiler reproduced a 598,273,058-byte file with SHA-256 ac8a336af25138fa1c0ce9155d788126ac87ba0cfcd9c9f4e6056a0f29c54921. All five compiler checkpoint digests agreed. The initial PowerShell wrapper prepended an extra directory when locating the completed rebuild. Its path lookup was corrected and its export and digest check were run on the independent output. The release archive includes additional verification helpers and documentation. The build-input comparison in rebuild.json found no changes to arithmetic or circuit-emission sources.

The first Google run saved its successful default receipt, then encountered a cgroup OOM kill before a second receipt was written. Its recorded peak transiently exceeded 3.5 GiB by 236 KiB. A workspace-backed storage preflight stalled and was stopped. For the repeat runs, the approved process-local C++ allocation policy mapped the 4 GiB operation buffer to an unnamed ext4 object with no link and automatic release. The wrapper ran each salt separately with a 3 GiB cap. The Python verifier, Kickmix native extension, input distribution, circuit bytes, salts and scoring code were unchanged. The completed engine sweep peaked at 626,987,008 bytes. All completed and interrupted-run logs are distinguished in the evidence.

Use REBUILD.md for local commands and the external runtime requirements. The archive includes the Apache-2.0 generator, numerical inputs, research scripts and upstream notices. The mathematical seed credited under CC BY 4.0 retains its attribution. The host supplies the competition binaries and verifier. No upload occurred. The organizer determines prize eligibility.
