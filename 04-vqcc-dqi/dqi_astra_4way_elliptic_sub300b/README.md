# DQI half-size converter at 889 qubits

**312.147072B on three official local draws.** The unmodified verifier recorded zero value and zero phase errors in 307,200 shots. The final circuit uses 331,549.987 executed Toffoli-like gates per shot, 677.73 fewer than the stated 312.785143B baseline. The 304.51B and 298B targets remain unmet. No upload was made.

**One value error remains in the five-draw screen.** The engine reported 312.433855B across 512,000 shots. The first three draws are the same inputs measured by the official verifier and must not be added again. The historical regression reproduced all five Opus failures at their unshifted internal coordinates.

## Files

* [Circuit](dqi.kmb) and [full resource ledger](dqi.resources.json)
* [Rebuildable source](source.zip), [source audit](source-audit.json), [rebuild comparison](rebuild.json)
* [Results and failures](results.json), [verification receipts and diagnostic scripts](evidence.zip), [methods and compatibility tests](METHOD.md)
* [Apache-2.0](LICENSE), [attributions](NOTICE) and [file digests](SHA256SUMS)

SHA-256 of the 594,870,701-byte circuit is `23936de1c0fcb2d627c57f6f61dc65c1e15f069c2a367fae8e2d14b5f464ae9f`. Two independent build trees agreed at all five checkpoints. The final files also passed a direct byte comparison. The compiler source archive contains 217 entries and two nested source packs. The audit rejected packed gate streams and external compiled libraries. All nine kernel variants were generated and tested as separate dirty-target circuits. No precompiled input circuit was used.

## Draw records

| Salt | Verification | Value errors | Phase errors | Mean gates | Score, billions |
|---|---|---:|---:|---:|---:|
| Default | Google and engine | 0 | 0 | 331,550.074 | 312.147154 |
| fourway-A | Google and engine | 0 | 0 | 331,549.958 | 312.147045 |
| fourway-B | Google and engine | 0 | 0 | 331,549.929 | 312.147018 |
| fourway-C | Engine | 1 | 0 | 331,550.120 | 313.580778 |
| fourway-D | Engine | 0 | 0 | 331,550.208 | 312.147280 |

All five salts were fixed before testing. Each draw uses 102,400 shots. The engine is kickmix-engine 0.6.0 with the AVX-512 kernel. The independent official pass used the host verifier's default benchmark specification and native kickmix library. Resource and error records agree exactly on the three shared draws. The fourth draw's zero-based failure is batch 334, lane 159, shot 85,663. No private competition draw is known.

## Where the savings came from

The two right sides of the converter now advance together with 16 uses of the 154-gate outer product. The end node uses a 99-gate dual jet. The terminal includes the required trace update in 297 gates at 889 qubits. The tested elliptic route costs 300 with that update and reaches 913 qubits. The remaining paired kernels either target different field maps or lack four independent output products at the call site. See [the derivation](METHOD.md) for the basis checks and credits.

The 32-point adaptive Chien scan cost 44,217.81 gates in a staged 4,096-shot replay. Conversion cost 91,084.15 including the reverse pass. Its unconditional count alone is 90,445. The half-size identity was independently checked on 512 polynomials. The 79,000-gate schedule remains an open implementation problem.

At 889 qubits and zero errors, the measured mean needs at least 8,112 further gates removed to beat 304.51B or 15,027 to beat 298B. Holding other stages constant, a 79,000-gate converter would project to approximately 300.77B. This projection combines the measured full mean with a smaller stage probe. It is not a measured circuit score.

## Exceptional inputs

All eight historical cases passed one 256-lane batch apiece with ordinary random rotations. The controlled replay then covered all 256 nonzero shifts of every case. One value error remained at shift 1 of the prior paired case. With net rotation forced to zero, the six original fixtures, including all five Opus inputs, still failed on every one of their 256 lanes. The two newer cases passed at that coordinate. The new panel removed the old square-free holdout failure at shift 184. Randomization redistributes the risk and does not establish a lower population failure rate.

The fourth-draw failure was reproduced with the native simulator. Its weight was 35 and its effective rotation was 84. At slot 5 the numerator was zero while the denominator was 15,640,207. All extracted heads from that slot onward vanished. Synthesis then produced zero polynomials for both N and D. The converter restored these inputs exactly, and the synthesis return lost data. This failure is upstream of the converter. The auxiliary trace and the independent arithmetic calculation are in the evidence archive.

## Reproduction

Unzip source.zip into a clean directory on Linux or WSL2. Its README gives the input paths and the run.sh entry point. The archive requires the original host installation, Python 3.13, NumPy, kickmix-engine 0.6.0, g++ and bash. All compiler sources are included. Verification never overwrites the host. For the auxiliary checks, unpack the scripts from the checks directory of evidence.zip alongside fourway.py in the fresh built tree and use bash scope.sh python -Bu followed by the script name. Run failure.py after the engine sweep and then trace_check.py. The optional diagnostic.py shares the already parsed circuit between the stage probe and regression, so use it in a fresh tree without a previous probe receipt.

