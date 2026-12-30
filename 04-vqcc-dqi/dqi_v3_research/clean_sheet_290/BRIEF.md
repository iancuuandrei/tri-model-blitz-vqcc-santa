# DQI · Clean sheet council / 290B

The user's assignment is to reconsider the Google VQCC DQI benchmark from first principles, aiming for a score STRICTLY below 290,000,000,000 at zero value and phase errors. This is a new round. Work only on the public structured bounded-distance Reed–Solomon error-correction instance and reversible circuit cost in the benchmark. No requirement to preserve the old stages, data layout, normalization or even the same intermediate outputs. Avoid competitor code or solutions. Use public primary scientific literature for ideas only. Write new code under Apache-2.0 with SPDX. No network except reading public research papers or their factual bibliographic metadata, no pasting workspace data online, no external messages, no uploads. Work independently. No delegation. Do not edit or revert anyone else's work. Save only in your assigned subfolder of this directory.

## Hard constraints
1. For EACH shell invocation use PowerShell in your assigned directory, setting the following at the very start, including for read-only commands.
~~~powershell
$env:CUDA_VISIBLE_DEVICES=''; $env:OPENBLAS_NUM_THREADS=$env:OMP_NUM_THREADS=$env:MKL_NUM_THREADS=$env:NUMEXPR_NUM_THREADS='1'; $env:PYTHONDONTWRITEBYTECODE='1'
~~~
Immediately set location by absolute path if needed and set $env:TMP=$env:TEMP=$PWD.Path there. CPU only, one computation thread, <400,000,000 bytes RSS per process. Prefer brief small tests, Python -B and standard library. No process management except your own PIDs. No WSL, no installing packages, no .kmb reads or emission, no running or importing the verifier. All task data and files under D:\tri-model-blitz. No shared scratch. Use the web tools for literature if available. If absent, read primary source text by HTTPS e.g. arXiv HTML using a small bounded Python or PowerShell request. Only public academic material. Report failures openly.
2. Start with section III.2 of https://arxiv.org/pdf/2610.23832 (eqs 38 to 43) or the first 28 lines of the official verifier at D:\tri-model-blitz\04-google-quantum-vqcc\data\official\verifiers\dqi\verify_submission_dqi.py (read only). Field F, 12 bits, modulus 0x1053, primitive element 2. 4095 distinct nonzero points. 70 syndromes S_i=sum e_j x_j^(i+1), i=0..69, wt(e)<=35. 840 quantum input bits, 4095 independent classical masks M_j of 12 bits each, no other I/O. Restore S, reset all helpers, phase (-1)^sum popcount(e_j AND M_j). No Z_POW, no data-dependent classical access to syndrome, no free quantum branch. CCX, CCZ, CSWAP are each one charged T when all three operands are quantum, HMR signs must be repaid. Respect index limit <699050. No draw-dependent tricks or intentional errors.
3. CERTIFIED from archive only: #76 Q=889, mean T=325266.92369466147, score=306231705417.759. VERIFIED for the metric at zero errors R0=1.1912604648115832. PROJECTED exclusive upper bounds on charged T by Q are below. Include all return costs. Q is a global peak. A component price, a dimension count or an average branch estimate is not a competitive score.
- Q=840 requires T<345010.805417
- Q=852 requires T<335360.632125
- Q=860 requires T<329150.384400
- Q=864 requires T<326109.750491
- Q=865 requires T<325356.175351
- Q=866 requires T<324605.209242
- Q=870 requires T<321627.195538
- Q=875 requires T<317961.958272
- Q=877 requires T<316513.386314
- Q=879 requires T<315074.690966
- Q=882 requires T<312934.970900
- Q=889 requires T<308026.263129

## Expected artifacts
Each researcher writes REPORT.md, any lightweight original algebraic checks, and SOURCES.json (an array with objects containing title, url, locator for the actual section/page/lemma read, insight in own words, and depth as full_text or abstract). Explicitly distinguish published material, derived results, conjectures and negative tests. Count only papers whose body you actually opened as full_text. Avoid unverifiable claims of novelty. Research members should seek diverse fields, read original papers rather than lists of titles, and give concrete falsifiable hypotheses. A convincing counterexample or an interface-specific obstruction is a good outcome. No instructions to alter the benchmark.

No #76 patches. After deriving your ideas compare against old barriers in ../RESULTS.md and D:\tri-model-blitz\00-alphaevolve-arena\MASTER_ARCHIVE\05_BIBLIORAFT_ESECURI_SI_TEORII.md Part II. No old BM/riBM/half-GCD costings, split-root or dirty inverses, individual multiplication or tower searches, permutations of the old trace family, isolated arithmetic substitutions, ordinary additive FFT retarget or known dense residue/Frobenius bank without an explicitly different assumption.

All numerical results tagged CERTIFIED (prior official only), VERIFIED (precise proof or test scope), or PROJECTED. State the missing step, exact first failure mode and exit condition. An early identity, paper hypothesis or disqualification test is fine. For any circuit candidate to be considered it must later pass bit-exact value and every HMR sign test, >=100000 samples following w_k², full physical peak and a nonoverlapping exact gate ledger with >=500 net saving before any build. No experiment in this round is authorized to build. Keep outputs short and auditable. Use Romanian if practical. Do not wait, poll, or leave background jobs.
