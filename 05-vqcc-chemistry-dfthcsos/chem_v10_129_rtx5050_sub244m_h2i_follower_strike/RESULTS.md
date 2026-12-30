<!-- SPDX-License-Identifier: Apache-2.0 -->
# FeMoCo #129 · Windows record strike

**VERIFIED · 259,195,847.32982** on 11/127/37, J = 5, 7-bit. The Windows evaluator accepted 94,272 shots per direction. The score is 237,033.09 below #100 and 15,195,847.33 above the supplied 244M benchmark. Neither 250M nor 243M was reached.

**CERTIFIED** applies only to the inherited #100 result of 259,432,880.4229087. No WSL certification was run here. The supplied 3,598-CCX reference was not reconstructed. The actual winning family has 3,599 CCX.

[19-file ZIP](best.zip) · [NPZ](exports/lower.npz) · [15 loaders and audit](compiled_best/audit.json) · [Official Windows receipt](receipts/native_lower.json) · [Raw replay](receipts/lower.json) · [Data](results.json) · [SHA-256](SHA256SUMS.txt)

A [second official Windows run](receipts/recheck.json) checked all 19 ZIP members and reproduced the score with a new 64-shot salt. Both calls used the same canonical submission.

## Winning calculation

e₁ = 19.946549798190 mHa, e₂ = 19.999769651504 mHa, gap = 3.9149120500006 Ha. The remaining e₂ budget is **0.000230348 mHa**. The official score is 46.93039132458625 × 405 × (6,439 + 2 × 3,599). The largest loader uses 128 qubits. At this λ, 3,199 CCX is the largest integer price below 244M, a 400-gate gap.

The new fit keeps all angle words and tree edges from #100. Signed L-BFGS and gap-constrained line searches changed W and H2_I. The H2_I-only step reduced e₁ from 19.961023 to 19.715247 at unchanged e₂ and about +0.002672 in λ. B10, B12 and B14 use the inherited #125 GL(11) circuits. The other 12 winners are #100 circuits. The savings come from their combination with the new coefficients.

## Full circuit receipts

**VERIFIED** means independent raw FCIDUMP chemistry and unmodified Windows recovery on decoded KMBs. Each family passed four distinct seeds × 16 shots per address per direction. Each has 135 symbolic mutation rejections across the 15 loaders and zero selection, workspace, phase, word and Z_POW errors. The official simulator also rejected [one injected fault per winning loader](receipts/native_mutations.json). **PROJECTED** marks arithmetic using measured costs and λ without a single-call score receipt, or explicit hypothetical prices.

| Family | CCX/pass | Q | λ_eff | Score | Evidence |
|---|---:|---:|---:|---:|---|
| [start](compiled/start/audit.json) | 3602 | 405 | 46.945771662 | 259,394,870.92647 | PROJECTED |
| [head](compiled/head/audit.json) | 3599 | 405 | 46.948440585 | 259,295,533.12362 | PROJECTED |
| [fixed](compiled/fixed/audit.json) | 3599 | 405 | 46.932667051 | 259,208,416.13339 | PROJECTED |
| [fixed2](compiled/fixed2/audit.json) | 3599 | 405 | 46.932392805 | 259,206,901.47449 | [VERIFIED](receipts/native_fixed2.json) |
| [lower](compiled/lower/audit.json) | 3599 | 405 | 46.930391325 | 259,195,847.32982 | [VERIFIED](receipts/native_lower.json) |
| [lower_strict](compiled/lower_strict/audit.json) | 4157 | 405 | 46.930391325 | 280,407,445.60071 | PROJECTED |
| [m14](compiled/m14/audit.json) | 4338 | 405 | 46.957781223 | 274,371,263.43288 | [VERIFIED](receipts/native_m14.json) |

Every column below gives CCX in loader order. Start compares strict #124 with #100 and #121. Head, fixed, fixed2 and lower share identical words, so they reuse exact delta matches and include #125. All received distinct family recoveries. The lower hybrid uses the reachable sign gauges for B1–B14. The strict control supports arbitrary input words. The 15/95/29 winner uses #112 strict leaders and #124 strict B14.

| Batch | Start | Lower hybrid | Lower strict #124 | m14 strict |
|---|---:|---:|---:|---:|
| B0 | 281 | 281 | 323 | 298 |
| B1 | 270 | 270 | 323 | 294 |
| B2 | 270 | 270 | 323 | 296 |
| B3 | 270 | 270 | 323 | 300 |
| B4 | 225 | 225 | 248 | 297 |
| B5 | 225 | 225 | 248 | 293 |
| B6 | 270 | 270 | 323 | 297 |
| B7 | 225 | 225 | 248 | 295 |
| B8 | 225 | 225 | 248 | 294 |
| B9 | 270 | 270 | 324 | 296 |
| B10 | 177 | 176 | 193 | 295 |
| B11 | 270 | 270 | 324 | 295 |
| B12 | 177 | 176 | 193 | 292 |
| B13 | 270 | 270 | 323 | 301 |
| B14 | 177 | 176 | 193 | 195 |

## All endpoint replays

The raw gate requires e₁ and e₂ ≤ 20 mHa, gap ≥ 3.914912 Ha and official acceptance. Each name links to the raw receipt. The two #123 imports are controls. The a-series branches independently from fixed to avoid accumulating a failed lock. Code trials preserve the 16-dimensional variation space and enforce L10. The m and t series cumulatively lock B14, B12, B10, B8, B6, B4 and B2. After a failure, later rows measure feasibility only. Odd locks continue m2. The retry screened 14 orders and seeds.

| Endpoint | Operation | e₁ mHa | e₂ mHa | Gap Ha | λ_eff | Gate |
|---|---|---:|---:|---:|---:|---|
| [margin_fit1](receipts/start.json) | margin seed | 19.079476 | 19.270926 | 3.914912000 | 46.9417857 | PASS |
| [three_fit2](receipts/start.json) | three seed | 19.752173 | 19.789875 | 3.914912000 | 46.9358939 | PASS |
| [start](receipts/start.json) | initial snap | 19.960415 | 19.996646 | 3.914912050 | 46.9457717 | PASS |
| [head](receipts/head.json) | headroom snap | 19.715247 | 19.996646 | 3.914912050 | 46.9484406 | PASS |
| [mild](receipts/waves.json) | free leaders | 21.488731 | 20.441826 | 3.914912050 | 47.0557972 | FAIL |
| [fixed](receipts/fixed.json) | fixed words | 19.845952 | 19.996041 | 3.914912050 | 46.9326671 | PASS |
| [fixed2](receipts/fixed2.json) | continuation | 19.918143 | 19.989036 | 3.914912050 | 46.9323928 | PASS |
| [micro](receipts/waves.json) | leader retry | 21.765624 | 20.628025 | 3.914912050 | 46.9396939 | FAIL |
| [a4](receipts/waves.json) | B4 r16 L12 | 113.168033 | 72.184010 | 3.914912050 | 49.5401619 | FAIL |
| [a5](receipts/waves.json) | B5 r16 L12 | 98.213211 | 61.325387 | 3.914912051 | 49.0726377 | FAIL |
| [a7](receipts/waves.json) | B7 r16 L12 | 94.805944 | 68.282295 | 3.914912050 | 49.4196152 | FAIL |
| [a8](receipts/waves.json) | B8 r16 L12 | 94.287368 | 64.606921 | 3.914912050 | 49.2815158 | FAIL |
| [a2](receipts/waves.json) | B2 r16 L12 | 390.420308 | 270.024088 | 3.914912050 | 55.0440150 | FAIL |
| [a6](receipts/waves.json) | B6 r16 L12 | 283.137413 | 233.483479 | 3.914912050 | 53.4099628 | FAIL |
| [a9](receipts/waves.json) | B9 r16 L12 | 180.726869 | 143.947884 | 3.914912050 | 51.7081054 | FAIL |
| [code14](receipts/waves.json) | B14 r16 L10 | 44.165010 | 31.892067 | 3.914912050 | 48.2283316 | FAIL |
| [code12](receipts/waves.json) | B12 r16 L10 | 48.987158 | 33.537640 | 3.914912050 | 48.3903643 | FAIL |
| [code10](receipts/waves.json) | B10 r16 L10 | 50.066455 | 34.986700 | 3.914912050 | 48.6409542 | FAIL |
| [lower](receipts/lower.json) | line search | 19.946550 | 19.999770 | 3.914912050 | 46.9303913 | PASS |
| [m14](receipts/m14.json) | B14 r16 L12 | 19.542795 | 19.665815 | 3.914912057 | 46.9577812 | PASS |
| [m12](receipts/waves.json) | B12 r16 L12 | 20.548166 | 20.703091 | 3.914912050 | 46.9644397 | FAIL |
| [m10](receipts/waves.json) | B10 r16 L12 | 26.777487 | 22.250497 | 3.914912050 | 47.0196973 | FAIL |
| [m8](receipts/waves.json) | B8 r16 L12 | 35.879747 | 26.248664 | 3.914912050 | 47.2818940 | FAIL |
| [m6](receipts/waves.json) | B6 r16 L12 | 63.719002 | 29.023867 | 3.914912050 | 47.2001966 | FAIL |
| [m4](receipts/waves.json) | B4 r16 L12 | 92.154404 | 33.876041 | 3.914912055 | 47.1808688 | FAIL |
| [m2](receipts/waves.json) | B2 r16 L12 | 241.626932 | 62.728443 | 3.914912050 | 47.3673594 | FAIL |
| [t14](receipts/waves.json) | B14 r16 L12 | 25.455132 | 21.505779 | 3.914912050 | 47.0530849 | FAIL |
| [t12](receipts/waves.json) | B12 r16 L12 | 33.678449 | 23.364239 | 3.914912050 | 47.1525952 | FAIL |
| [t10](receipts/waves.json) | B10 r16 L12 | 35.904344 | 24.841232 | 3.914912050 | 47.1966339 | FAIL |
| [t8](receipts/waves.json) | B8 r16 L12 | 64.083747 | 27.265230 | 3.914912050 | 47.1867654 | FAIL |
| [t6](receipts/waves.json) | B6 r16 L12 | 86.625024 | 33.254088 | 3.914912050 | 47.1811193 | FAIL |
| [t4](receipts/waves.json) | B4 r16 L12 | 139.967937 | 39.812519 | 3.914912051 | 47.1918765 | FAIL |
| [t2](receipts/waves.json) | B2 r16 L12 | 324.586609 | 72.500448 | 3.914912050 | 47.4526899 | FAIL |
| [m12retry](receipts/retries.json) | B12 r16 L12 | 19.872721 | 20.634406 | 3.914912050 | 46.9906842 | FAIL |
| [lowerB14r14](receipts/retries.json) | B14 r14 L12 | 42.733206 | 24.045445 | 3.914912050 | 47.3086021 | FAIL |
| [lowerB12r14](receipts/retries.json) | B12 r14 L12 | 41.446954 | 23.968247 | 3.914912050 | 47.2955990 | FAIL |
| [lowerB10r14](receipts/retries.json) | B10 r14 L12 | 41.342768 | 23.472000 | 3.914912050 | 47.2310762 | FAIL |
| [m14B14r12](receipts/retries.json) | B14 r12 L12 | 20.074724 | 20.298821 | 3.914912050 | 46.9688446 | FAIL |
| [odd9](receipts/odd.json) | B9 r20 L12 | 309.797439 | 76.199042 | 3.914912050 | 47.5071379 | FAIL |
| [odd11](receipts/odd.json) | B11 r20 L12 | 397.353177 | 94.015012 | 3.914912050 | 47.8184333 | FAIL |
| [odd13](receipts/odd.json) | B13 r20 L12 | 478.971278 | 111.878214 | 3.914912050 | 48.1400592 | FAIL |

## What limited the score

The four #100 r20 transitions were L15. Enforcing r16 and L12 together increased the two-body error on all four. The B14/B12/B10 L10 and r14 replacements also failed. In the margin run, B14 passed, and the next B12 lock failed at 20.703091 mHa e₂. Its retry reached 20.634406. The three-follower seed already failed on the first conversion to L12. No changed follower profile beat the fixed-word refit. These are bounded trials, with no lower bound on other training methods.

**PROJECTED** 15/95/29 pricing at λ = 46.94, Q = 405 and fixed T = 5,751 uses 289 per leader, 195 per r16 L12 and 211 per r20 L12. The actual m14 leaders cost 292–301 each.

- Four r16 and two r20 would cost 3,803 CCX and score 253,925,919.90.
- Seven r16 would cost 3,677 CCX and score 249,135,223.50.
- Seven r16 and three r20 would cost 3,443 CCX and score 240,238,215.90.

## Reproduction and limits

Windows RTX 5050. Allocator peak 1073.34 MiB allocated, 1620.00 MiB reserved, cap 2,200 MiB. The [worker](receipts/device_waves.json) released all allocations and reservations. Both CUDA processes exited. The final [device reading](receipts/device_after.csv) was 7,729 MiB free, matching the worker launch. No external PID inspection. Host peak 282,251,264 bytes and raw replay peak 250,011,648 bytes. Numerical libraries ran single-threaded. M.npy came from #106 via read-only mmap. No WSL or uploads.

The event log retains startup import and serialization failures plus an abandoned per-lane L10 pivot that broke rank. All were corrected before promotion. The micro fit stopped abnormally and failed raw replay. The remaining work is separate certification. [Windows instructions](REPRODUCE.md) · [All events](events.jsonl)

- Raw FCIDUMP SHA-256 `e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd`
- dfthc_math SHA-256 `ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8`
- verify SHA-256 `0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d`
- #100 NPZ SHA-256 `5556476401824e1a440e97cc3e8c0da11ebdc7808955be4f6a6d89624369d292`
- Winning NPZ SHA-256 `f53a4cf43085263557253bc787938ef3639f0c61352bcd819c3dccaaadbb03cc`
- Canonical submission SHA-256 `c9397939607c9ef9045d0b40acc2089f8fcc5bcb9791cdff39180b655fbc9aab`
- ZIP SHA-256 `78b5afa57df45b6defad22228537205c9e91835d400ddedf360d2c38cda80229`
