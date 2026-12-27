# A shorter five-word lookup with the same chemistry cost

**Can we remove a quarter of the loader instructions without changing a single product?** In these 15 circuits the answer is yes. The compiler below removes 176,332 of 610,470 operations (28.9%). It proves the rewrite one product at a time, then checks the exact binary files that go into the archive.

There is a trade-off. Reaction depth rises by 123. The charged Toffoli count, width and chemistry cost all stay fixed. If you are trying to lower the score cost, the table below shows where a further change would have to come from.

The original circuit lineage is by **Syed Asad Ali**. The starting archive is [Sargis Khachatryan's Gauge-Prox V19](https://www.kaggle.com/code/avazaku/gauge-prox-sign-copy-qrom?scriptVersionId=381915342). This edition replaces all 15 loaders. It keeps the inverse, the approximate DQI decoder and the factor file byte for byte.

## 1. Which batches benefit?

The plot and table use the independently checked build records below. A fresh run must reconstruct **every row** from the linked input before it can write the archive. The bars separate simple cancellations from the extra saving found by changing the basis. The percentages use each batch's initial operation count as denominator.


The largest reductions cluster in batches with long stretches between measurements. In batch 2, for example, 202 CCX gates occur before the first reset by measurement. Keeping a change of basis across that many products pays for the final cleanup. Batch 1 has shorter stretches and saves only about 11%.

The verifier charges $\lambda_{\rm eff} T Q$. Here $T = 6{,}422 + 2(3{,}220)$ and $Q=405$. The charged temporary workspace is set by the inner state preparation at 287 qubits. Each loader uses 82 temporary qubits. Cutting a CNOT or even a few of those 82 qubits leaves all three factors unchanged.

## 2. Carry the basis across products

Suppose two controls are $a\oplus b$ and $c$. Computing the parity, applying a Toffoli and immediately undoing the parity costs two CNOTs. If the next product needs $a\oplus b\oplus d$, one additional CNOT can extend the first control. This compiler decides when to materialize each parity.

Between measurements and phase gates, write the logical wire vector as $y=A x\oplus c$, with $x$ the physical bits. The program stores the rows of $A$ and the columns of $B=A^{-1}$. A logical CNOT xors two rows and updates a column of $B$. A logical X changes the constant bit.

1. **Isolate the target.** To toggle only $y_t$, the physical displacement must equal $B e_t$. Pick a pivot in that column and fan out to the remaining set bits. The new displacement is a unit vector.
2. **Expose the controls.** Choose two distinct pivots and collect the two control parities there. Neither row uses the isolated target. One physical CCX now realizes the logical product.
3. **Restore the basis.** Eliminate the outstanding linear map before any phase or measurement instruction. A block of X, CX and CCX gates can also be compiled backwards and reversed. Keep the shortest of this result, the forward pass and plain cancellation.

A useful failure case came from carrying the basis through the phase corrections as well. The exploratory version expanded 35,319 CZ gates to 1,326,291. The implementation below stops at each of those boundaries.


## 3. A certificate independent of the optimizer

Start a block with 128 **independent** symbols and a constant. At each CCX, compare the two control forms up to exchange. Introduce one fresh symbol for their product and XOR it into the target. Identical lists of control pairs imply identical products by induction. Matching final forms then proves that both blocks produce exactly the same bits on every input.

The check also requires the same sequence of measurement, phase and register instructions between blocks. Both circuits reach each such instruction in the same basis with the same values. This proves **equivalence to the input** for these loaders. Correctness against the chemistry target has a separate, narrower check.


## 4. What was actually checked?

The numbers here are from our own fixed runs before publication. The saved notebook rebuilds and checks the files without repeating those runs. Each new component was checked once at full settings with the unmodified competition verifier, default shot count, a fixed salt and no seed override. The two chemistry builds had distinct salts. Costs are component costs, lower is better.

| Component | Shots | Cost | Result worth checking |
|---|---:|---:|---|
| Inverse square root | 200,540,928 | 60,127.77 | Worst error divided by tolerance was 0.998823 at x = 484 |
| DQI | 102,400 | 306,412,157,737.53 | 1 value error, 0 phase errors, full repetition factor 1.196731499 |
| Chemistry, input and recompiled | 78,016 each | 244,110,535.90 each | Both residuals below 0.020, gap 3.91489801 |

**Reachable states.** This table has 1,219 addresses, 75 angles and five 7-bit words per batch. The first forward call starts with zero words. Later calls see the preceding batch. The reverse traversal must restore it. Our separate MPS check covered 36,570 address, batch and direction combinations for each loader set. Address, scratch, word and phase mismatches were all zero. This follows the [host's input contract](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/discussion/753092).

Every HMR gets its own formal outcome, even when a classical bit is reused. Its coefficient starts at the measured wire value. A conditional Z toggles that coefficient by one wire and a conditional CZ by their product. Because these circuits have no outcome-dependent changes to wire values, the phase is linear in those outcomes. Removing `CZ q1 q2 if b143` from recompiled batch 0 at zero-based line 41,407 left the words correct and broke phase on 608 trajectories.

**Limits.** The inverse check on MPS used all 3,133,452 inputs under three fixed histories. Omitting the first phase rotation caused one mismatch. Flipping the low bit of the first W entry produced one identity mismatch in the separate seven-array check. A synthetic unit test of a conditioned decoder CZ detected its omission in 2,048 active lanes.

The approximate decoder passed a fixed set of 2,048 examples of weights 23–35. On separate boundary examples, all 128 syndromes at each weight 14–17 failed. The corresponding phase failures were 62, 77, 68 and 53. At weights 18–22 the sampled checks were clean. These targeted samples do not estimate the competition error rate. The original decoder author reported 0 and 2 value errors on two full draws, both with zero phase errors. Our own full draw had one value error. The private grader's error counts are unknown.


### Replaying the audit

The following MPS function is a readable, unpacked reference for the loader test. The reported run used a packed Metal implementation on the same KMX. A Mac replay needs PyTorch with MPS and CPU fallback disabled. Pass the exported KMX directory and factor file to the function. For the negative control pass the recorded deletion as `remove`.

The optional full-verifier function farther down uses the fixed conditions and writes an exclusive marker before its call. Neither audit is invoked in the packaging run. The saved `audit.json` contains the full original reports, including the DQI penalty, and separate receipts for the fixed examples.


## 5. Rebuild the exact archive

Use the competition input and Gauge-Prox V19 output with the accelerator set to None and internet off. Only the official SDK and verifiers are imported from the competition input. The linked notebook supplies a ZIP which is read strictly as data.

The checks below pin the full input archive, 18 source files, 14 verifier sources, both sets of 15 SDK exports and all 18 output files. They also compare the complete release ZIP against an independently assembled archive. Only the competition files go into `submission.zip`.


### Fixed checks and file identities

These are historical test records, included here so the exact inputs and the scope of each result can be inspected after download. The plot and the table above must agree with both these records and the current compilation.


## What to try next

A shorter instruction list can be useful even when the competition cost stays put. The next compiler objective is to penalize the longest dependency chain as well as the number of operations. A score improvement would require cutting a charged quantity, for example eliminating a nonlinear product while preserving its phase repair.

A separate exploratory fit lowered the predicted chemistry cost by only about 19 out of 244 million. That fit was excluded. The published factor is the exact V19 input. The public result for this rebuild can be read on the version page once Kaggle has graded it.


## Sources and licences

**Syed Asad Ali** is the original builder of the inverse-square-root generator, DQI decoder generator and chemistry loader compiler lineage. See the [original circuit portfolio](https://www.kaggle.com/datasets/syed3000/vqcc-own-circuit-portfolio) and inherited notice below.

* **Pinned input.** [Sargis Khachatryan, Gauge-Prox V19](https://www.kaggle.com/code/avazaku/gauge-prox-sign-copy-qrom?scriptVersionId=381915342) supplies the 18 compiled inputs. [V17](https://www.kaggle.com/code/avazaku/gauge-prox-sign-copy-qrom?scriptVersionId=381858634) precedes the joint weight and offset refit. [V16](https://www.kaggle.com/code/avazaku/gauge-prox-sign-copy-qrom?scriptVersionId=381798295) and [V15](https://www.kaggle.com/code/avazaku/gauge-prox-sign-copy-qrom?scriptVersionId=381323567) document the component changes.
* **Chemistry.** [Maoxin V5](https://www.kaggle.com/code/maoxin123/qcc-33-632-3-220-ccx-chemistry-loader?scriptVersionId=380582414) reports the nullspace cascade in batches 0, 1, 5 and 7, the batch 11 saving and the batch 2 control change. Loader and table work includes Aaron Flouro's team, [goodpjw2008](https://www.kaggle.com/code/goodpjw2008/qcc-shorter-chemistry-loaders-lb-33-62285), Team ThemBones, prvsiyan, ozertuu, jinusun and kozykappa. The coefficient lineage includes Atakan Aldemir, [Mirza Ishran V27](https://www.kaggle.com/code/mzishran/google-quantum-ai-public-input-chemistry-refit?scriptVersionId=380936809), [Kaliden Aiarys](https://www.kaggle.com/code/kalidenaiarys/vqcc-33-63239-lb-apex-dqi-chemistry-refit?scriptVersionId=381783078) and Sargis Khachatryan.
* **Inverse.** [Aaron Flouro V3](https://www.kaggle.com/code/aaronflouro/pushing-the-limits-bundle-apache-2-0?scriptVersionId=377279236) and the [V2 bundle](https://www.kaggle.com/datasets/aaronflouro/vqcc-33-62172-bundle/versions/2) document the 36-qubit inverse, the Win A fold, Elias T.-H. Shieh's deferred phase repair, maoxin123 and goodpjw2008. The bundle notice is included separately. Its older DQI and chemistry identifiers describe that release.
* **DQI.** [Vladislav Lavrentev, Lightning V16](https://www.kaggle.com/code/lightningv08/33-63237-dqi-early-measurement-qubit-reuse?scriptVersionId=381746379) uses earlier measurements and qubit reuse on [Kaliden Aiarys V3](https://www.kaggle.com/code/kalidenaiarys/vqcc-apex-chemistry-offset-refit?scriptVersionId=381298385). Other contributions include Tony Li, Team ThemBones, [Konrad](https://www.kaggle.com/datasets/konradbhopenottaken/qcc-light-mu-selector-dqi), [liuzewen123](https://www.kaggle.com/code/liuzewen123/qcc-dqi-zero-test-cuts-verbatim-33-17067), goodpjw2008, SomeJoint, David Pilny, Areeb Ali and dennis6886.

**Changes here.** This edition adds the affine compiler, the equivalence check, integration and an independent audit. The new code is Apache-2.0. Upstream compiled files retain their own terms and notices. This notebook reads them as data within Kaggle and builds new loader binaries. The original generator sources are outside its scope. The official SDK, Hamiltonian and verifier sources stay in the [competition input](https://www.kaggle.com/competitions/google-verifiable-quantum-circuit-compilation/data).

### Inherited notice

Copyright 2026 Syed Asad Ali. Apache License 2.0. Changes to the decoder and this notebook by Vladislav Lavrentev.

Lineage notice (Apache-2.0, Section 4(d): this NOTICE must be carried by every redistribution):
- The inverse-square-root generator, the DQI decoder generator (v12 and later), the chemistry loader compiler, and all circuits built from them are the original work of Syed Asad Ali (Kaggle: syed3000; dataset syed3000/vqcc-own-circuit-portfolio).
- Any redistribution of these files, or of works derived from them at any number of steps removed (a fork of a fork of a fork, however many levels down), must include this NOTICE (or its full attribution text) in a readable place, and must name "Syed Asad Ali" as the original builder in its credit or lineage line, before any later contributors.
- Improvements by others are welcome; please credit them after the original builder.


### Attribution files

The output includes an Apache 2.0 licence copy and the inherited attribution files. The earlier bundle's scores and hashes in its notice are historical.
