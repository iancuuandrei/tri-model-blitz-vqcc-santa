# DQI Wave 11 at 889 qubits

**307.466243852B official mean, 307.466267135B engine mean, Q = 889.** Google reported zero value or scratch errors and zero phase errors in 307,200 shots. The native engine reported zero of either kind in 512,000 shots. The three overlapping receipts agree exactly, so the two providers cover 512,000 distinct scheduled inputs together. A historical replay outside those draws still fails.

The result misses the supplied public reference of 304.332B by **3.134244B**. At the same width and zero-error repetition factor, the official mean needs another 3,330 uniform Toffolis per shot removed to beat that reference, 4,213 to reach 303.5B and 6,869 to get below 301B. No submission or upload was made.

## Program and draws

The program has 327,469 static Toffoli-like gates, 67,835,041 operations, 97,542 classical bits, reaction depth 23,172 and 600,576,000 bytes. Its SHA-256 is ef75dc95193125531596829b2e00df9c88e15cbb9f5a9893f66cdd88aa60c501. The source archive has SHA-256 7ff5af6fe753b63a8f8d2bf8ace4601648c5c0135c677452fd42eb9558dc365a. Both are covered by SHA256SUMS.txt.

All five engine draws and all three Google draws passed. Each cell in the score columns is a separate 102,400-shot draw in billions. The aggregate score is the arithmetic mean of those draws. No confidence bound was recomputed on a pooled sample.

| Salt | Charged T per shot | Engine B | Google B |
|---|---:|---:|---:|
| empty | 326,578.430410156 | 307.466460349 | 307.466460349 |
| wave11-dqi-A | 326,578.081640625 | 307.466131991 | 307.466131991 |
| wave11-dqi-B | 326,578.089316406 | 307.466139217 | 307.466139217 |
| wave11-dqi-C | 326,578.216484375 | 307.466258943 | — |
| wave11-dqi-D | 326,578.308076172 | 307.466345175 | — |

For each zero-error draw the effective error bound is 0.000866058730166 and the repetition factor is 1.191260464812. One charged gate costs about 941,478.16 score units per shot. The five-draw mean is 326,578.225185547 charged gates. Recalculating the score from the exact integer CCX, CCZ and CSWAP totals is independent of the stage model.

## Where the savings came from

Two structural builds were made with the same node order, parameter choices, shift distribution and declared verification salts. The first build removed 19 static gates from the final Wave 10 schedule. It scored 307.640344836B on five engine draws. All three official scores for the earlier 327,654 build also matched the corresponding engine scores. Its official mean was 307.640328663B. The second build used a new 19-Toffoli GF(64) reciprocal at all 185 narrow sites, saving another 185. Both builds met the 308.189B official-run trigger. Only the better circuit is retained.

- Seven earlier zero flags are measured immediately after their swaps. Their original phase corrections run on return when the flags are reconstructed. Fourteen affected reciprocals can now use a transformed GF(4) place, increasing that count from 28 to 42.
- Five nonoverlapping product reuses survive exact symbolic checking, two in extraction and three on return. A reset wire holds the first product. A CNOT substitutes for the second multiplication, followed by measurement and a classically conditioned CZ. Of the proposed repeats, 339 in converter return, 495 in synthesis return and 81 in terminal return lacked a verified free host in this pass.
- The inverse uses six input and six work qubits. Six mixed products compute the norm and three additional projections. Three gates invert the GF(8) norm. Four products recover the first scaled half. Computing one product of the second half before two erasures makes both phase corrections possible. Five further products complete the result. Across the 185 sites this includes 42 transformed inverses and 14 retained-child phase computations. The wider 17-Toffoli schedules remain in use. The outer transformed inverse now costs 63, the retained-child quotient phase costs 76 and the large streamed phase costs 218.
- The field tests cover all 64 reciprocal inputs and all 4,096 parent inputs, with eight measurement seeds, plus all four incoming zero-mask patterns with 16 seeds. Dropping the high source-mask payment caused 222 phase errors in the isolated negative control. The independent Boolean proof also checks the erasure identities. No 15-gate or 18-gate schedule was established. The bounded non-tower SAT attempts exhausted their budgets.

The unlowered emitter counted 327,814. Rewriting the border and seven terminal jets removed 315. Terminal reuse removed 22 and merging removed three. The five verified cache intervals then gave 327,469. The improvement against the final #40 circuit is **204 static gates**. At fixed zero observed errors this is about 0.192B. The larger score change versus historical runs includes different observed error counts.

## Stage reconciliation

The middle columns compare static costs. The last two columns include the actual conditional operations. The cost breakdown below uses the five-draw means unless specified otherwise. The detail CSVs in evidence.zip give integer gate-shots for every charged extraction and converter call path. The Chien charge is the simulator total less the replayed non-scan counts.

| Stage | #40 static | Release static | Saved | Engine mean | Google mean |
|---|---:|---:|---:|---:|---:|
| Extract | 55,604 | 55,558 | 46 | 55,558.000000 | 55,558.000000 |
| Terminal | 6,347 | 6,347 | 0 | 6,347.000000 | 6,347.000000 |
| Synthesis | 27,720 | 27,720 | 0 | 27,720.000000 | 27,720.000000 |
| Converter | 41,979 | 41,956 | 23 | 41,956.000000 | 41,956.000000 |
| Chien | 44,031 | 44,031 | 0 | 43,993.787463 | 43,993.786423 |
| Converter return | 47,364 | 47,324 | 40 | 47,141.218447 | 47,141.224076 |
| Synthesis return | 36,135 | 36,102 | 33 | 36,099.939891 | 36,099.943672 |
| Terminal return | 7,747 | 7,747 | 0 | 7,357.013180 | 7,357.023639 |
| Extract return | 60,746 | 60,684 | 62 | 60,405.266205 | 60,405.222646 |
| Total | 327,673 | 327,469 | 204 | 326,578.225186 | 326,578.200456 |

The five-draw S1 total including terminal is 129,667.279385. S3 totals 89,097.218447. Compared with the user-supplied M28 totals of 122,342 and 82,789, the remaining differences are 7,325.279385 and 6,308.218447 respectively. Those are contextual comparisons across builds. The exact deltas in the table are relative to the archived #40 static ledger.

**S1.** Extraction return exceeds forward by 4,847.266205 gates per shot. Fifteen carry quotient phases account for 3,265.531029. Narrow second reciprocals add 1,071, wider reciprocals add 186, and the first and second carry rebuilds add 99 and 197. Other changes, including chart exit, previous flags, zero-test erasure and the final pivot, net 28.735176. The double recurrence is 38,205 in each direction and the four-step cubic interpolation is 2,182 in each direction. The inherited interpolation evaluates a degree-three correction at four points once, reusing it for the later nodes. It does not pay the carry masks. Terminal return has a further 1,010.013180 excess.

**S3.** Forward costs 41,956 and return costs 47,141.218447. The 5,185.218447 difference includes 4,138.946738 for the Hermite cells and top traces when the 366 gates already fused into the forward walk are counted with them. The other changes net 1,046.271709. On each side the scalar transforms cost 10,752, polarized three-row transforms 5,520, and cross interpolation 6,600. The paired transform already shares its correction at sizes 15, 13, 11 and 9. There is no verified public call ledger here that identifies a matching 1,700-gate excess in the forward pass.

For an ordinary cell let U = su and V = sv + au. The return forms sV + aU = s²v, takes two conjugate products, and shares one reciprocal of the norm of s. Its static bill is 396 for four extension products, 42 for the norm, 64 for its inverse, 168 for four base-field scales, 42 for norm recovery and 27 for the final inverse phase. This gives 739. Separate closures cost 775 and flipping the source costs 753. Each alternative passed 24,576 unit cases at the same 24-qubit scratch limit. The current 739-gate path was retained.

**Multiplier accounting.** The new census separates 2,935 quantum calls from 172 calls with classical operands among the 3,107 calls to the 42-term routine. The 39 endpoint products contain another 78 equivalent base-field products and the aligned blocks contain 360, giving 3,373 raw quantum 42-term instances under this grouping. The raw trace also contains 516 separate 99-gate extension products and 798 paired 62-gate blocks. Counts precede lowering and guards. The public note about shortening 3,440 copies does not establish a uniform one-Toffoli saving. The public six-wire cache concerns repeated column products with specific control relationships. This build imports no public circuit binary.

## Alternative converter checks

The direct cofactor identity suggested by Neon #5 was tested on the actual quadratic descent. For each row the child equation is C s + E v = (N + C h)/m, with A = mC + rB and B = mE + qC. Set p = (qv + h)/B modulo m. Then Q = s + (qv + h + pB)/m and R = v + pC + rQ satisfy A Q + B R = N. Combining the two rows gives the unscaled scan numerator. All 1,024 random degree-35 cases matched the archived packed return after applying the public P² multiplier modulo D. Leaving out that adjustment changed all 1,024 values. The mask multiplier could be changed in a different scan implementation.

Materializing both full cofactor pairs beside the unchanged source needs 32 additional field words, or 384 qubits. The live decoder has room for 24. A second implementation streams a single masked evaluation of the scaled recurrence in those 24 qubits. All 1,536 projection checks passed. The measured cost is 1,344 per evaluation. Thirty-five repetitions cost 47,040 before descent, and a phase projection alone does not supply the in-place coefficients. The quoted 8,976-gate removal is a gross opportunity. No net saving of that size was obtained.

On 32,768 paired synthetic locators with archived padding and the current omitted points, a fixed split-root walk had 235 singular pivot events. The irreducible walk had none in that sample. Seven of the synthetic locators also hit three selected scalar roots. These counts are outside the official and engine draws. No new guard bank or split-root arithmetic was added.

## Diagnosis of the rare errors

The #39 report measured 308.412467306B in the engine and 308.761546807B officially. Its two failed shots were in wave10-dqi-B. The final #40 report measured 308.223391627B, with one failure in wave10-kf-C and one in wave10-kf-D. The 308.188968366B figure in the brief belongs to the intermediate 327,681-gate circuit. Different hashes generate different test inputs. I regenerated the old batches with their original hashes, salts and measurement streams and held those samples fixed across circuits.

| Historic origin | Batch | Lane | Error weight | Old wrong bits | Release wrong bits |
|---|---:|---:|---:|---:|---:|
| #39 B | 91 | 198 | 27 | 419 | 0 |
| #39 B | 172 | 81 | 32 | 409 | 0 |
| #40 final C | 187 | 160 | 33 | 400 | 0 |
| #40 final D | 306 | 73 | 33 | 432 | 0 |
| #40 interim B | 4 | 109 | 34 | 403 | 0 |
| #40 interim B | 249 | 211 | 31 | 440 | 426 |

- Weight 27, shift 3,710. At extraction node 9 a zero first head triggered a tail swap even though the derivative component was 8,145,684. The key denominator included (x² + x + 2308)² and one copy of x² + x + 2140. At converter level 7 the first residue was 3,102. A was exactly (375 + 1217x)B. The second residue of C = (A + rB)/m was zero, and division lost nonzero inputs. Both recovered key words differed by 228 bits.
- Weight 32, shift 673. Extraction node 7, field index 8, had an unguarded zero pivot with nonzero numerator 0x1cff4a and derivative 0xb11a7f. Multiplication by inv0(0) erased information before the guarded region. The same kind of early zero appeared at nodes 8 and 4 for the final #40 samples.
- The remaining weight-31 counterexample had a zero first residue in the historic level-7 converter. Its old divisor was 1577(x² + x + 2055). The release still fails that selected lane, even though the five qualifying engine draws are clean. The observed zeros are sample results and do not prove a zero population error rate.

The independent unhoisted recurrence agreed with the traced input triples through the first exceptional pivot, or through all 15 checked checkpoints. The original failures also reproduce on multiple historical builds when inputs are held fixed. This evidence does not isolate a defect introduced by the cubic interpolation. The new order reduces a weighted XOR objective from 40,456 to 34,408 in a dynamic program covering 7,756 states, preserving the prefix, polynomial modulus and endpoint constraints. The new order is (0, 1, 2, 15, 13, 11, 14, 7, 12, 10, 9, 5, 3, 8, 16, 4, 6). That objective is local. It does not predict total operations. The order bypasses the four requested final-build failures without removing the general singularity. There was no salt selection, seed sweep, hash padding or fixture-specific correction.

## Reproduction and limits

The archive contains an Apache-2.0 LICENSE, NOTICE, SPDX headers, source hashes and upstream attributions. The original m4 arithmetic witness is retained with its attribution to the published GF(8) table. No rights in the separately distributed Google dependencies or cited papers are reassigned. A recursive input check found zero KMB or KMX circuits among the 527 hashed source files and nested source members. The clean rebuild reproduced all 600,576,000 bytes and the resource ledgers. See README.md in source.zip and EVIDENCE.md in evidence.zip for instructions and the evidence map.

Native runs used CPU only, one or two active computation threads per job, with capped Windows jobs and WSL scopes. The unmodified Google verifier was invoked by its CLI in WSL with --max-workers 2, an affinity of two CPUs, a 3,520 MiB memory limit and swap disabled. The included process-local C++ allocation shim backs allocations of at least 512 MiB with temporary files in the workspace. It does not change verifier code, the circuit, scoring or the native simulator. The observed peak for the final three-draw verifier scope was 2,778,730,496 bytes, with zero OOM events. The verifier SHA-256 was f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65 and the Kickmix module SHA-256 was c66b3216c4029e0cdfd09054306aa0feadf53ab2f50c1164e37f752874e5005e.
