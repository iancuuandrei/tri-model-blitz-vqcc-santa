## TOPIC 753451:  (by , )

## TOPIC 753185:  (by , )

  - **yoyobar** (2026-10-30T04:03:47.697000): yoo~~ gpt-6 Astra has just developed a Inverse square root circuit that only needs 62 qubits, with cost = 101,002.54.

https://www.kaggle.com/code/yoyobar/lb-22-99-invsqrt-101-62-qubits

Amazing!

  - **** (2026-10-30T05:33:58.497000): 

  - **alex chilton** (2026-10-30T07:06:53.883000): yay girl! :-) excellent :-)

  - **** (2026-11-03T12:43:20.520000): 

  - **rikirinjani** (2026-11-04T05:56:53.100000): Thanks for the list. A few measurements of ours to add, all from the official verifiers or our own exact scripts on the box, done with AI assistance. Some are not nulls, just numbers that may save someone a run.

Chemistry (dfthcsos)

Dropping the least harmful copy of marculera's published (9,143,40) Adam table and refitting: L-BFGS 20,000 iterations gives error_2 14.464 mHa at (9,143,39), then 200,000 Adam steps (lr 1e-4 to 1e-5, kappa 5e-5) give 14.246 mHa, continuous, before 8-bit rounding. We stopped before the rounding finished, so we cannot say whether it passes the gate.
Cost of that run: on a Kaggle T4 the float64 Adam stage runs at about 11 steps/s (200k steps = 5.25 h), against roughly 400 steps/s reported on an A100. A T4's float64 rate is the limit; the second GPU of a T4x2 session is not used by this code.
DQI

The score's repetition factor has a floor: with 0 errors in the default 102,400 shots, the Clopper-Pearson bound at 2^-128 gives eps about 8.66e-4 and R = 1.1913. Any R below that needs more shots than the verifier draws, so only errors can move it, upward.

Salt check on one public 891-qubit decoder (the one in several 24.50 portfolios): default, s1 and s2 give 0 errors (cost 3.7538e11); salt s3 gives 1 value error, R 1.1913 to 1.1967, cost +0.46%. The version with one CCZ fewer (24.53 class) was clean on all four salts. Worth a few extra --salt runs before trusting a dqi file.

Static phase profile of that 891-qubit decoder (397,194 Toffoli-like gates): unextract 97.5k (24.5%), unconvert 55.8k, convert 54.3k, extract 53.4k, scan 44.3k (only 23 ancillas), unsynthesis 38.5k, synthesis 31.5k. All 51 ancillas are active over 94 to 95% of the circuit. That fits the peak-shaving null above.

Pointers to two closed DQI levers that dcvxzyk published as notebooks (credit to them): a sound static ancilla remap finds all 52 ancillas co-live from extract through unextract (best static Q' = 892), and caching the reverse inversions costs more than it saves 

  - **hengck23** (2026-11-04T06:09:14.950000): Go to the data repo and find the paper. Maybe the chemical structure can help in factorisation and compression

  - **rikirinjani** (2026-11-04T07:52:15.260000): Thanks hengck23, we followed this up. The repo's FCIDUMP is the competition file (byte-identical), and its README says the 76 orbitals are split-localized MOs ordered by the genetic algorithm in BLOCK, so the file order is already a structure-aware (DMRG) order.

We tested whether re-ordering the orbitals could do better, on the two-body integrals (fraction of sum of squares with both pairs (p,q) and (r,s) within |index difference| <= 8): random permutations 0.299 +- 0.016 (300 draws), file order 0.612, weighted Fiedler order of |K_pq| 0.612 to 0.613, reverse Cuthill-McKee on the top 10% of |K_pq| edges 0.620 (lower than the file order at band 16). So spectral orderings only tie the file order; nothing near a 3% gain. The file also has ORBSYM = 1 for every orbital, so there is no exact point-group symmetry to use.

Not tested: block seeding of the factors from the two-cubane locality, or the atom-class labels in the paper (the per-orbital class assignment is not in the files we could read). If anyone has the MO coefficients with atom labels, that would be the next thing to try.

  - **Mahmoud saad Elgharib** (2026-11-04T14:51:26.117000): Getting the cost down to around 100k with 62 qubits is a really smart approach to the circuit compile. 
😎 🆒️

  - **manwithacat** (2026-10-27T19:56:26.470000): Great list, thank you. A few more from our side, in no particular order. Numbers are from the local official verifiers or exact local analysis unless stated, and the work was done with AI assistance.

Chemistry (details and the tools to check them in our chemistry negative results notebook)

Rounding a fixed 12-bit factorization uniformly to 11-bit angles: verifier FAIL at 76.9 / 29.7 mHa. Precision has to be co-fitted with the weights.
Gauge and offset descent on public factors: H2_I gradient steps worsen cost in both directions (cusps at zero eigenvalues and zero weights); active-set projection 1.2e-5; pruning the weakest copy +0.29%; a fixed-word λ_eff refit −0.08%, decaying to about −0.13%. Consistent with mrmeows' ~0.5% bound.
A smaller dictionary at R = 1 with 10–11-bit words, (1,460,384) and (1,496,300): 20.5–22.4 mHa continuous against the ~17 needed, with Gauss–Newton gaining ~1e-4 mHa per iteration after 3,764 iterations. Capacity, not the optimiser.
Eckart–Young floors from the pair-space spectrum: R·C ≥ 290 for 20 mHa (307 for 15, 330 for 10). No shape below that passes however it's trained.
A shared eigenbasis for the factors: pairwise commutators barely better than random (0.148 vs 0.161), joint diagonalisation moves off-diagonal mass only 17.6% → 16.4%, and a greedy eigen-dictionary sits at 1,279 mHa at B = 496.
Dictionary-only search with an exact inner solve for the weights: public weights are within 0.5 mHa of optimal for their dictionary (19.466 vs 19.990), and dictionary-only L-BFGS loses to joint Gauss–Newton at equal wall clock (17.585 vs 17.072 mHa).

DQI

Dropping the gap flag from the Berlekamp–Massey state: even restricted to syndromes of correctable errors, 24 post-step states collide between the two flag branches, so the flag carries information.
Reusing the half-degree "Dialog" division in the reciprocal step: it divides modulo the wrong polynomial (E, where the map needs O² modulo σ = E² + zO²), so it can't be dropped in.
A phase-only s

  - **manwithacat** (2026-10-28T08:51:10.520000): Chemistry follow-up: block-aligned shapes at lower C. We tried to make a (10,129,46) shape from a public portfolio cheaper by moving to the block-aligned (9,143,42) and (8,159,42), which the cost model prices about 5–6% lower. We trained both from random initialisation on a free Kaggle T4: float32 Adam for up to 295,000 steps, then an hour of float64 L-BFGS on the official error₂ residual. Best error₂ was 25.8 mHa for (9,143,42) and 29.0 mHa for (8,159,42), before the 8-bit word penalty (roughly another 4 mHa by our calibration), against the 20 mHa limit. Short warm starts from the public factor had already reached about 22.7 and 29.4 mHa, so the long cold start didn't help. At these shapes, capacity runs out below C = 46 before the cost saving pays. One seed and one optimiser recipe per shape, so this is a negative result for this recipe rather than a proof. Local analysis only; nothing went through the hosted verifier.

  - **alex chilton** (2026-10-28T11:37:26.747000): thanks, that's a really useful set. one more from us: the givens tree. we re-encoded the same continuous C46 vectors exactly on 18 other trees and rounded to 8 bits - the starter tree rounds best of all of them (219 mHa vs 236 for a binary heap, relabelled orbitals +17-29%, chain or star +80%). the starter's own orbital numbering is worth

 about 20%. a staged round-and-refit on the best rivals is running now, will post if it changes anything.                                                                      

the eckart-young floor is the interesting one for us - R·C >= 290 against 460-496 in the public shapes means there is room on paper, the question is just whether anything can train down there.

## TOPIC 756131:  (by , )

  - **Tanuj Khattar** (2026-11-19T20:23:12.373000): As mentioned before, to be eligible for prizes, the submission must contain the logic that generates the entire kmb / kmx submission file. Submissions which take a public kmx / kmb file as input and perform further optimizations on top of it would not be eligible.

  - **Rishi Koushik164** (2026-11-20T04:02:39.700000): Could you clarify what counts as “the logic that generates the entire KMB/KMX submission file” for prize eligibility?

Suppose we run the official reference generator to produce the initial circuit, then apply our own optimization passes f1 through fn in a fixed order. Would an entry-point script that runs the reference generator and applies those passes, together with their source code and any required configuration or seeds, satisfy the rule? Can the passes live in separate modules, or does the complete pipeline need to be in one file or notebook?

It would also help to confirm whether calling the official reference generator is allowed, and whether the pipeline may write intermediate KMB/KMX files that it generates itself.

If possible, could you share a short example or checklist of what a prize-eligible submission should include so reviewers can reproduce the final circuit?

  - **Shivam Rajdev** (2026-12-11T04:40:45.520000): Hi Tanuj, thanks for the ruling above. Many prize candidates now build on generators that other participants published under Apache-2.0, so a yes or no on three cases would help a lot:

Running another participant's public Apache-2.0 generator unchanged, with its credits kept, so that it emits every kmb/kmx itself. Is that eligible, and consistent with the "own original work" warranty in C14(a)?
The same generator with our own changes. Is there a minimum share of the logic that must be our own?
A generator that reads a public Apache-2.0 fitted table (for dfthcsos, the words and weights in submission.npz) as data, while every kmb/kmx is emitted by code. Is that eligible, or must the table also come from our own code?

Thanks!

  - **James Day** (2026-11-05T23:19:03.663000): I believe the public reimplmentations are fine to use/relicense as Apache 2.0. I will make the original repository public under Apache 2.0 if the hosts are concerned.

I only made the repo private to prevent people from copying me as I commit additional optimizations. I don't intend to get anyone disqualified for my mistake (unintentionally configuring it to be public at first).

  - **D Chakraborty** (2026-11-06T04:56:38.797000): 

  - **Syed Asad Ali** (2026-11-12T21:32:27.080000): No guns needed on our side 😄 Our three generators (fusion, DQI and chemistry) are Apache-2.0 from day one, and the complete source is public. Fork it, rebuild it, improve it.
https://www.kaggle.com/code/syed3000/vqcc-own-circuit-portfolio-notebook

  - **Varnavas Tryfonos** (2026-11-09T17:31:45.547000): Hi James, thanks for clarifying that the public reimplementations of your decoder are fine to use and relicense as Apache 2.0. For prize-eligibility paperwork, would you be willing to publish a snapshot of the original repository as it was when it was public (just that commit, none of your later work) under Apache 2.0, as you offered? Or else state the licence of that version in a LICENSE file somewhere public? That would let everyone building on the public line cite a clear licence. Thanks for sharing the decoder in the first place.

  - **James Day** (2026-11-10T01:14:56.567000): Done: https://github.com/jday96314/QuantumAI-archive

  - **Charanno** (2026-12-08T07:29:03.090000): @Tanuj Khattar, thank you for the generator-rule clarification. To check we read it correctly, could you confirm with a short yes/no for each:

A team studies public notebooks, then writes its own generator from scratch that implements a publicly described technique (no copied code, no public kmb/kmx, no public tables). Every file is emitted by the team's own code. Is that eligible and consistent with the "own original work" warranty (C14a)?
A generator that includes modified Apache-2.0 public source code, credited and with its licence retained, emitting every kmb/kmx itself. Eligible?
For dfthcsos: may a prize generator use the official starter factorization/tables distributed with the competition?
Is reproducing the same verified score from the delivered code sufficient, or must the circuits be bit-identical?

Thanks!

  - **Sébastien henry** (2026-12-06T19:41:54.183000): Thanks @Tanuj Khattar for the ruling that a prize Submission must contain the logic that generates the entire kmb/kmx file. Three follow-ups would help many of us draw the line the same way:

Fitted data as input. Echoing Amanie El-Hajj's question: may a prize generator read a public Apache-2.0 fitted table, for dfthcsos the numeric words and weights in submission.npz, as data, provided every kmb/kmx is emitted by the Submission's own code? Or must the table itself also be produced by the Submission's code?

Stored search results versus stored circuit fragments. Many generators carry the selected outputs of randomized searches as data (fitted parameters, chosen rewrite sites, gate plans) and emit every instruction from code. Others ship compiled kmx fragments and concatenate them into the final file. Is the first acceptable and the second not, or where does the line fall?

Using another team's public generator. If a prize Submission runs a public Apache-2.0 generator written by someone else, credited as its licence requires and possibly with our own changes or passes, does that satisfy the generator rule and the "own original work" warranty (C14a)? Or must a prize Submission's generator be substantially the entrant's own work?

Thank you!

  - **Stencil** (2026-12-01T21:41:26.920000): Could the authors point us to a dated producer or placement certificate for the two stage-9 cache chains on the pre-cache GRID, the 96 retained stage-14 donor edits and spare lanes, and the 34 stage-6/8 port spans and dynamic lanes in Rithvik’s v5 DQI generator? For the hosts, if the generator ships those pinned placement records with source-generated cell bodies and phase cleanup, does that satisfy the whole-file generator requirement for prize eligibility?

  - **Amanie El-Hajj** (2026-11-22T17:56:13.173000): If a submission’s own code generates every kmx/kmb file, may that generator read a public Apache-2.0 fitted table (the numeric words and weights) as a data input? Or must the table also be produced by the submission’s own code?

  - **John K** (2026-11-10T02:58:44.457000): Thanks for raising this before the Nov 20 milestone. James's note that the public reimplementations can be treated as Apache 2.0, and that he will open the original under Apache 2.0 if needed, is useful. I would still like a one-line host confirmation that a prize submission which credits that lineage stays eligible under B5/B7 and C14a, so prize candidates are not left guessing.

  - **** (2026-11-08T05:11:14.813000): 

## TOPIC 761758:  (by , )

  - **milk frog elf** (2026-11-30T08:05:14.060000): My approach is rather blunt: I require my agent to implement architectural changes to the sub-agent design—specifically regarding the "clean context" mechanism—whenever the improvement rate stays within 2% for two consecutive rounds. Naturally, I provide ample information to facilitate this.

  - **Michael Timbs** (2026-11-27T10:41:24.330000): This is the meta task of the challenge. All of these things you mentioned are documented failure cases of AI research harnesses and this particular challenge is as much about solving those issues as anything else. It’s an open area of research

  - **** (2026-11-30T08:02:57.793000): 

## TOPIC 771910:  (by , )

  - **Mina Gayid** (2026-12-26T05:50:16.693000): The InvSqrt result is the one that worries me most, because 2,048 random shots passing cleanly is exactly the evidence I would have accepted. A failure rate of 228 in 3,133,452 is about 1 in 13,700, so a 2,048-shot sample misses it with probability around 86% — the test was never capable of seeing the bug, it just felt thorough. Your deterministic corner vectors are the right fix, and including the 256 addresses just above max_x is a nice touch: that window is precisely where a circuit can be wrong in a way the official domain never exercises but a private variant might.

On the DFTHC cliff, I read the C=44 row as a warning about optimising the wrong summary statistic. Retaining 99.76% of the trace sounds safe, yet error_2 lands at 0.02078 against a 0.02 gate, while the C=45 sample row keeps essentially all the trace and passes with error_2 at 0.01864. The retained-trace mean is averaging over exactly the components the gate is sensitive to.

One thing I would add to the kit: report the worst-case margin across gates rather than each gate separately, normalised by the gate threshold. When I am choosing between two candidate files, a single number like 'closest gate is at 94% of its limit' is what actually decides whether I trust the file under a different draw.

## TOPIC 761799:  (by , )

  - **Yorix.um** (2026-11-25T14:28:15.707000): You should need artificial intelligence to do the work like using Gemini neon can elevate your score to 33.5 + if you don't believe in me then you can also try it.

## TOPIC 771480:  (by , )

  - **Edwin Hauwert M.Sc.** (2026-12-22T17:55:00.260000): Thanks for asking about the structure and not only for code. Below is what we measured on public Apache-2.0 builds with the unmodified official verifiers. Credit for the circuits goes to their authors (Syed Asad Ali, maoxin123, Tony Li, Atakan Aldemir, Kaliden Aiarys, Moran Zavdi, manwithacat and others). Our own work here is the measurements and the negative results.

First, read the score formula. It changes which lever matters.

DQI = R(eps+) · Q² · T. Width counts quadratically.
invsqrt = Q · (Toffoli + T/4).
Chemistry = λ_eff · T · Q.

Using the geometric mean, cutting 1 % of qubits is worth about 2× more in DQI than cutting 1 % of Toffolis.

1) DQI: the key-equation solve

What we measured. M15 (a245d193): Q = 900, mean T = 315,701 per shot, max T = 316,817. R = 1.1913, with zero failures in 102,400 shots. The default salt and an independent salt agree to within 0.001 %.

The mean error weight is 31.05 out of l = 35, so the weight distribution sits close to the decoding radius. 70 × 12 = 840 qubits are fixed syndrome registers, which leaves only about 60 qubits of scratch.

Why "skip the solve on most shots" does not work.

The decoder acts coherently on a superposition of error patterns.
Gates may only be conditioned on legitimate classical bits: the MBUC outcomes M_j, which are uniform and independent of the data.
Early-exit flags like "discrepancy is zero" or "weight is ≤ k" are data-dependent. Measuring them collapses the DQI state, even if a per-shot simulator would accept the result. We consider this out of bounds in spirit.
Low-weight shots are rare anyway at a mean weight of 31.

Accepting rare failures does not pay either. At zero failures, eps+ is already 8.66e-4, which is the Clopper–Pearson floor for N = 102,400 and δ = 2⁻¹²⁸. Each failure that does happen raises R noticeably. In our model this costs about 0.05 leaderboard points per failing shot on the private salt.

Directions we think are still open:

Width, not T. Every scratch qubit freed is w