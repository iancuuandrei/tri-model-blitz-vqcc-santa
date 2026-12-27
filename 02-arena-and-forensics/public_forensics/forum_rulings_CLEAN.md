## TOPIC 753092:  (by , )

  - **manwithacat** (2026-10-28T01:23:56.383000): Thanks to Tanuj for the ruling, and to everyone who pushed on the ANGLE_k question. Following up on my earlier comment with something checkable. As before, this was done with AI assistance (Claude wrote the checker and ran the experiments under my direction), and my linear algebra is still mostly vibes, so please treat it as a tool to poke at, not an authority.

What I ran. First the sampled strict checker (random values in the word registers, not just the previous batch): no violations on any of the chemistry circuits I hold. Then a proof-style check of the contract, for all measurement outcomes rather than the 64 the verifier samples.

Result. 17 distinct chemistry circuit sets are proven (11 taken from public notebook outputs, the organisers' sample submission, and 5 of my own research builds), for every address, in both traversal directions and for all measurement outcomes, under both readings of the contract: the reachable-only one the organisers ruled is official (z = batch k-1 forward, batch k in reverse), and the stricter "XOR for every z" one. That's 34 checks with no counterexamples. The checker does see real faults: a deliberately shortcut toy (a loader that assumes z) passes reachable but fails strict, as it should, and removing one conditioned CZ from a real public family gives a counterexample at 142 addresses in each direction, which replays in kickmix.

Method. For each address and circuit, the kickmix semantics are encoded as XOR/AND over GF(2): one variable per bit of the target register (strict only) and one per measurement outcome. The check asks whether words, workspace or phase can differ from the specification. On every real circuit this reduced to zero by exact symbolic (ANF) evaluation after fixing the address, so the "proof" is an exact algebraic evaluation. A SAT solver (CryptoMiniSat) is the fallback and was exercised on the toys and on mutated circuits.

Limits, stated plainly.

Trust rests on my encoder of kickmix's semantics. It agreed

  - **manwithacat** (2026-10-28T01:28:30.540000): A quick note on why you might want this, because it's a subtle one.

The chemistry verifier tries 64 random measurement outcomes per address, seeded from your circuit's hash and a salt. The scoring README says the final grader must use a private, unpredictable salt, so the outcomes drawn at final scoring may not be the ones you've seen. A circuit with a fault that only shows up on a rare combination of outcomes (say a missing fix-up after a measurement-based uncompute, or a correction conditioned on the wrong bit) can pass every local run and the public LB, then fail when the outcomes are re-drawn, and a failed task sinks the whole submission.

An illustrative example (hypothetical numbers): a fault that triggers on 1 in 1,000 outcomes at a single address slips past 64 samples about 94% of the time, and a fresh draw hits it about 6% of the time. Sampling can only make that unlikely; the formal check says no outcome breaks the contract at any address.

So it's worth running once before you pick your final submissions if you've edited chemistry circuits, especially measurement-based uncomputation or hand-optimised loaders, or if you're building cheaper loaders on the reachable-only ruling (you want reachable PROVEN; failing strict is fine). It isn't a faster verifier or a score check: it takes minutes to half an hour and says nothing about cost. For what it's worth, it found no such faults in any of the 17 sets above.

  - **Tanuj Khattar** (2026-10-27T19:12:57.963000): The ANGLE_k circuits only need to satisfy the transformation on states reachable in the specified forward and reverse traversals (for valid addresses 0 <= a < N + R*B), not on arbitrary target-register inputs. This is also what the official verifier enforces. 

The explanation by @manwithacat above is correct.

  - **manwithacat** (2026-10-27T19:40:11.123000): Interesting. That implies a possible gain in chemistry. Circuits that only work on the inputs the algorithm actually produces are now confirmed legal. A word-loading circuit can therefore assume z holds the previous batch and use that to save Toffolis. @egortrushin (28th) says such circuits already exist. That makes it a concrete idea for a cheaper chemistry loader, and possibly part of how the private leaders are ahead.

  - **manwithacat** (2026-10-27T17:47:40.880000): Good question. I went through the paper's block encoding (with AI assistance) to see whether the strict reading is
ever needed. A caveat up front: my linear algebra is not particularly strong, and I'm partly going on vibes here, so
someone with a bit more youth and mathematical rigour may well offer a better analysis. Corrections very welcome.

Where ANGLE_k is used. In the block-encoding chain (App. A.4, Eq. 100), the word register z starts at 0. In the
forward chain, ANGLE_k is followed by Givens batch k for k = 0 … K−1, then Majorana select. The reverse chain runs
Givens batch k⁻¹ followed by ANGLE_k for k = K−1 … 0, then Inner†, reflect and square, and Outer†. Sec. III.3.6 and
App. A.1 describe exactly this: ANGLE_0 loads batch 0, each later ANGLE_k updates the register in place to batch k, and
the reverse traversal clears it again. The Givens rotations are controlled by z and do not change it, and nothing
else in the chain touches z. So whenever ANGLE_k runs, z holds batch k−1 of the current address on the way forward,
or batch k on the way back. In both cases the address register may be in superposition.

Why that's enough. These circuits act on basis states as classical reversible logic plus phases that are multiples
of π. A circuit that is exactly right (words, clean workspace, unflipped phase) on every basis state |a⟩|ϑ^(k−1)(a)⟩
and |a⟩|ϑ^(k)(a)⟩ is right on every superposition of them, by linearity. Those are precisely the inputs
recover_words_from_circuits simulates: every address, z reset to the previous batch going forward and to the current
batch going back. The "self-inverse" property in Sec. III.3.6 is then only ever used on those states, and the cost
model (one forward plus one reverse traversal) charges exactly those uses. As far as I can see, the XOR form of Eq. (72)
for arbitrary z is a convenient specification that the algorithm never needs.

If the organisers prefer the strict reading, it can be checked classically and cheaply: write random va

  - **Egor Trushin** (2026-10-27T17:32:28.197000): I would also appreciate clarification on this question, since solutions do exist that pass official verification and are correct throughout the prescribed forward/reverse traversal, but fail the XOR requirement for some other target inputs. Are such solutions considered valid submissions?
@ryanbabbush

## TOPIC 755427:  (by , )

  - **Fathin Dosunmu** (2026-12-11T15:32:17.963000): Hi, a quick rules clarification. For the final private evaluation and for prize eligibility, does each circuit need to be correct for every valid input state of its registers, or is it enough to be correct on the input states the provided verifier actually prepares? Knowing this before the merge deadline would help with picking final submissions. Thanks!

  - **Praveen Kannappan** (2026-12-10T16:04:09.080000): Thanks for raising this. +1. I would also value a short answer from the organizers before the merger deadline (January 13), because the answer changes which Task III designs are worth building.

To make the question easy to answer, here it is as two yes/no points:

Correctness domain. SCORING_README.md ("What a submission must do") defines each ANGLE_k as the reversible XOR oracle |a>|z> -> |a>|z XOR delta[k, a]>, and "Statistical interpretation" says that passing is "not a proof of exact correctness on every branch or every target-register input". Is a loader valid if it is correct (words, phase, workspace) only on the word states that the forward/reverse traversal from zero reaches? Or must it be correct for every target-register input z?
Final evaluation. Will the private leaderboard use the published verifier with new salts and nothing else? Or can there be extra checks or a manual review (for example during the winners' code and documentation review) that use the broader domain?

A "reachable states are enough" or "every z is required" answer would be enough for most teams. Thank you.

## TOPIC 755302:  (by , )

  - **Satvik Verma** (2026-11-05T03:36:06.417000): Following up on this question: could the hosts confirm whether resetting scratch qubits with R (instead of uncomputing them) is allowed when the scratch value depends on the input, provided the official verifier passes? A ruling either way would help everyone stay within the rules. Thank you!

  - **Hassan Mohamed** (2026-11-04T14:35:41.913000): +1. A ruling before the 20 Nov milestone would help everyone plan, because the answer changes the cost scale a lot.

One concrete data point: in the public DQI decoders, the uncompute half of the circuit is about half of all Toffolis. A circuit that clears input-dependent workspace with R instead of uncomputing it (or using HMR plus phase fix-ups) would pass the published verifier, since it only runs basis-state inputs. On a superposition input, though, it would no longer implement the phase oracle. The same applies to invsqrt's uncompute stage.

Could the hosts confirm two things?

Must final submissions be correct on superposition inputs, i.e. implement the stated unitary or phase oracle, not just pass on basis states?
Will the final review check for input-dependent R (for example with a randomised-input or symbolic check)? Or is the published verifier the whole spec?

We're not alleging anything about any submission. We just want to know which of the two design spaces we should be optimising in. Thanks!

  - **Syed Asad Ali** (2026-11-06T09:59:24.573000): Data point on the R question: the verifier already catches input-dependent R resets. kickmix's R randomizes the phase when the qubit is |1> ("if the target qubit is in the |1> state, this operation randomizes the phase"), and each x is simulated 64 times with seeded outcomes. Test: a passing invsqrt circuit plus "CX q0 q61; R q61" at the end fails with "x=5: phase error 5.000e-01 turns"; the same circuit plus "CX q0 q61; CX q0 q61" passes. So clearing input-dependent scratch with R does not pass; HMR plus phase fix-ups (or real uncomputation) is still needed.

  - **David Pilný** (2026-11-05T18:42:35.960000): Adding a concrete case to this question, since a ruling before the 20 Nov milestone affects how everyone budgets the next weeks.

In all three tasks, the verifier runs computational-basis inputs only, so it cannot distinguish (a) clearing an input-dependent scratch value by uncomputation or HMR + phase correction from (b) clearing it with R. On superposition inputs, (b) measures the scratch value and destroys the phase oracle. The size of the difference is large: in today's public DQI decoders, the reverse (uncompute) passes are roughly half of the mean Toffoli count, and in the public invsqrt circuits roughly a quarter. So the answer changes the achievable cost scale by much more than any recent public improvement.

Could the hosts confirm:

Must submissions implement the stated oracle on superposition inputs (so R on input-dependent scratch is disallowed), or is passing the published verifier sufficient?

If superposition correctness is required, will the final evaluation check it (by review or an additional test), and will circuits that rely on R resets be removed from the final leaderboard? (This connects to the open question in 755427 about the final evaluation scope.)

I am not using R resets on input-dependent values myself and am asking only so that everyone optimizes against the same rules. Thanks!

## TOPIC 752010:  (by , )

  - **Tanuj Khattar** (2026-10-27T22:10:36.597000): For prize eligibility, a circuit generator that produces the exact circuits must be provided. The requirement applies for all benchmarks and all prizes.

  - **Hossam Alayet** (2026-11-03T14:07:33.863000): Hello Tanuj / organizers,  two clarifications for a submission we are preparing:

(1) If a part starts from another participant's compiled circuit published under Apache-2.0 with no generator (e.g. a 62-qubit invsqrt .kmb from an Apache-2.0 dataset), and we deliver (a) the pinned input with its sha256 and licence record, (b) our Apache-2.0 code that rebuilds our final circuit byte-for-byte from that input, and (c) full verifier results, does that satisfy the generator requirement, or must the upstream author's generator also be delivered? Same question for a published Apache-2.0 numerical factorization table (chemistry .npz) whose author did publish a pipeline that itself imports the starter kit.

(2) If an Apache-2.0 generator we execute unmodified credits, by design only, a decoder from a GitHub repository that has no licence (its author said it was public by accident), does that design-level descent affect eligibility, provided no code from that repository is included?

Thank you.

  - **Jack Hsu** (2026-11-29T00:38:39.007000): @tanujkhattar @ryanbabbush

Thank you for clarifying that an exact circuit generator is required for all benchmarks and all prizes.

Could the organizers please clarify the following remaining questions?

Publicly licensed circuit generators: If a participant independently implements improvements to a publicly released Apache-2.0 circuit generator, preserves all required attribution and license notices, and provides complete reproducible source that generates the exact final submitted circuits, is the resulting submission eligible for prizes under Section C(14)?

Trained Chemistry parameters: May a Chemistry circuit generator consume a publicly licensed, hash-pinned numerical factorization (NPZ file) as input, or must the original numerical optimization pipeline also be provided and reproduce that factorization exactly?

Publicly licensed compiled circuits: If a generator consumes a publicly released Apache-2.0 compiled circuit and applies independently developed deterministic transformations, is that sufficient to satisfy the source-delivery requirement, or must the originating high-level generator for the compiled input also be available?

I would appreciate an explicit clarification on each of these questions so that participants can prioritize independently developed improvements while ensuring compliance with the competition's licensing, originality, and reproducibility requirements.

Thank you for your guidance.

  - **María Cruz** (2026-10-27T21:59:53.647000): Hi @ademvessell,
thanks for raising these detailed questions -- we are checking with the Google Quantum AI host team (@ryanbabbush) on the exact source-delivery expectations for upstream compiled artifacts and single-task prizes, and we will follow up here as soon as we have their confirmation.

As a general best practice in the meantime, prize-winning submissions are expected to include the complete code and generators needed to reproduce the submitted circuits and verify their open-source license lineage (such as the fully reproducible Apache 2.0 generator releases shared in Topic 752757). If an upstream notebook has been removed and you cannot verify its original license or reproduce how the compiled artifact was generated, relying on that unverified artifact carries a risk during winner verification.

We'll post a follow-up here once the host team shares additional details!

Best,

María

  - **Juan Bautista Islas** (2026-12-01T19:32:46.197000): Thanks @macruzbar  — is there any update from the host team on the pinned-input questions above (a public Apache-2.0 compiled circuit, or a trained chemistry table, used as a hash-pinned input to the generator)? Several of us are planning our final submissions around the answer. Thank you!

  - **Scotty** (2026-11-16T18:25:58.340000): Could you clarify the source-delivery requirement for solutions built from public Apache-2.0 circuits?

If we preserve all upstream notices and provide pinned input hashes, readable circuit tapes, deterministic transformations, an offline rebuild that reproduces the exact submitted bytes, and official verifier results, is that sufficient for prize eligibility (please say yes…LOL)? Or do we also need to provide the original high-level generators for every compiled ancestor?

For chemistry, may the exact trained word table be a pinned input, or does its original optimization/training code also need to be supplied?

  - **Saket Poswal** (2026-11-12T16:43:00.637000): A follow-up on the generator requirement: may the submitted generator take a published, Apache-2.0 compiled circuit (pinned by hash and credited) as its input and apply our own deterministic transformations to it, or must it build every circuit from scratch? Thanks.

  - **Rui Codex** (2026-11-01T20:21:28.683000): Thank you for the clarification. A follow-up on dfthcsos specifically: the angle circuits are produced by a generator from a factorization table (U, W, H2_I) that was itself obtained by numerical training (an optimizer run, sometimes on GPU).

For prize eligibility, is it enough to deliver the circuit generator together with the pinned trained table as its input (plus the training code and settings), even if re-running the training does not reproduce the table bit for bit? Or must the training itself regenerate the exact table?

## TOPIC 751951:  (by , )

  - **Виктор Донькевич** (2026-11-01T21:40:12.917000): здравраствуйте, (верификация - затем подтверждение, закончится тогда, когда некому и нечего будет добавить,  П.С - удовлетворяет, работает, улучшить - добавить: улучшают)

## TOPIC 756476:  (by , )

  - **pjmathematician** (2026-11-06T16:01:02.580000): Nice work, and thanks for sharing the code. I also independently arrived at both of your values, and can add the degree-six asymmetric case: μ_4(6) = 14 exactly, asymmetric algorithms included (rank 12 is excluded too), so no 13-term GF(4)-bilinear algorithm for GF(4096) exists at all.

Sketch: since no [13,6,7]_4 code exists (shortening gives a [10,3,7]_4, impossible as m_3(2,4) = 9), any rank-13 scheme has a tight slice, which after scaling is a frame: the projections of a GF(4)-basis of GF(4^6). V = W + span(frame) then has dimension 11 and holds no other rank-one, so the remaining 7 terms must lie on one projective line of M/V. Enumerating all frames up to Frobenius and Singer symmetry (4,485 configurations, 11.28M frames, 2.38e9 candidate lines) gives 0 hits, which also excludes rank 12; Griesmer covers rank ≤ 11 and CCMA gives the upper bound 14. I confirmed it with a brute force over all 63.4M bases, and a separate completion that recovers 763/763 planted rank-13 schemes yet finds none on the real tensor.

For μ_4(5) = 11 the same tight-frame method applies (no [10,5,6]_4 left code exists): all 15,597,604 tight-frame orbits give 0 hits. For μ_4^sym(6) = 14 I enumerated all C(455,4) windows of Veronese points, with 0 solutions.

  - **田村** (2026-11-07T02:14:04.340000): Thanks for sharing this! The asymmetric degree-six result closes the case we had left open. Really appreciate the independent checks and the detailed sketch.

  - **Dyst-0** (2026-11-07T17:16:37.733000): Thank you both. We reached the same values independently and have formal Lean 4 + Mathlib proofs of both. They include the asymmetric degree-six case, for every extension L/K with |K| = 4:

μ₄(6) = 14, as Mu4.Final.mu4_6_general: bilinRank K (LinearMap.mul K L) = 14 when [L : K] = 6.
μ₄(5) = 11, as Mu4.N5.mu4_5_general: the same with [L : K] = 5 and rank 11.

Here bilinRank is the least r with f(u, v) = Σᵢ aᵢ(u) bᵢ(v) cᵢ, for linear forms aᵢ, bᵢ and vectors cᵢ. The upper bounds are explicit CRT schemes checked by decide. The lower bounds go:

substitution to a hyperplane;
a pencil structure;
a normal form, with kernel-checked coverage tables;
an exhaustive search (about 2.4M candidate triangles for n = 6, none survives), whose completeness is proved in Lean.

Trust base: #print axioms gives propext, Classical.choice and Quot.sound, plus Lean.ofReduceBool and Lean.trustCompiler. The last two come only from native_decide in three finite searches that are too large for the kernel. Everything else is kernel-checked, and there is no sorry or axiom declaration.

Archive: sha256 58e138356aba88aa5af1763aa1aa0d6a506cab0c9024b812d1f6498745accd51, posted on 11-06: https://x.com/mathbbA/status/2118814683062730872. The repo has the archive, its unpacked sources and the proof as precise lemmas: https://github.com/Dyst-0/mu4-lean-proofs

Lean v4.28.0 and Mathlib v4.28.0. To build: lake exe cache get && lake build && lake env lean Axioms.lean.

Credit to 田村 for the first public proofs, and to pjmathematician for the asymmetric sketch. Happy to compare notes.

  - **田村** (2026-11-08T11:28:06.737000): Thank you for the formalization and the credit. Great to have machine-checked proofs for both values.

## TOPIC 771192:  (by , )

  - **pjmathematician** (2026-12-22T01:22:30.457000): Congratulations! Your team’s performance has been super impressive

  - **Syed Asad Ali** (2026-12-22T10:56:26.377000): Congrats Tony! You did it!

  - **Md Boktiar Mahbub Murad** (2026-12-22T07:13:50.873000): Congratulation! Impressive performance

  - **Sinan Calisir** (2026-12-22T18:42:03.003000): Congrats!!

  - **yash bhaskar** (2026-12-22T06:28:29.520000): Congratulations!!

## TOPIC 762203:  (by , )

  - **chris** (2026-11-27T15:20:05.733000): Gemini Neon with a big CPU so far. I've made several attempts at "interesting" ideas using a TPU too, but so far they haven't been super helpful. (Although I do think the very best solutions at the end will have to have some unique insight, instead of just grinding away)

The pace of the best public score is relentless! 😅

  - **jazivxt** (2026-11-28T01:31:33.240000): I cant even get Codex to give me one good optimizer after two weeks of almost dedicated token and reset use while the public leaderboard is now catching up to the top of the leaderboard by a margin of about 2K that's awesome!  Love it, we probably have to do this competition without AI again, great work Kaggle Team!  Happy Kaggling

  - **Yashas** (2026-11-28T01:50:44.380000): it is not about the method, each method might get u 400 or if lucky 800-900 (im just talking numbers here, it depends) but u dont need intelligent models or more codex agents, u need cpu power

  - **PC Jimmmy** (2026-11-27T06:03:45.007000): hmm - 31st out of 3283 - seems like Darren should be sharing his secret sauce  :)

  - **ZBoyn** (2026-11-27T12:20:48.793000): I'm curious how much compute everyone is throwing at this so far (setup or CPU/GPU hours). Does scaling up compute directly translate to a higher rank here, or is the gap still mostly algorithmic?

  - **Amin Ebrahimzadeh** (2026-11-27T12:23:53.643000): Definitely the CPU! I have to admit that I’ve spent 3,000 credits so far. But I’m looking for someone who has more credits.

  - **hope1337** (2026-11-27T14:24:29.043000): GPU here, you are isane bro, I can't keep up with you;)

  - **Amin Ebrahimzadeh** (2026-11-27T14:31:46.453000): You did a great job. I wish you were a solo participant so we could have teamed up. 

Why are you using a GPU? How much have you burned through so far?

  - **hope1337** (2026-11-27T14:37:24.847000): After reading through many solutions, I noticed that relying solely on CPUs is quite common, so I decided to try something unique. I hope to share this interesting idea with you all after the competition. Regarding the GPU burning costs, I can't share that just yet as it's a secret for now ;)

  - **wilan** (2026-11-27T23:00:21.640000): For my code - GPU gives a speed up of around 5-7x over my 16c/32t cpu. However if you have lots of cpus- it’ll still be better overall unless you start processing multiple GPUs.

  - **hope1337** (2026-11-27T06:45:52.787000): Relentless working, my friends. Wishing the best to you guys

  - **wilan** (2026-11-27T04:10:23.973000): I think it'll be hard at this stage to get them to disclose - it's part of their secret sauce in a way.

  - **Maria Aqdas** (2026-11-28T01:30:39.970000): Seeing 1k+ CPU hours and 3,000 credits in the replies makes me feel a lot better about my own setup! Definitely seems like both heavy search and clever pruning are needed to climb the leaderboard.

  - **Yashas** (2026-11-28T01:49:57.123000): no man, the thing is most went in exhaustive searches finding nothing… when i was climbing fast (2k in a day) fastest anyone on lb, it took lot less compute, lowest hrs means lowest compute than top 5 but then i doubled down on that , it had exhausted in prrl searches, thats the mistake i made. im rethinking my whole setup rn, my point is as u do more searches youll need more compute, the point you're on is comparitively easier than the higher scorers

  - **Yashas** (2026-11-28T00:57:14.370000): iit is just cpu man, when i was #1, i spent 1k cpu hours

  - **OverfitOracle** (2026-11-27T06:35:26.043000): Dedication and keep working.

  - **SANNNNN** (2026-11-27T04:29:15.960000): i bet some custom pipeline, antigravity and gemini

  - **Yashas** (2026-11-28T00:57:49.140000): claude + codex + devin , every agent is unique and finds something new, neon found patterns opus and fable couldn't

  - **wilan** (2026-11-28T23:23:17.773000): Yeah I found the same, I use Neon/carbon as a sort of idea generator/pipeline/code critique on what Claude (opus 5.5) produces. A lot of times it doesn’t produce anything useful but on the odd occasion it does.

## TOPIC 760300:  (by , )

  - **Mohamed EL Ghazali** (2026-11-20T00:59:52.663000): Thank u for putting this together really interesting stuff Hadn't looked into some of these connections before and there are some promising ideas here
Appreciate u sharing

  - **Georgy Mamarin** (2026-11-21T07:25:28.997000): Since I posted this, four public pieces have added to it.

Section 1 (MCM). ishankarnick found that about 15% of scored targets have the form q·B + r with a small q and a tiny r (Hidden Bases and What Didn't Work), and pardheev describes many targets as m * a_i * a_j + e for a few hidden atoms (6 suggestions). Under ishankarnick's notebook I asked whether the programs build a multiple such as 11·B instead of B itself. In his 132,716-instruction programs some do: B, or g·B with g the greatest common divisor of that base's multipliers, appears as a non-target value that is not next to any target for 128 of his 1,019 bases, against 0 to 5 for random bases of similar size. An earlier version of this comment said 729 here; most of those hits were the value one small correction away from a target, which half of all targets have whether or not they sit on a base. In scored_0436, for example, the program squares 468,027 to get 11·B, up to rounding, and builds the targets on that base from the square with small multipliers and a correction. When they do, they share one multiple of B and the small multipliers, since any register can multiply any other; MCM, with only adds and free shifts, shares partial sums instead.

Section 2 (exact search). hhhhhokk posted a proof that for the generalized problem even deciding whether one instruction per missing target is enough is NP-complete (NP-hard with 48 registers). He notes that this doesn't classify these fixed puzzles, and his practical point fits section 2: a program that meets that bound is provably optimal.

Section 4 (stochastic search). goodpjw2008's LNS + CP-SAT Recombine deletes a neighbourhood of k instructions and rebuilds it with at most k − 1, accepts equal-length rewrites with probability 0.3, and after 200 such moves without progress lets a cone grow by up to 2 instructions. That last step is STOKE's idea of accepting a worse program, and in his 60-puzzle test it found 5 instructions against 2 without it. His list of 

  - **Amin Ebrahimzadeh** (2026-11-21T07:32:32.463000): good job 👏