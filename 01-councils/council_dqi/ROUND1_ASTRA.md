# DQI council 3 • Astra • blind round 1

**I found 545 raw static Toffolis of candidate reductions at Q ≤ 889. Budget 540 against the released #47 after retiring five existing cache credits. The 4,500–10,000 goal is unmet.** With the same zero-error multiplier and otherwise unchanged charges this projects to about **306.958B**, still 2,790 charged gates above the supplied 304.332B reference and 8,453 above the strict 299B cutoff. No new circuit or salt result is claimed.

The useful results are a normalized return for the two reset carries, an in-place interpolation schedule, a sequential two-division Hermite schedule, and an exact obstruction to shortening the three present multiplier dictionaries. I would test the first two changes together. The Hermite change is separable. The paired synthesis lookahead is a negative result.

| Local change | #47 raw T | Proposed raw T | Reduction | Peak including data |
|---|---:|---:|---:|---:|
| Reset node 1, affected queries and carry only, both directions | 471 | 384 | 87 | 888 |
| Reset node 2, same scope | 1,704 | 1,518 | 186 | 888 |
| Cubic interpolation, both directions | 4,368 | 4,200 | 168 | 888 |
| Eight return cells including the top traces | 6,584 | 6,480 | 104 | 889 |
| Five old cache credits conservatively forfeited once | | | −5 | |
| **Static reduction against release under the stated lowering assumptions** | | | **540** | **889** |

The operation counts are schedules priced with the existing arithmetic primitives. The tests compare exact finite-field values and independent HMR sign coefficients at the changed interfaces. They neither emit a physical gate netlist nor test the full decoder. The arithmetic primitives' internal phase contracts, memory allocator, postpasses and exceptional states still need native integration checks. In particular I did **not** obtain a 3,000-gate synthesis win, a sub-620 Hermite cell, a rank-57 paired product, or an all-input correctness guarantee.

## Scope and evidence

I read the requested #47 report and its source and evidence archives, the #32 service bound, the prior beyond-QV2 dossier and the official local verifier. I kept #47 read-only, used native Windows CPU execution, and did no WSL run, circuit build, binary substitution or upload. This is the independent first round.

- The source SHA-256 checked against the archive is **7ff5af6fe753b63a8f8d2bf8ace4601648c5c0135c677452fd42eb9558dc365a**.
- The release receipts name circuit **ef75dc95193125531596829b2e00df9c88e15cbb9f5a9893f66cdd88aa60c501**. I used the three Google rows from the release section, excluding the interim candidate. They total 307,200 shots, with no reported errors. The five engine draws include these same three. The report's surviving weight-31 historical counterexample remains open.
- The local Google verifier specifies Q² times mean charged gates times the one-sided error multiplier. At N = 102,400 with zero observed errors, ε₊ = 1 − 2^(−128/N) and R = 1.191260464812. The archived T is 326,578.200456. Recomputed score is 307.466243852B. The release raw count 327,814 minus 315 jet/border, 22 retention, 3 merges and 5 cache credits gives 327,469. The isolated projection assumes the other lowerings survive and gives 326,929 static T. HMR guards make the effect on charged T slightly different. A changed circuit would also change the verifier's samples.
- The exact script receipt is in [results.json](scripts_astra/results.json). The serial run had an 180,000,000-byte Windows process memory limit and a 53,768,192-byte observed peak working set. The test scripts use the Python standard library. Run the following in the council directory with the original archives in place.

~~~powershell
& 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe' -B -S .\scripts_astra\verify.py
~~~

### Reconciliation of the target

| Stage | Forward | Return | Difference |
|---|---:|---:|---:|
| Extract | 55,558 | 60,405.223 | 4,847.223 |
| Terminal | 6,347 | 7,357.024 | 1,010.024 |
| Synthesis | 27,720 | 36,099.944 | 8,379.944 |
| Converter | 41,956 | 47,141.224 | 5,185.224 |
| **Return premium** | | | **19,422.414** |

S1 including terminal is 129,667.246 and S3 is 89,097.224. The two gaps against the supplied M28 figures are 7,325.246 and 6,308.224. Nothing in #47 identifies M28's live width, sampled errors, attribution boundaries or exact calls. Assigning those gaps to a particular implementation would be speculation. Even erasing every S1 and S3 return premium leaves about 1,468 and 1,123 gates of those gaps, respectively. Matching the two supplied totals at Q = 889 would require changes on forward work as well, or a different attribution. No such matched implementation is established here.

## 1. Normalize the derivative after dividing the first two pivots

See [pivot.py](scripts_astra/pivot.py) and [tensor_check.py](scripts_astra/tensor_check.py). Source anchors are stack/code/confluent_ext.py lines 414–455 and 678–781, carry_flip.py lines 13–37, hoist5.py lines 15–56, and polarized_gf16_kernels.py lines 1480–1591. This change only applies where the incoming carry is one and the outgoing carry is independently reset. The original placement fixes nodes 0, 1, 2.

Use F = GF(4096) modulo 0x1053 and L = F[θ] with θ² = θ + 2048. All sums below are XOR. At node 2 let p,A,B denote the first three head evaluations. Let q0,q1 be the public nonzero modulus values, g0,g1 the B-step radical multipliers, and s the square root of A's slope. Write Y,R for the raw value and derivative inputs. The original value queries give

~~~text
n1 = (1 + p Y)/q0
n2 = (Y + A n1)/q1
n  = (n1 + B n2)/q1
G  = 1/n
C  = G n2
V  = q1 + B C = G n1
X  = q1 C + A V = G Y
G  = q0 V + p X
~~~

The last three equalities follow by multiplying the three queries by G in reverse order. The change is to divide **raw R** along with n2. Keep Z = G R. At the second-head boundary the normalized derivative is

~~~text
E = (Z + g0 X + q0 s V + q0 g1 C)/(q0 q1).
~~~

This E equals the archived e/n. The head-specific slope offset, reciprocal, square, and both node views are unchanged.

**Forward.** Perform three ordinary queries, invert n as before and scale n2,R into C,Z. Measure G. Use the released register and the one 24-bit helper to form V and X. The archived joint B kernel emits B C and g1 C with different output placements. The A kernel emits A V and s V. Add g0 X with a single extension product. Pay the G mask from q0 V + p X by linear and masked quadratic phases. Measure X against q1 C + A V, then V against q1 + B C. The two words are available again. Keep the existing wide second reciprocal.

**Return.** First undo the second-head transform. Multiply E by q0 q1. Reconstruct V while adding q0 g1 C. Replace C by X in place by public scaling and A V, simultaneously adding q0 s V. In the released carry register form G from q0 V + p X, simultaneously adding g0 X with the joint kernel. The second derivative is now Z. Erase V against (G + p X)/q0 with a classically masked bilinear phase. This is the step that avoids recovering the original C before the reciprocal flip.

Invert G to n, repay the old n mask, multiply X and Z by n to restore Y,R. Keep the existing two-target quotient phase at n. Its three terms now recover 1/n, Y/n and R/n. Repay the original raw-R mask directly. Measure n and reuse those wires. Make n1 and n2 in the two free words, repay the original n2 mask and the new n mask from (n1 + B n2)/q1. Erase n2 then n1 against their defining bilinear queries. Restore the public carry one. Every auxiliary deletion has a linear or bilinear witness, or the pre-existing inverse/stream contract.

**Node 1** has n = (1 + pY)/q0, C = GY, G = q0 + p C and E = (Z + g0 C)/q0. The return joint B product reconstructs G while removing g0 C. After unscaling, erase n against its single defining equation. This saves the complete separate carry rebuild on return at a cost of 12 extra gates on entry.

| Subschedule | Old forward | New forward | Old return | New return |
|---|---:|---:|---:|---:|
| Node 1 | 186 | 99 + 99 | 99 + 186 | 186 |
| Node 2 | 186 + 183 + 186 + 198 | 297 + 186 + 183 + 99 | 396 + 186 + 183 + 186 | 186 + 183 + 186 + 198 |

**Scratch.** At the forward normalization the 24-bit carry and 24-bit work bank become V and X only after measuring G. On the way back V takes the 24-bit work bank, C is overwritten by X and the released carry holds G. V is erased before the inverse. The final two queries take the released n and the scratch bank. No tail flags are live at these nodes. The early peak is 840 + 48. This design does not generalize by simply resetting every later carry. At later nodes the next raw words have already been scaled, and the longer recurrence would have to be charged.

**Checks.** 8,192 regular trials at each node, 4,128,768 sign-coefficient comparisons across both, no mismatches. Dropping designated payments exposes 196,250 and 294,602 differing coefficients. The three actual joint B tensors were re-derived from the archive and checked on 1,728 binary basis pairs. Both forced zero-pivot tests are excluded. When n = 0 the inverse identity for G fails. Treat equivalent behavior on the singular branch as an unresolved integration test.

## 2. Keep the linear correction polynomial across all four interpolation samples

See [extract.py](scripts_astra/extract.py). The parent is hoist5.py lines 59–165. Let B = b0 + b1 x, S = √C1 and κ1 be the node-1 modulus constant. The parent repeatedly materializes

~~~text
M(t) = √b0 + (t + √κ1) √b1 + S (b0 + t b1).
~~~

Compute m∞ = √b1 + S b1 in one helper first. Replace b1 in place with m0 = √κ1 √b1 + √b0 + S b0. The coefficient √κ1 is public and nonzero. While b1 is displaced the only uses of B are through M(t) = m0 + t m∞. Present that value as a reversible linear view, including on the two recomputations that pay the cubic masks. At the end add S b0 and √b0 back, divide by √κ1 and square to recover b1. Erase m∞ with its quadratic witness against b1,S.

The former five M products become three. Keep the existing T(3) = T(0) + T(1) + T(2) payment, including T(0) in the high A half and H(0) in the high p half. The four available scratch words at the peak are H(1), H(2), H(3), m∞. The temporary for T at samples 1,2 reuses the future H(3) slot. After the three H measurements, use a released word to reconstruct T(1),T(2). The native carry is one at this point, so the two carry halves and two work halves suffice. The released HMR cache intervals in this region must be rematched after lowering.

Raw cost per pass changes from 14 × 99 + 19 × 42 = 2,184 to 14 × 99 + 17 × 42 = 2,100. The release reports 2,182 after two cache hits per pass. The fifth credit is in the old second-carry return. I subtract all five once across the combined design.

**Checks.** 1,024 random and directed blocks, 14,336 individual node comparisons against B0,A1,B1,A2, 1,024 terminal comparisons, full dirty-output round trips, 196,608 coefficient checks. Dropping the M-slope payment exposes 12,032 coefficient differences. The carry and input heads are restored. No new pivot condition is needed for this change.


## 3. Sequential Hermite return with the earlier inverse paid inside the second division

See [hermite.py](scripts_astra/hermite.py). The parent is converter.py lines 24–74, fused_cell.py lines 34–89 and stack/code/npclose.py lines 21–91. Use the same native place and the same surrounding linear maps. The forward jet gives U = s u and V = s v + a u. Let N = norm(s) in F, C = N N⁶⁴ in GF(64), and W = inv0(C).

| Return operation | T | Extra live qubits at peak |
|---|---:|---:|
| Adjoint consume U, producing N u | 99 | 24 |
| Compute N and replace it by inv0(N) | 42 + 64 | 12 + 12 |
| Consume both halves of N u | 84 | 12 + 12 |
| Measure inv0(N), defer the masks of N u and inv0(N) | 0 | released |
| V ← V + a u | 99 | 0 |
| Apply modified npclose to s,V with the two earlier masks | 338 | 24 |
| **Total before the unchanged trace** | **726** | **24** |

During the second division, N and W already coexist. Pay the inverse mask against **N⁶⁴ W = inv0(N)** by two masked GF(64) products. This costs zero charged gates. Use N and recovered u for the earlier half masks. The old U mask reads s u. The old unmixed V mask reads s v. Keep the second division's existing W, C and norm cleanup. The old forward masks read u,v in the ordinary seven cells and a v,a u at fused cell zero. Keep the 84-gate trace after leaving the native basis. No inverse is held across an extension product.

The full return changes from 739 + 84 to 726 + 84 per cell. This is a small gain despite eliminating an extension multiplication. The first inverse is still computed and its phase must be paid. A serial schedule retaining that inverse throughout would occupy 12 + 24 helpers. The schedule here closes the second division using the nested norm and a phase handoff.

**Checks.** 24,576 cases, including arbitrary regular inverse inputs, forward images, both forward payment types and 24 zero-source probes. The tested word maps agree. The receipt includes 5,011,200 coefficient checks and 147,260 differing coefficients if the early inverse payment is omitted. At s = 0 the inverse pair is not generally recoverable. The old intermediate s V + a U has an extra mask defect a U if U is nonzero. That case is outside the forward image and is explicitly outside the phase equivalence claim. On a zero-source forward image U = 0, the existing prior-V issue is inherited. No branch protection has been added.

## 4. A changed synthesis return that fails the cost test

See [synthesis.py](scripts_astra/synthesis.py). In vendor/dqi_source.zip, night_c27/synthesis/fused_crt_synthesis.py lines 107–151, the prefix uses r+2 scalar evaluations. The inverse uses r ordinary evaluations and the two-word residue at α. The actual unguarded closing dispatch is stack/code/npclose.py. The release slot CSV gives 660 forward scalar products, 594 return scalar products and 33 closings at 338 static each. This yields 27,720 and 36,102. The actual conditional mean on return is 36,099.944.

The #32 argument assumes separate full-domain multiplication, norm and scaling blocks. Even its optimistic 206-gate cost would yield a maximum of 33 × (338 − 206) = 4,356 static savings on those blocks. Reaching 3,000 there alone needs at most 247.09 static T per head. The existing 338 is 99 + 42 + 84 + 15 + 19 + 60 + 15 + 4. I tested a change to the recurrence itself.

For each of 16 adjacent equal moduli write Y = q N + P D and D = q E + Q N. Put b = D(α), p = P(α), q′ = 1. Recover p from Y(α)/b as usual, then compute the second denominator early by

~~~text
ρ = Y′(α) + p D′(α) + P₁ b = N(α).
Q(α) = b/ρ.
~~~

Use the coordinate bank Y(α), Y′(α), r−2 scalar values of Y, and the bank D(α), r−1 scalar values of D. Store ρ in the derivative slot, then overwrite b by Q(α). Restore the r−2 shared scalar values of N before using them for E. Recover N from its residue and r−2 values by a public linear transformation. For E's last scalar value, evaluate N linearly on that same bank. The new schedules use one 24-bit closing temporary at a time. Both original head masks remain in the common θ basis until the same ripple policy has run. The two bank transforms passed binary invertibility checks for every pair.

**Result.** 512 paired trials, 98,304 coefficient checks, no regular-case errors. Omitting P₁ b broke 512/512. This removes two 42-gate evaluations but adds 99 + 84 for the derivative slot, so the design **adds 1,584** gates even with free linear maps. Paid at the tested prices, the two-output derivative term would need to cost less than 84 for a gain. The two equal places do not provide equal divisors. No qualifying synthesis reduction is counted.

## 5. Carry phase, terminal and converter charges

The three-salt extract premium decomposes into 3,265.528 for the 15 carry phases, 1,071 for narrow second reciprocals, 186 for wide ones, 99 + 197 for carry rebuilds, and 28.695 net elsewhere. The 38,205 double recurrence is traversed twice. The direct changes in sections 1 and 2 address part of the recurrent and carry work. They retain the 15 phase services, the second reciprocals, and the exceptional-tail policy.

The 218-gate phase in return_pass.py lines 52–119 has a shared denominator and one to four target masks already. For N = l + h θ₆ in the GF(64) tower with W = inv0(norm₆(N)), the three Karatsuba factors are (l+h)W, hW and lW. The last is the sum of the first two. The 24-bit layout holds N, W and one projection. The charge is 45 + 15 + 19 + 3 × (15 + 25) + 15 + 4. Retaining both projections uses 30 wires and saves 15 per site. Keeping C as well takes 36 and removes another 15 static gates. The 32 sites include the final S1 pivot and 16 converter calls. The maxima for the two wider variants are 480 and 960 static gates before conditional discounts. The duplicate C products overlap the second saving.

[stream.py](scripts_astra/stream.py) checks all 4,096 norm values and 16,384 direct phase contractions with one through four targets. Removing the final target gives 8,179 sign errors. The last two handoffs tested here for early nodes use the existing two-target service. Postponing all quotient phases to a single late call would require access to the individual denominators and old targets together. They are overwritten by the reverse walk. I found no valid free batch payment.

The terminal chains at 0 and infinity are 2,604 + 2,772 in each direction and cancel in the premium. The raw return is 7,772, of which 432 is the nine-head ripple, 235 the dependent division, 120 the return guard, 178 the final unscale path and 124 + 151 + 275 the three raw joint phase calls. The 25 terminal postpass savings give 7,747 static. Guards reduce this to 7,357.024. Forward has 6,389 raw, 6,347 after the border rewrite. These raw call counts cannot be added to the 1,010.024 charged difference. In particular removing ripple without restoring the missing odd-tail head would also mispay the delayed masks.

In S3, the scalar, polarized and cross passes cost 10,752, 5,520 and 6,600 **each way**. See polarized_gf16_kernels.py lines 1162–1315. The three-row transform shares c only after c has been written using r and B, and after q and the two payload heads are divided by c at the current place. A single four-row product fanout would read the wrong operands. The polarized part already bills 95m + 240 at m = 15,13,11,9. The 6,600 includes the cross pencil and its outer q products. The return jet premium is 6,583.947 − 2,079 − 366 = 4,138.947. The rest of the difference is 1,046.277. The sequential bridge preserves the three transforms, the border and the fused first forward cell.

## 6. Exact limit of the current rank-one product spaces

[tensor_check.py](scripts_astra/tensor_check.py) takes the original 42-term compiler construction, the 62-term minorcircuit_22187 table and the nested 99-term extension construction from the pinned source. It independently checks 144, 144 and 576 binary basis pairs and then enumerates every nonzero rank-one matrix in each existing binary input span.

| Input span dimension | Distinct rank-one matrices in span | Additional directions | Minimum within span |
|---|---:|---|---:|
| 42 | 49 | Seven disjoint sums of six | 42 |
| 62 | 67 | Five disjoint sums of two | 62 |
| 99 | 99 | None | 99 |

For each 12-bit left mask x, project the twelve matrices x eⱼᵀ into the quotient by the dictionary span. The kernel of these projections gives all allowed right masks. For the symmetric 24-bit dictionary any binary rank-one matrix in the span is u uᵀ. Reject a prefix of u only if its leading square is outside the corresponding projected span. All prefixes of a true solution survive. The independent original matrices form a basis, so assigning an output w to one additional sum toggles w on every original column in that support. All original output masks in each disjoint support are nonzero and distinct. At most one disappears per new column. This proves the last column of the table under the specified restriction.

This rules out a 62→57 or 99→91 change using only a new basis of products from the old span. It does not bound new input spans, mixed terms with cancelling pure quadratics, deeper nonlinear circuits or a multi-call construction. The raw counts 798, 516 and 3,373 are useful for sensitivity estimates only. For example, a hypothetical five-gate improvement on 798 calls gives 3,990 before guards, below the requested floor by itself.

## 7. Width and integration decision

For a target score B in billions the strict uniform saving is floor(T − B·10⁹/(R Q²)) + 1 when the target is below the flat score. Here T is the three-draw mean at 889. All entries assume unchanged R.

| Q | Beat #47 | Below 304.332B | Below 300B | Below 299B | Below 298B |
|---:|---:|---:|---:|---:|---:|
| 889 | 1 | 3,330 | 7,931 | 8,993 | 10,055 |
| 890 | 734 | 4,056 | 8,647 | 9,706 | 10,766 |
| 895 | 4,365 | 7,649 | 12,189 | 13,237 | 14,285 |
| 900 | 7,935 | 11,183 | 15,672 | 16,709 | 17,745 |
| 901 | 8,642 | 11,883 | 16,362 | 17,396 | 18,430 |
| 907 | 12,834 | 16,032 | 20,453 | 21,473 | 22,494 |
| 913 | 16,944 | 20,101 | 24,463 | 25,470 | 26,477 |

The first extra qubit must save 734 charged gates. The 367 estimate loses one power of Q. A 4,500-gate reduction at 889 gives 303.230B. Even 10,000 gives 298.051B.

The 495 synthesis repeats equal 33 reconstructions of the 15-product child norm. In the six-bit cache variant, copy C before inversion. At quarter scaling N, C, W and the temporary occupy 12 + 6 + 6 + 6 = 30. At retirement use the copy to pay W and the old quarter masks, then HMR C against the untouched N halves. The masked inverse trace still costs up to four. This gives 323 static per closing at Q = 895, checked over 32,768 scalar-scale pairs. Even granting all 339 + 495 + 81 repeats once at Q = 895 yields 310.757B. Some guards would shrink the gain. The count file lists those repeats but the proposals file supplies usable intervals only for extraction. There is no certified host map for the other 915.

**Round 2 priorities**

1. Check node 2 with the actual register identities and phases. After C becomes X, the old first-target mask must move to reconstructed n2. The new stream uses Y and R. A stale call on the old pair invalidates the rewiring.
2. Check both forced zero pivots, low-weight tail cases, the historical weight-31 counterexample and the zero-source Hermite mismatch outside the regular image. Preserve head-ripple timing and the seven ordinary forward jet rewrites. Cell zero needs the a v,a u masks.
3. Re-establish the local postpass savings on any later build. The current model gives no basis for announcing a new record or a prize-qualified result. For a large win the strongest unresolved requirement is genuinely new arithmetic, particularly a new paired product span or a recurrence that avoids a full denominator restoration.

