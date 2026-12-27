# DQI Council 3 • Astra round 2 • candidate 49

**Keep Q = 889. The defensible candidate saves 547 raw arithmetic T and 620 additional static gate copies.** Counting five lost cache credits, assuming the other lowerings survive and keeping the zero-error multiplier, the projected charged reduction is approximately **542 T/shot**, to **326,036.20 T/shot or 306.955963B**. That leaves **2,788** charged gates to beat 304.332B and **8,451** to break 299B. No tested change met the requested 3,330-gate reduction. I found no full-width schedule below 889.

The [source diff](scripts_astra/candidate49.diff) is an isolated build candidate. I checked its application, source digests, fusion substitutions, changed arithmetic and mask contracts. **No candidate circuit was built, scored, submitted or certified.** The inherited primitives and the full allocator still need native checks. The archived all-green draws belong only to #47.

## What to build

Use a fresh extraction of #47 [source.zip](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra_wave11_q889_sub303b/source.zip) with SHA-256 **7ff5af6fe753b63a8f8d2bf8ace4601648c5c0135c677452fd42eb9558dc365a**. The diff SHA-256 is **2c8fc25f0a5878d9c7503e37b228120b919e85203052bc9d3c4e6188503c3e49**. Keep the original archive, lineage and expected release digest intact. From the fresh source root the two source-only steps are

~~~powershell
$patch = 'D:\tri-model-blitz\00-alphaevolve-arena\council_dqi\scripts_astra\candidate49.diff'
git -c core.autocrlf=false apply --check --whitespace=nowarn $patch
git -c core.autocrlf=false apply --whitespace=nowarn $patch
~~~

For the later authorized build use the included **emit49.ps1** with the original data and interpreter arguments. It retains the input checks, test sequence and lowering, selects the new candidate, verifies its own hash, Q and raw gate count, and stops before the #47 expected digest and release steps. It does not run salt verification. Keep the original rebuild script tied to its release. The diagnostic runner only parsed this launcher. No WSL, binary editing or uploads were used.

| Delta to #47 raw program | Forward T | Return T | What changed |
|---|---:|---:|---|
| Nodes 1 and 2 combined | +24 | −297 | Normalize the raw derivative after division. Reconstruct the erased inverse from earlier heads |
| Cubic interpolation | −84 | −84 | Keep M(0) in B1 and hold its slope separately |
| Eight Hermite returns | 0 | −104 | Sequential divisions, 739 → 726 each before top trace |
| Retire f31 after the last forward swap | −2 | 0 | Two 64 → 63 reciprocals |
| Keep node 7 aligned | 0 | 0 | Both complete schedules tie |
| Route the selected classical branch | 0 | −620 static | No direct saving on executed branches |

| Raw stage | #47 | Candidate 49 |
|---|---:|---:|
| Extract | 55,560 | 55,498 |
| Terminal | 6,389 | 6,389 |
| Synthesis | 27,720 | 27,720 |
| Converter | 42,229 | 42,229 |
| Chien | 44,031 | 44,031 |
| Converter return | 47,324 | 47,096 |
| Synthesis return | 36,102 | 36,102 |
| Terminal return | 7,772 | 7,462 |
| Extract return | 60,687 | 60,120 |
| **Total** | **327,814** | **326,647** |

The 315 unchanged forward jet and border credits would give 326,332 static. Preserving 22 terminal retentions and 3 merges gives **326,307 static** with zero assumed cache credits, down 1,162 from 327,469. If routing costs all 25 terminal credits the mean projection falls to a 517-gate saving or 306.979500B. Retention and cache certificates must be regenerated. Do not equate the raw static delta with mean T, or infer a smaller file from T alone.

Expected assertions include 33 synthesis closings, 32 streamed phases, 14 phase77, 193 narrow19 bodies, 44 transformed places, and inverse20 spare counts of 127, 8, 2, 2 at 6, 7, 11, 12 spare wires. Eight new direct npclose bodies are outside the 33 synthesis closings. Stop and reconcile any mismatch. After native emission check the complete measured peak ledger, the exact selected digest and operation accounting, replay the known weight-31 exception, and obtain fresh official draws on that digest.

## Audit of the three immediate claims

**Node 7 saves zero.** The active rank_one_endpoint.py lines 16–46 emit 84 at each end. The placement gives c = (2407,1119), norm one and fully_split = 132. The entry and exit cost 84 + 9×166 + 84 = 1,662 per direction, exactly 4×183 + 5×186. The claimed 1,692 prices two superseded 99-gate endpoints. Across 2,048 cases and 18,432 half steps the complete charts matched. Omitting the exit failed all 2,048 cases. Editing the ALIGNED setting alone leaves literal node lists and native fusion rewrites active.

**Early E saves two on entry.** In confluent_ext.py lines 704–727, measure f immediately after cswap and retain its classical mask as mE31. Replace the old caller measurement at line 812. The flag is idle between those points, so the same measurement and repayment commute with the intervening work. Both the fused division and W2 reciprocal now enter at 876, and stack_core.py lines 145–155 select the 13-helper lift. **876 + 13 is still 889.** There were already 42 lifted places. SeqEnd.reverse constructs a fresh E, and closing lines 733–767 require it for prev_flag, reverse swap and cleanup. Deleting the reverse control failed 12 of 48 predicate probes.

**Classical routing removes 620 static T.** The release trace contains eight emit calls with 18 copies of the 62-gate body and four 27-gate fallbacks. Select the first nonzero trace mask, conditionally exchange both its quantum word and classical mask with position zero, accumulate the other weighted words and optional offset, run the single trace phase, undo every transformation and exchange. Preserve the inverse-mask fallback if every word mask is zero. The charge is unchanged for every branch. Static cost is 1,224 → 604, split as 310 terminal, 124 converter and 186 extract return. All 16,384 comparisons matched on values, masks, guards, phase and charged T. Suppressing the fallback produced 329 phase errors.

## Verification scope

[The component replay](scripts_astra/r2_replay.py) executed the proposed Python arithmetic on 2,048 bit-packed lanes with independent coefficients for the measured bits. It modeled field primitives, internal reciprocal contracts and integer charges. It found zero value, cleanup or sign mismatches in the tested domain.

| Component | T recorded by the model | Peak Q | Sign coefficients checked |
|---|---|---:|---:|
| Node 1, node 2, then returns 2, 1 | 754, 1,321, 1,589, 1,022 | 889 | 1,130,496 |
| Interpolation | 2,100 each way | 888 | 393,216 |
| Sequential return | 726 before trace | 889 | 331,776 |

This corrects my Round 1 claim of 888 for the complete early pivot macros. The recurrence itself fits at 888, and the lifted reciprocal reaches 889. The normalized pivots require nonzero divisors. Tests on regular pivots and a zero-source jet value probe do not establish equivalence for all singular trajectories. The simultaneous U,V masks on ordinary forward cells and the distinct a·v,a·u masks on fused cell zero must both remain. [Round 1](ROUND1_ASTRA.md) gives the recurrence derivation.

## New tensors and actual placement

I reconstructed the five witnesses from the supplied coefficient files and builders, then checked the release operations and postpasses. The arithmetic identities work. I make no priority or world-record claim. **Zero net-positive direct replacements at Q = 889** survived the tested charts, source interfaces and schedules. This count excludes possible future decompositions with other input maps, internal fan-outs, nonlinear re-encoding or recomputation.

| Witness | Independent check | Matching opportunity and result |
|---|---|---|
| WRON16_12 | All 256 pairs | 0 of 798 paired calls via the five-place lift. All 6,188 choices from 17 projective places miss eight binary output dimensions |
| WRON64_25 | All 4,096 pairs | 0 of 798 via the three-place lift. Cost 75 and six missing dimensions. Ordinary six-bit products do not request the coupled outputs |
| WRON24_172 | 576 binary basis pairs | 0 of 26 physical joint B calls. All 13 chart pairs have a 24-dimensional deficit. Also 172 > 166 for the 360 aligned calls |
| dual12_99 | 576 binary basis pairs | 0 of 516 ordinary extension products, 0 of 798 paired calls, 0 of 32 complete phase services. Correct joint norm and trace numerators in isolation |
| dual24_225 | 2,304 binary basis pairs | Seven ordinary raw jets match algebraically. Zero legal one-pass replacements under the cut below, and the lowered cost already beats 225 plus a separate trace |
| Conjugate jet | 2,048 value probes, 2,047 regular mask sets | Eight legal return identities, zero savings. Full cost 763 versus 726 |

The actual release counts in receipts/multiplication-sites-19.json matter. Counts below precede the proposed source edits.

| Stage | Ordinary F12 | Ordinary L24 | Aligned | Joint B | Rank-one endpoints |
|---|---:|---:|---:|---:|---:|
| Extract | 125 | 136 | 180 | 13 | 19 |
| Extract return | 120 | 140 | 180 | 13 | 20 |
| Terminal / return | 144 / 144 | 0 / 0 | 0 | 0 | 0 |
| Synthesis / return | 660 / 693 | 0 / 33 | 0 | 0 | 0 |
| Converter / return | 539 / 510 | 91 / 116 | 0 | 0 | 0 |

The 798 paired calls are 360×2 + 26×3. Each of the 39 endpoints is two ordinary 42-gate products. There are also 575 six-bit operations in the separate K6 census. A shared denominator in Terminal or a Synthesis sweep leaves independent numerators. Neither gives the second Frobenius-coupled operand required by WRON. Restricting the dual witnesses to (x, x²) and (y, 0) costs 90 and 210 after cancellation. Ordinary L24 requires 12 additional output directions over the natural dual12 span. The nilpotent dual algebra has zero divisors, excluding an invertible linear isotopy to field multiplication. At the terminal border the independent high product is also missing 12 directions. Adding a separate 42 costs 141 versus 126.

### Two specific obstructions to new S1 substitutions

For WRON24 every nonzero scalar output slice has form Tr((p z + q z²)n), hence rank at least 23. The kernel of p z + q z² contains at most two elements. The physical B half instead uses ψ(z) = z² + c·high(z²). For each active c the diagnostic found a t for which ψ(z) + t z has rank 22. For example c = 6, t = 13,990,427 kills independent z = 4,224 and 82,376. Slice rank survives invertible independent changes of basis. A rechart alone cannot turn the 172 witness into these physical halves.

A tempting 166 → 99 + 62 construction would feed independent projections of z,n to a whole dual12 and a whole paired12, combining just their final outputs. This fails even without the fixed witness dictionaries. In aligned_wronskian.py lines 16–17 and 61–69 the two outputs up to scaling are d = z²n and e = (t z + conjugate(z)) n + conjugate(z n). The paired z projection has a kernel of dimension at least 12. For each nonzero z in it, d spans L24 and the dual output alone must span the same fixed 24-dimensional graph of e over d. But the coefficient of conjugate(d) is 1/conjugate(z), different for every z. Two such graphs cannot coincide. This leaves designs with internal term sharing open.

### Why the 225-term jet needs more room in a single sweep

For the supplied tensor, hold the left controls fixed, allow progressive retirement of the right controls and arbitrary linear recombination of the right words and clean helpers. Use every rank-one term once with its prescribed linear inputs. At a cut, past bilinear output contributions and future linear controls are independent functions. The checked term matrices are independent. The live width beyond the left inputs is at least the rank of the past output weights plus the rank of the future right forms.

* For dual24, at the 112/113 cut the local capacity at ranks 0…6 is 0,1,3,4,6,9,15. Enumerating all sorted profiles gives ≥38 on each side using the largest eight groups. Any eight of the fifteen full groups are independent on both sides, checked on all 6,435 subsets.
* For every split of a field leaf either past output weights or future right forms span that leaf. Otherwise a nonzero right variation annihilating the future and an output functional annihilating the past would contradict surjectivity of field multiplication in the other input. All 32,768 leaf cuts passed. One side is full in at least eight groups, so one rank is 48.
* The combined requirement is ≥86 dimensions for 48 incoming right wires, or **at least 38 helpers**. At 865 live this is Q ≥ 903. The simple all-output materialization uses 48 helpers and Q = 913. The analogous dual12 bound is 24 + 18 at its 49/50 cut with 462 group checks and 512 leaf splits.

The bound applies to this linear one-pass implementation. It does not exclude recomputing terms, modifying both input banks or a different tensor.

## Hermite and phase fusion

For U = s u and V = s v + a u, let N = s·conjugate(s), τ = s₀a₁ + s₁a₀. The proposed identity gives conjugate(s) V + conjugate(a) U = N v + τ u. The 153-gate derivative emits this only after adding the specified linear map of conjugate(s) U. Omitting that map failed 576 of 2,304 basis pairs. Omitting τ u failed 2,046 regular probes.

* Ordinary forward cells in #47 cost 153 + 99 + 84 = 336 before jet_macros.joint, **297 after lowering**. A 225 dual plus the separate 84 top trace costs 309, already 12 worse. Fused cell zero has a different forward contract.
* The return identity costs 252 + 106 + 84 + 168 + 84 + 69 = **763**. With the other terms fixed, τ and τ u together need **≤130** to beat 726 or **≤54** to get below 650. Jointly forming N and τ with dual12 plus free squares saves 27 in an optimistic schedule, giving 736. Keeping τ alongside N and the reciprocal helpers takes 36 spare wires at that point. A 24-helper rematerialization with two inversions costs 842.
* The selected 726 path first obtains u with 99 + 106 + 84, adds a u into V for 99 and closes s v for 338. The latter closing exposes conjugate₆(N) and 1/Norm₆(N) together. Their product repays the earlier 1/N measurement in the polynomial basis. While N is still live, pay the earlier half masks against N u. No extra quantum word is retained.
* For a selected quantum numerator t, Tr₂₄(t/s) = Tr₁₂((s₀t₁+s₁t₀)/N). All 2,048 checks passed. Dual12 can form N and that numerator together. Counting 99 + 62 against 218 would suggest 1,824 saved over 32 streams. The existing trace routine needs 22 helpers while the two 12-bit outputs remain live. This schedule requires 46 instead of 24 or 25 helpers, reaching 910–911. No credit.

### Scope of the other lower bounds

I independently certified the 22-term polarized cross-rank lower bound in [r2_floor.py](scripts_astra/r2_floor.py). Every nonzero output slice needs rank 12 and a cross term supplies at most two. A 21-term solution would give a binary [21,12,≥6] code. Puncture and append even parity to assume all weights even. For binary length-21 Krawtchouk polynomials use

~~~text
P = 1652 + 1212 K1 + 645 K2 + 425 K3 + 180 K4 + 92 K5 + 22 K6 + 7 K10.
~~~

P(0) = 7,340,032 and P ≤ 0 at all admissible positive even weights. MacWilliams gives a weighted dual count ≤140. Only 90 tuples survive that inequality and six give integral nonnegative enumerators. On the dimension-eight even dual subcode the quadratic character of weight/2 has sums 208,176,192,208,224,224 respectively. Its squared sum must be zero or 256 times the size of the polar radical, by translating the sum by each vector. All six fail. This establishes the cross-term floor and leaves ranks 22–24 open below the current 25. It supplies no clean 22-gate multiplier.

The one-sided searches and orbit enumeration concern their specified dictionaries and projection conditions. The degree-five argument bounds Boolean AND circuits for a computed bit. Extending it to all adaptive phase circuits requires a separate proof. Flip searches give evidence about explored moves only. I assigned no site credit to these statements or to the costlier hoist6 schedule.

## Width audit and structural decision

The measured release entry/peak/exit figures come from [evidence.zip](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_astra_wave11_q889_sub303b/evidence.zip), release/stack/stages.json. They apply to the unmodified circuit. The candidate retains these bottlenecks. The input registers peak at 852. Mask projection, geometry and mask restore peak at 840.

| Stage | Entry / peak / exit | Active bottleneck at 889 |
|---|---|---|
| Extract | 840 / 889 / 865 | 840 data + 24 carry + 12 norm + 13 lifted helpers |
| Terminal | 865 / 889 / 865 | F8 in endnode.py holds s and Cm across ci22, 867 + 22 |
| Synthesis | 865 / 889 / 865 | A two-word accumulation before the old head is measured |
| Converter | 865 / 889 / 865 | Full 24-bit adjoint or jet temporary |
| Chien | 865 / 889 / 865 | 14 parity accumulators and 10 zero-test helpers |
| Converter return | 865 / 889 / 865 | 24-bit adjoints, sequential closure and streamed phase services |
| Synthesis return | 865 / 889 / 865 | 24-bit adjoint, then 12 norm + 6 inverse + 6 temporary |
| Terminal return | 865 / 889 / 865 | Live predicates plus the 22-helper zero ripple or selected trace phase |
| Extract return | 865 / 889 / 840 | Reconstructed E and 24-bit work bank during late-node restoration |

The persistent 865 is 70×12 + 24 + 1. In rolling_tail.gauge_prefix the selected λ must be nonzero and the other half must be reversibly preserved. The 16,777,215 nonzero carry states outnumber 4,095×4,096 pairs by 4,095. Simply measuring the flag loses the chart for (λ,0). This is a local counting argument for arbitrary nonzero carry. A proof using reachable correlations with other words could change the problem. Even a free gauge flag would leave 864 + 24 = 888 and the extraction peaks to solve separately. The proposed carry cost experiment updates c = n at every node. The active resets after nodes 1 and 2, inverted carry at 3–15, final direct carry at 16 and measurement debts prevent transferring its quoted 3,000-gate number.

For Synthesis I checked every one of 69,632 scalar evaluations of the seventeen active quadratic moduli. None vanishes. In the present separate linear control model a nonzero head difference δP makes δP·D modulo the quadratic surjective as D ranges over the extension. At first retirement of any head direction the two output words must therefore already be represented alongside the independent old controls. The same issue occurs in an ordinary 24-bit consume with a separate immutable multiplier. This explains the local 24-wire bottleneck. A different recurrence that also recodes D is outside the proof. The literal WIDTH ≥ 889 assertion in stack_core.py and 889-based spare arithmetic need revision in any narrower fork.

**Chien alone can shrink.** I reran the actual trace planner and checked its closures and zero tests on four polynomials, 16,104 cells per width. The score columns are sensitivity estimates assuming the 542 mean saving, the #47 three-draw mean of 326,578.200456 and unchanged zero-error R = 1.191260464812. The last column prices the static scan delta as if charged. Other stages have no validated replacement at the smaller widths.

| Q | Scan lanes | Closures | Scan static T | Flat B | With scan delta B |
|---:|---:|---:|---:|---:|---:|
| 889 | 14 | 255 | 44,031 | 306.956 | 306.956 |
| 888 | 13 | 240 | 44,046 | 306.266 | 306.280 |
| 885 | 10 | 195 | 44,091 | 304.200 | 304.256 |
| 884 | 9 | 180 | 44,106 | 303.513 | 303.583 |
| 883 | 8 | 165 | 44,121 | 302.827 | 302.910 |
| 877 | 2 | 61 | 44,225 | 298.725 | 298.903 |

With the scan adjustment, Q = 885 leaves about **81** extra charged gates for every other change to beat 304.332B. Q = 877 leaves about **106** for 299B. Neither is an achieved point. At fixed T, the 889 → 888 reduction is worth 734.30 gates at the old width. Widening to 901 needs at least 8,642 saved to beat #47, 11,883 to beat 304.332B and 17,396 to break 299B. Even granting all 4,547 proposed wide-only savings gives 311.425565B. These estimates compare the submitted schedules only. They are no general dominance proof.

**The largest usable change is the two-pivot rewrite, saving 273 before caching.** For a larger structural win, the decisive unresolved target is a genuinely new aligned half operating directly on the dirty two-word output. A 158-gate version in all 360 calls would save 2,880, enough to cover the modeled 2,788 gap before other losses. The whole-output 161-gate composition fails the graph test above. The available S1+S2 totals of roughly 193,487 versus 189,703 and S3 totals of 89,097 versus 82,789 do not identify M28's charts, widths or errors. No saving from those gaps is booked.

I also reject a fixed split-root shortcut based on unconditional D(0) ≠ 0. The distributed physical locator padding has zero constant at weights 20,22,…,34, with tabulated mass 0.4999970754. The reduced converter polynomial B = Be + qtop·A would require its own nonvanishing proof. This observation does not measure a failure probability for B. The prior 235 failures in 32,768 split probes supply no all-input guarantee.

## Reproduction and limits

Run only the diagnostic below from the council directory with the original archives and the supplied Neon coefficient files present.

~~~powershell
& 'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe' -X utf8 -B -S .\scripts_astra\r2_verify.py
~~~

[The machine-readable receipt](scripts_astra/r2_results.json) records the source and witness digests, exact counts, rank witnesses, tests and score models. The serial Python process had a 180,000,000-byte limit and observed peak working set of **66,293,760 bytes**. The diff was applied to temporary source files and compared byte-for-byte, all 529 candidate manifest entries were rehashed, the active fusion transformations compiled and the PowerShell launcher parsed. No native netlist, full decoder simulation, independent record search or new salt draw was performed.

Relevant code is in [the patch generator](scripts_astra/r2_patch.py), [changed macros](scripts_astra/r2_early.py), [phase routing](scripts_astra/r2_route.py), [release audit](scripts_astra/r2_audit.py), [kernel tests](scripts_astra/r2_kernels.py), [jet tests](scripts_astra/r2_jets.py) and [serial runner](scripts_astra/r2_verify.py).

