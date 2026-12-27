# Council #5 (DQI co-design) · Round 2 · Chair 3 (Fable): cross-critique and the #55 vote

**Vote: build #55 at Q = 889.** The stack is #47 plus the Astra-audited #49 patches, the #53 converter leaf, the hybrid ripple repayment and, if its classical controller is acceptable, the shortened Chien checks. It projects to **306.869B** (T = 325,943.9 per shot). It is unbuilt, so that figure assumes a zero-failure draw.

That leaves **2,695 T** to beat 304.332B, **8,358 T** to break 299B and **17,918 T** to break 290B. Nothing verified in this council closes even the first gap. Q = 900 loses by 5.0B with what we can build today, and Q = 901 loses by 2.6B.

The single highest-leverage next move is a per-level T census of the public reference's converter with the event classifier of [s7_service_ledger.py](scripts_fable/s7_service_ledger.py). Its 4,307-T advantage in S3 is the only improvement of that size with an existence proof.

I read the two Round 1 manifestos, the #51 and #53 dossiers and Neon's Round 1 script `f5`. I did not read any peer Round 2 file or Round 2 script. No circuit was loaded or built.

## How to read the claims

| Tag | Meaning |
|---|---|
| **V** | Verified here by a script in [scripts_fable](scripts_fable/) |
| **L** | Recomputed from #47's archived ledgers or source |
| **Q** | Quoted from Neon, Astra, #51 or #53; not re-derived |
| **P** | Projection from quoted credits; not a measured score |

## 1. Question 1: the per-event service ledger

### The converter, event by event

[s7_service_ledger.py](scripts_fable/s7_service_ledger.py) assigns every converter Toffoli to a source line of `fwalk_unified` and to a walk level by recursion depth. It rebuilds the interim total of 89,343 T exactly (**L**).

Each of the eight levels performs the same eight scaling events. In the table, q and r are the two-word heads of the locator halves, c′ is the next pivot, and h0, h1 are the two payload heads.

| Event | Direction | What it does | T per level |
|---|---|---|---:|
| E1 | forward, down | q ← q/r, one word with its own reciprocal | 290 |
| E2 | forward, down | (q, h0, h1) ← ·/c′, three words on one reciprocal | 656 |
| E3 | forward, up | q ← q·c′, a product whose erasure is deferred | 99 |
| E4 | forward, up | q ← q·r, then (h0, h1) ← ·/q | 572 (465 at level 0) |
| E5 | return, down | (h0, h1) ← ·q, then q ← q/r | 558 |
| E6 | return, down | q ← q/c′ | 290 |
| E7 | return, up | (q, h0, h1) ← ·c′, three products and a 219-T quotient phase | 516 |
| E8 | return, up | q ← q·r, one product and a 219-T quotient phase | 318 |

Forward service is 1,617 per level (1,510 at level 0) and return service is 1,682. That is 16 word-scalings and 7 reciprocal services per level (three forward, four on return).

| S3 block | Forward | Return | Kind |
|---|---:|---:|---|
| Walk service E1–E8 | 12,829 | 13,456 | scaling |
| Locator-only lifts | 9,408 | 9,408 | products |
| Polarized three-row lifts (levels 0–3) | 5,520 | 5,520 | products |
| Payload lifts, levels 4–7 | 1,344 | 1,344 | products |
| Cross interpolation | 6,600 | 6,600 | products |
| Centre leaf | 2,045 | 2,139 | 1,904 of products each way, the rest scaling |
| Hermite cells and top traces | 2,352 | 6,592 | scaling |
| Border, outer scalars, leaf scalars, lowering | 1,881 | 2,305 | mixed |

**Price of each event against the two bounds that exist.** The middle column uses the per-site credits of the wide package (**Q** #53), that is, the same event with unconstrained scratch and today's kernels.

| Event | Actual | Unconstrained scratch | Proven lower bound |
|---|---:|---:|---|
| One 24-bit word divided, own reciprocal (E1, E6) | 290 | 276 | none |
| Three words on one reciprocal (E2) | 656 | 642 | none |
| Product, then two words divided (E4) | 572 | 558 | none |
| Quotient-erasure phase (inside E7, E8 and 16 extraction sites) | 219 | 174 | none |
| Hermite return cell | 739 (726 with #49) | 633 | none |
| Synthesis closing, return | 339 | 310 | 206, for separate bilinear blocks only |
| Six-bit reciprocal body | 19 | 17 | 8 at any depth; 16 in #47's norm template (section 2) |

For every event except the closing, the only floor I can state is the price with unconstrained scratch. The gap to it is 14 to 106 T per event and is bought with qubits.

**A structural fact from the ledger.** About 32,160 T of S3 act on locator words only: 18,816 of lifts and roughly 13,344 of service (E1, E3, E6, E8 and the q word of E2, E4, E5, E7). The locator is deflated and restored once in each direction, because the payload solve needs it deflated and the scan needs it linear. I found no way to skip either restoration without a second copy of the locator, which costs 35 words.

### Closings and extraction

- **Synthesis closing, 33 slots.** Forward is 84. Return is 99 + 42 + 84 + 15 + 20 + 60 + 15 + 4 = 339 (**L**).
- **Extraction, 15 carry nodes.** Per node the forward pass pays 190 for the pivot reciprocal, 177 for the second reciprocal and 370 for carry products. The return pays 190, 250, 370 and a 219-T quotient phase (**L**).
- **Reciprocal sites.** The 185 six-bit bodies split as 30 in extract, 59 in extract return, 23 in converter, 40 in converter return and 33 in synthesis return (**L**).

### What can be harvested, and where

| Site | At Q = 889 | At Q = 900 | At Q = 901 | Source |
|---|---:|---:|---:|---|
| Synthesis closings, 33 × 339 | 0 | −495 (six-bit norm held; needs 895) | −957 | Q #53 |
| Quotient phases, 32 × 219 | 0 | −360 (8 sites) | −1,440 | Q #53 |
| Hermite return cells, 8 | −104 (already in #49) | 0 | −848 | Q |
| 24-bit and 12-bit deferred reciprocals, 98 sites | 0 | −280 | −1,092 | Q #53 |
| Retained-child phases, 14 | 0 | −210 | −210 | Q #53 |
| Converter leaf | −63 charged | −63 | −63 | Q #53, V below |
| Six-bit reciprocal 19 → 15, 193 sites | −772 if a circuit exists | same | same | Q #51, section 2 |

**The 339 → 206 gap in a closing is not harvestable.** The 206 is a sum of binary-code bounds on separate bilinear blocks (71 + 33 + 46 + 15 + 6 + 35). None of those blocks is known to be attained, and every exhaustive result in section 2 lands on the bilinear rank, not on the code bound. What width buys is 29 T per slot, which needs Q = 901. I withdraw my Round 1 ceiling of about 277.5B, which applied that 0.64 ratio to all service.

**All the wide credits together are 4,547 T, 5.2% of the service.** They need 12 more qubits, which must save about 8,600 T to break even. #51 puts the S3 share of that package at 2,001 T (**Q**), and almost all of it needs Q = 901.

**The 4,307 T in S3 is not in our ledger.** It is 538 T per level, the size of one event of type E4, E5 or E7. But every one of E1 to E8 changes a word that a later lift or the scan reads, so none can simply be dropped. The same amount is 33% of the cross interpolation or 48% of the Hermite cells and traces. I could not tell which from our side.

**A second difference, which the dossiers do not mention.** The quoted public totals are 315,395.8 T in all, 189,703 for S1 + S2 and 82,789 for S3 (**Q** #51). They leave 42,904 for the scan. Our scan at Q = 900 with 25 parity lanes would cost about 43,829. If those three totals are mutually consistent, the public scan is about 900 T cheaper than ours at equal width. That is more than the 19W + 59 bound #53 proves for our relation family, so it would have to come from a different family. I could not check the totals.

### The best verified candidate

[s11_leaf_check.py](scripts_fable/s11_leaf_check.py) is an independent phase-exact model of the #53 converter leaf (**V**). With s = (e + P)/d kept on a temporary instead of overwriting e:

- 200,000 random regular cases restore every value with net phase +1;
- forward costs 42 + 64 + 84 = 190 against 225, and return costs 42 + 84 + 76 = 202 against 319 static;
- the saving is 152 static and 63 charged, at unchanged width.

The model checks the identities and that every measurement mask has a payer. It takes kernel prices from the ledger and does not re-derive kernel internals. At s = 0 all 4,096 cases lose data, as #53 reports. By #53's description that pivot is the end of the half-size Euclid, so it is nonzero whenever the locator is squarefree.

## 2. Question 2: can depth ≥ 2 beat bilinear rank?

All results are **V** from [s8_depth_audit.py](scripts_fable/s8_depth_audit.py) unless tagged.

**Neon's f6 witness and #51's proofs are both right, and they do not conflict.**

- The f6 gate h = (L186 + L72·L117)·(L83 + L163·L214) has algebraic degree 3, with 30 cubic monomials. The rank 8 is the rank of its quadratic part alone. I reproduce that number.
- h is not a quadratic function, so it cannot be an output of a field multiplication until other gates cancel its cubic part.
- Any quadratic function computed with M AND gates, at any depth, has symplectic rank at most 2M. The proof is short: kill the gates in order, each with one linear restriction, and the function becomes affine on a subspace of codimension M. I checked it on 11,960 quadratic outputs of random depth-2 circuits; the bound was met but never exceeded.

So f6 shows that depth-1 *lower bounds* do not transfer to deeper circuits. It gives no circuit and no rank saving.

**A lower bound that holds at every depth.** The restriction game repeats that argument adaptively over all 26,387 affine flats of a six-bit input space.

| Map | Proven floor, any depth | Best known |
|---|---:|---|
| GF(4) multiplication | 3 | 3 |
| GF(8) multiplication | 5 | 6, proved optimal at all depths by #51 (**Q**) |
| GF(8) paired (xy, x²y) | 7 | 7 |
| GF(4) shared (ax, ay) | 5 | 6 (**Q** #51) |
| GF(8) reciprocal | 3 | 3 |
| GF(16) reciprocal | 5 | 5 |
| GF(64) reciprocal | 8 | 19 in 12 wires, 17 wide |

The game is exact in four of the seven cases and confirms #51's value of 7 for the paired map by a different method. A separate exhaustive search over 211,680 two-AND circuits confirms that GF(4) multiplication needs 3. For plain multiplication the game gives 2n − 1, so the proven all-depth floors are 7 for GF(16) and 23 for GF(4096).

**(a) Beating 9 for GF(16) or 42 for GF(4096).** The floors leave room, so it is not excluded. The evidence is against it:

- every exhaustive all-depth result equals the bilinear rank (3, 6, 6, 7);
- #51 found all 84 six-gate freezes and 7 of 10 five-gate freezes of the 9-gate GF(16) circuit unsatisfiable (**Q**).

Neon's lift arithmetic is correct: an 8-AND GF(16) product would give 5 × 8 = 40 and 11 × 8 = 88. But a non-bilinear kernel must hold its internal AND outputs on clean wires (#51 Theorem 1, **Q**), and 79,296 decode T run with all 889 wires occupied, including every synthesis product (**Q** Astra). There, each pebble costs a qubit. My judgement is that this corridor is very unlikely to pay, and that its projected scores of 291.65B and below should be removed from the roadmap until an 8-AND GF(16) circuit exists.

**(b) A 15-AND six-bit reciprocal in 12 wires.**

- The proven floor at any depth is 8, so 15 is not excluded.
- In #47's norm template the six norm products and three GF(8) gates leave six output dimensions, so 15 is that template's floor.
- The template cannot reach it. Of 294,729 products of two available signals that land in the span of signals and outputs, none leaves the signal space. It therefore needs at least 16, and #47's 17 is one above that.

This covers #47's six norm products only, not other norm decompositions. A 15-AND circuit would have to be non-norm, as #51 says. It would also have to fit its internal gates and its erasure contract into six work wires. The payoff is 772 T, or 0.73B. I rate it a bounded side search, not a build dependency.

## 3. Question 3: split ring and dirty stream phases

[s9_split_ring_audit.py](scripts_fable/s9_split_ring_audit.py) is an independent implementation of the 35 split places with all four pivot cases (**V**).

**The f5 algebra is confirmed.** All 4,400 shots decode exactly, including 400 with errors planted on nodes. No double-singular pivot occurred.

**The f5 circuit is not viable.** The case of a node is quantum data that the step itself overwrites, so it has to be carried.

| Quantity | Measured |
|---|---:|
| Shots that need a non-default case | 3.35% (132 with one, 2 with two, of 4,000) |
| Shots with a zero head component on a regular pivot | 1.55% |
| Failures per draw if the case is encoded as "head component = 0" | about 1,587 |
| Case register for at most 2 events | 16 qubits, plus about 0.65 failures per draw |
| Case register for at most 3 events | 24 qubits |

The multiplexing costs at least 28,560 T for the chain alone: 1,190 node-level interactions, each needing one controlled 12-bit exchange in both directions, because case 0 writes its update into the other word. Neon's own estimate is 27,312 T (**Q**).

Compare the guard that GF(2²⁴) already provides: a conjugate product and a norm on each of 191 reciprocal services, 26,931 T and 12 wires. The split ring pays the same T and then needs 16 to 24 qubits of case register against the 12 it frees.

The split-ring rows below use Neon's own conservative T (16,562 saved, 27,312 of multiplexing, **Q**).

| Design | Q | T | Score |
|---|---:|---:|---:|
| #47 | 889 | 326,578 | 307.47B |
| Split ring, 2-event register | 893 | 337,328 | 320.45B |
| Split ring, 3-event register | 901 | 337,328 | 326.22B |

**Verdict on f5: RETIRE as a build path.** Keep the algebra as a verified fact. It agrees with my Law A and with Astra's cut theorem: a 12-bit pivot is unaffordable unguarded, and guarding it costs what the 24-bit field already charges.

**Verdict on f4 (dirty stream phases): RETIRE as a width lever.** The identity is correct and costs +1,344 T over the 32 stream sites. It frees 12 wires only inside the stream call. #53 measured all 185 reciprocal sites at 888 or 889 live wires, and Astra's cut fixes 24 clean wires at each of the 185 consuming products (**Q**). The program stays at 889, so the 1,344 T buy nothing.

## 4. Question 4: Q = 889 against Q = 900

All rows are **P** from [s10_head_to_head.py](scripts_fable/s10_head_to_head.py).

**Contender A.**

| Step | Credit | T per shot | Score |
|---|---:|---:|---:|
| #47, official mean | — | 326,578.2 | 307.466B |
| #49 patches as audited by Astra (273 + 168 + 104 + 2 − 5) | 542 | 326,036.2 | 306.956B |
| #53 converter leaf | 63 | 325,973.2 | 306.897B |
| Shortened Chien checks | 24.8 | 325,948.4 | 306.873B |
| Hybrid ripple repayment | 4.5 | 325,943.9 | 306.869B |

I use Astra's 542 for #49, not Neon's 601. The difference is the node-7 credit, which Astra measured as zero on 2,048 cases (**Q**).

**The width ladder.** Wide credits are counted at the width each needs, plus 15 T per extra Chien lane.

| Q | Wide credits | Chien lanes | T | Score | Against A |
|---:|---:|---:|---:|---:|---:|
| 889 | 0 | 0 | 325,943.9 | 306.869B | — |
| 895 | 705 | 90 | 325,148.9 | 310.267B | +3.40B |
| 900 | 2,589 | 165 | 323,189.9 | 311.853B | +4.98B |
| 901 | 5,791 | 180 | 319,972.9 | 309.435B | +2.57B |

At Q = 900 the extra wires must save 7,919 T and save 2,754. At Q = 901 they must save 8,624 and save 5,971. Most of the wide package needs 901, not 900, so Contender B at the public reference's exact width is close to the weakest point on the ladder.

**The decision turns on one unknown.**

| Case | Q | T | Score |
|---|---:|---:|---:|
| A, no S3 mechanism | 889 | 325,943.9 | 306.869B |
| A with the S3 mechanism, if it fits at 889 | 889 | 321,636.9 | 302.814B |
| B with the S3 mechanism | 900 | 318,882.9 | 307.697B |
| B with the S3 mechanism | 901 | 315,665.9 | 305.270B |
| Public reference | 900 | 315,395.8 | 304.332B |

Q = 889 wins whenever the S3 mechanism is absent or width-independent. Q = 901 is better only if that mechanism needs the extra wires, and even then it stays 0.94B behind the public reference. Our stack at Q = 900 is 7,794 T short of the public T; the S3 difference covers about half of that.

**Final vote for #55: Contender A at Q = 889.**

- Mandatory: the Astra-audited #49 patch set, the #53 `leaf.diff`, the hybrid ripple edit.
- Optional: the shortened Chien checks. Astra has not compiled or timed their classical controller, which needs about 177,753 bits (**Q**).
- Excluded: Neon's node-7 credit, any wide kernel, any split-root or split-ring arithmetic.

Qualification needs fresh zero-failure draws on the new digest. The parent family was predicted at about 0.35 failures per draw (**Q**), worth about 510 T, so a clean draw is likely but not guaranteed.

**Gaps after #55.**

| Target | T still to remove at Q = 889 |
|---|---:|
| 304.332B | 2,695 |
| 300B | 7,296 |
| 299B | 8,358 |
| 290B | 17,918 |
| 270B | 39,161 |

**The next move.** Take the public reference circuit and count its converter T per walk level, per event and for the scan, with a streaming reader that never holds the file in memory. The walk has a recognisable eight-level nested shape. The result says at once which of E1 to E8, the cross interpolation or the Hermite cells the public design lacks, and whether its scan really is 900 T cheaper. It is the only lead worth 4B that is known to exist, and it decides the width question in the table above.

Second, and bounded: a non-norm search for a 15-AND six-bit reciprocal (772 T).

## 5. Where the three chairs stand

**Agreed by all three in Round 1, and I see nothing to reopen.** Berlekamp–Massey, riBM and half-GCD lose on width. Places of degree 1 or of degree 3 and above lose. Direct phase formulas without a scan lose. Classical control cannot see the error weight. Events of probability 2⁻¹² are unaffordable and events of 2⁻²⁴ are fine. Global caching stops near 306.1B. The scan sits at its floor for our relation family.

**Corrections to my own Round 1.**

- The 277.5B service ceiling is withdrawn (section 1).
- My recommendation to test Toffoli count against bilinear rank on small fields is answered by #51 and section 2: they are equal wherever a proof exists.
- I said 889 → 888 was worth 0.69B if free. #53 shows 179 of 185 reciprocal sites reach 889, so it is not free.

**Where I disagree with Neon's Round 1.** Corridors A, B and C carried projected scores of 285B to 269B. On the evidence here, corridor A has no circuit and faces four exact counter-examples, corridor B costs more than it frees, and corridor C frees nothing. I would remove all three from the score roadmap.

**Where I disagree with #51's summary.** The claim that we already beat the public S1 + S2 holds at Q = 901 and includes a 480-T credit for a 15-AND reciprocal that does not exist. At Q = 900 only 2,589 T of wide credit fits.

## 6. Limits

- The S3 ledger is exact for the interim build. Event names E1 to E8 are my reading of `fwalk_unified`; the T per source line is not an interpretation.
- I had no access to the public reference's internals. Everything about its S3 and scan is inferred from three quoted totals.
- The restriction-game floors are proofs. The likelihood statements about depth-2 kernels are judgement.
- The norm-template result covers #47's six norm products only.
- Contender scores are sums of quoted, unbuilt credits. Changing the circuit changes the verifier's sample.

## 7. Reproduction

~~~powershell
cd D:\tri-model-blitz\00-alphaevolve-arena\council_dqi_v2\scripts_fable
python -I -B s7_service_ledger.py
python -I -B s8_depth_audit.py
python -I -B s9_split_ring_audit.py 4000 400 20261228
python -I -B s10_head_to_head.py
python -I -B s11_leaf_check.py
~~~

| Script | Peak RSS | Wall time |
|---|---:|---:|
| s7_service_ledger.py | 20.9 MiB | 0.5 s |
| s8_depth_audit.py | 22.4 MiB | 105 s |
| s9_split_ring_audit.py | 16.6 MiB | 67 s |
| s10_head_to_head.py | 16.2 MiB | under 1 s |
| s11_leaf_check.py | 15.7 MiB | 9 s |

All five are CPU only and single thread, and use no circuit file, WSL or GPU. Console output of the two long runs is in [receipts_s8_stdout.txt](scripts_fable/receipts_s8_stdout.txt) and [receipts_s9_stdout.txt](scripts_fable/receipts_s9_stdout.txt).
