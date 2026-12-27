# Council 6, Round 2 · Astra independent verdict

**Keep the 36-wire continued-root circuit. Port two reverse operations.** I verified a one-product reduction on both Cut 9 and Lane 1. The better circuit now costs **1,470.75 expected products, 234.991390895 phase equivalents, Q36, score 61,406.690072**. Native Windows Kickmix, with one measurement draw per legal x, scored **61,406.537614**. All 3,133,452 inputs were restored, no scratch remained and the minimum phase slack was **71,998,893 at x=698**. A separate exact all-outcome proof covers the same gates. This is a new in-memory diagnostic, without an official verifier run, binary, submission, or change to either builder.

**No tested combination beats V30.** At Q36 with unchanged phases the next circuit has to remove **more than 78.408891** further expected products for V30, **150.185835** for 56k and **205.741391** for 54k. The proposed 50–120 product saving did not materialize. Q35 remains an independent research branch. Its complete CR7 higher-order operation now works on 35 wires, but its surrounding circuit still fails to fit.

[Native receipt](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_native.json) · [all outcomes, Lane 1](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_fuse_lane.json) · [all outcomes, Cut 9](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_fuse_cut.json) · [reproducible compiler changes](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_fuse.py) · [24-receipt manifest](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/ROUND2_RECEIPTS.json)

### How to read the evidence

- **Verified gates** means physical operations or a gate-by-gate replay, with the tested input set named. For conditional gates I count the actual probability of execution. A CCX, CCZ or CSWAP costs one product. Direct T costs 0.25. An HMR creates a classical outcome and a sign obligation.
- **Verified arithmetic** means the exact finite word, including wraparound in the verifier's 64-bit phase ring. Lattice accuracy alone says nothing about encoder cost. The [reference implementation used here](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/common.py) derives the target and tolerance by integer square root from the [official verifier](D:/tri-model-blitz/04-google-quantum-vqcc/data/official/verifiers/invsqrt/verify_submission_invsqrt.py).
- **Projection** means a model, a budget, or a component that still lacks its full producer and cleanup. I distinguish measured and expected scores. The supplied Cut 9 score 61,604.70 and Lane 1 score 61,442.59 correspond to expected bills of 61,604.690072 and 61,442.690072. I use **58,583.97** as the V30 target. There was no V30 gate stream among the supplied references.

## 1. Decisions after reconciling all three first-round analyses

I compared the [Astra report](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/ROUND1_ASTRA.md), [Neon report](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/ROUND1_NEON.md), [Fable report](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/ROUND1_FABLE.md) and [independent zero-division study](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_fable52_reinvent_zerodiv/REINVENTION_DOSSIER.md). These are my votes. Some topics had a single specialist or conflicting first-round predictions. An unreviewed topic does not count as a unanimous vote.

| Hypothesis | Vote for the next build | Decisive evidence and scope |
|---|---|---|
| M1 reflection and sparse conditioning | **RETIRE** | The unchanged DIV needs 44 wires even with free carries and four scale bits. A different 43-wire DIV works but costs 1,568 products by itself. Sparse conditioning fails 2,161,725 rounded tests with the broader adaptive gain choice. |
| M2 elliptic / clocked modular stream | **RETIRE** | The 126,490 model prices a failing one-pole approximation. Preserve the verified 4k−4 round-trip tick for other uses. |
| M3 full integer root | **RETIRE** | The three-division projection is 71,784–77,962. There is no full MAC in that invoice. The separately tested MAC already needs 61 or 65 wires in isolation. Keep the two-clean forward adder. |
| M4 CRT and residue number systems | **RETIRE** | Zero priced Neon configurations pass their own accuracy test. About 201k is a scale estimate obtained by joining different models. |
| M5 windowed reciprocal-root code | **RETIRE** | The bijection is valid. Even the optimistic conventional register or streamed-bit rows cost 356,673–529,037. Carry, coefficient and absolute exponent routing remain separate expenses. |
| M6 pebbling, clean wires, d assistance | **KEEP** | New Q35 CR7 HO costs 143.6328125. New 9-bit DD6 carry increment costs 20.78125. No free plain root-bit deletion, no exposed cheap Euclidean residue erasure. |
| M7 direct word / reverse map | **RETIRE** | The nearest 34-bit word works numerically. A tested separate reverse implementation still costs 1,111 products at Q1,171 before erasing that code. Keep asymmetric adjoints as a compiler technique. |
| M8 tripled root and short phase lattices | **KEEP** for phase research only | Retire the tripled-root chassis and the tested R≤28 candidates. R29 is numerically valid. Nearest encoding of Lane 1 fails and a cheap encoder remains missing. |
| M9 conditional measurement repair | **KEEP** | Two verified replacements give exactly one product at Q36. Generic leading-zero skip is already largely present. |
| M10 bipolar arithmetic and CSA | **KEEP** as primitives | Both are useful on fresh products. No additional Cut 9 reduction identified. A full-size bipolar accumulator cannot be charged as a free in-place replacement. |
| M11 care sets and affine simplification | **KEEP** as a compiler pass | Legal-state identities are real. The top OR is already free and the promise expires after normalization. No further standalone saving verified. |
| M12 top-bit phasing and sparse Walsh HO | **RETIRE** | Neon reports 69–303 retained terms under its truncation rule and a maximum HO phase of about 0.000182 turns. The Walsh experiment does not bound all minimax encoders. Keep the slack accounting. |

### Cross-checks that change the interpretation of the headline scores

**M1.** With adaptive three or four factors from shifts 2 through 6 and variable K, the [first-round sweep](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/sparse.json) already grants independent selection for each x. Its largest absolute normalized error is 0.0065838953. Even after removing actual trailing zeros, the exact selected numerator reaches 69 significant bits. A repaired cubic passes, at a prohibitive measured 8,412 products and Q8,436. The [old lowtof](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/reflection.json) is genuinely 1,149.5 products at Q67. It needs Q61 during DIV. Reconstructing the address from the biased square works and retaining two low address bits reduces reconstruction to 117+22 products, yet the 28+12+4 DIV cut remains.

**Counterexample to a universal 44-wire floor.** The [new divider](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_refold.py) uses 27 shared field wires, 12 address bits A and four scale bits. Let D=2A+1, F=4q+((rootrem & 7) >> 1), G=F−3D·2¹⁴. F has a fixed top bit on the care set. The first sign [G≥0] equals [A<1820] except when A=1820. In that exceptional bin both signs occur, and after the first row the negative bit of the updated 27-bit field equals the missing sign. Complement bits 13…26 before and after the addition for A<1820. For the edge bin complement only 13…25, controlled on a clear bit 26 before and a set bit 26 after. Subsequent rows shrink their active field. The logical first output is [A<1820] XOR ([A=1820] AND bit26). No information-bearing low residue is discarded.

The [gate replay](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_refold.json) checks every x, all retained low bits, the quotient and the inverse. The forward bill is 40+141+23+141+439=784 CCX, 2,101 CX and 721 X. The reverse costs another 784 CCX. No HMR or rotations occur inside DIV. Using the old fitted readout as a numerical function gives 17,348,404 slack. At Q43, division plus the old phase bill already scores **77,925.76** before physical readout, normalization, ROOT and routing. Width below 44 is possible only after changing this representation in the tested alternatives.

**M2.** [The source sweeps](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m2_exp1_results.json) give 112,414 failures for exact m5 Cayley–Padé, worst ratio 1.953936, and 131,766 for k=13 plus a linear correction. The [price sheet](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m2_exp2_results.json) marks the latter PASS despite the failed test. Its arithmetic is 35·48=1,680 tick products and 52·(2,184+248.5)=126,490. The exact four-pole m0 p8 passes with 532,809,502 slack and requires a different circuit. The measured 4k−4 fused modular tick improves the 4k−2 alternative. Sequential dependence of one radix-4 construction alone cannot rule out every other factorization.

**M4.** [Hybrid accuracy](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m4_exp1b_results.json) at five 10-bit moduli, exact square and 13 extra binary bits gives 512.14 rotation equivalents. The [costed row](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m4_exp2_results.json) has 11 extra bits and fails. Borrowing its Q51 and 3,430 products yields 51·(3,430+512.14)=**201,049.14**. The square, coefficient, extra two bits and shared-table schedule must match before this can be called a passing price. The sheet already includes an optimistic cheaper modular multiply.

**M5.** I checked the [72 price rows](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_fable/m5b_results.json) by supply type. For register supply the optimistic range is 356,673–391,884, with bit-at-a-time supply 403,905–529,037. Two-clean or chunked rows can be much worse. The best idealized 42-wire row uses 67 rotations and assumes free supply, carries and scale. The table rounds the 1,050.2 product and 472.0 phase entries separately. Its reported 63,936 is a model-specific estimate. Bipolar recoding changes the partial-product count used there. [Grouped audit](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_assist.json)

**M7.** At the actual continued-root scale the inverse uses 2⁷²/Y². Using 2⁵² with a reduced word misses 3,094,994 mantissas in the ideal test. The [repaired reverse map](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/backward.json) needs a residue bit to split 14 saturated pairs. The measured comparator for inverse MAIN+HO+DIV2+DIV1 was 615.25 products on Cut 9. The claim that a different inverse necessarily requires abandoning HMR is too strong. A branch must cancel the correct Boolean sign. A direct phase polynomial can do that without recreating the original carry wire. Sections 3 and 4 exhibit this in native gates.

**Study #52.** The [JSON cross-check](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_cross.json) sums the exact stages of the wide quadratic as 254+127+270+270+127+28=1,076. With 209.78 imported NORM/END credit, Q162 gives 244,028.84. The compact quadratic and 25-bit isqrt cores give 1,676 and 2,154 respectively, corresponding to 256,974.80 and 354,508.90 with the same credit. The best packed polynomial **137,884.23** at Q94 is a row projection. Householder at about 257,077 and Newton at about 593,833 are also projections. Keep the distinction between an emitted core and a modeled surrounding circuit. These results rule out the tested zero-division competitors for this build.

## 2. Diamond 1 · ROOT already pays the non-restoring price

[Cut 9 ROOT](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/vendor/root.py), the corresponding #44 file and Lane 1 have the same SHA-256, `7219d9e8367d847779b202894bc3b104718dbaf3153bad1df5c284d5b2f8c7b0`. ROOT has seven additions costing 2 through 8 each way, or **35+35**. CENTRE has a separate **9+9**. The [isolated check](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_root.json) executes both directions on every x at Q35 and Q36 including the three special mantissas. Q35 uses eight HMRs per direction in CENTRE and Q36 uses nine. Both cost 88 products total.

Let q=floor(√n/8). ROOT emits complemented low q bits and the signed low field

    raw = n − 64(q OR 1)²  mod 2¹⁵.
    δ   = n − 16(2q+1)²   mod 2¹⁵.

The second expression is the required DIV1 input. The difference δ−raw is −64q−16 for odd q and +64q+48 for even q. At x=1 the recoded n=4,194,301 gives raw=32,701 and δ=16,365. Simply flipping q and omitting CENTRE gives a wrong word on **all 3,133,452** inputs and a wrong first decision on **2,473,625**.

There is also a local lower bound. On legal x=1,048,577…1,114,112, the affine span of the entering Boolean wire functions, including one, has GF(2) rank 18. Appending the required exit gives rank 27, in **both** directions. A product can introduce at most one new direction, including the shared nonlinear difference in a CSWAP. Fix an HMR transcript and its predicates and no classical operation can introduce an extra input-dependent direction. Thus **9 is tight in each direction for this isolated interface**. It remains possible to change ROOT or DIV1 jointly. The joint rank growth is only 11, so the isolated bound cannot justify a global 44-product lower bound. [Forward and inverse rank witnesses](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_rank.json)

## 3. Diamond 2 · Two-clean rolling carries and the Q35 test

### A new reverse rule

Fable's rolling forward idea is sound. For fixed source O and carry-in h, put S=T+O+h modulo 2ʷ. On every prefix the overflow of T+O+h equals the overflow of ~S+O+h. For example, on a j-bit prefix, ~S+O+h equals 2ʲ−1−T plus the original carry times 2ʲ. Rebuilding the carry on the inverse pays the forward HMR sign with a conditional Z. **Repaying the incoming sign is free. Rewriting the data and clearing newly measured carries still costs products.** Cut 9 already uses this forward technique.

Here is the extra operation that changes the previous carry game. In the sum-bit frame the carry transition is

    c′ = c XOR (a XOR c)(a XOR s).

Take two consecutive positions (a,s), (b,t) and c=c[j−2]. Expanding over GF(2) gives

    c[j] = c XOR (b XOR c)(b XOR t)
             XOR (a XOR c)(a XOR s)(1 XOR b XOR t).

The last term costs **one CCZ** after an affine change of basis. The remaining terms are Z and CZ. This removes the need to keep the penultimate carry in a wire. For two equal sign-extension bits a=b the expression reduces to

    c[j] = a XOR (c XOR a)(1 XOR a XOR s)(1 XOR a XOR t).

The [two-clean implementation](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_roll.py) clears carry one as soon as possible and rolls the rest across two wires. After the top product, keep no quantum carry. For the highest active outstanding index j, re-create only the prefix through j−2. Pay all available lower ghosts in that pass, use CZ at j−1 and the cubic identity at j. Inhibit their other branches. Recurse on newly measured prefix ghosts. For the contiguous debt pattern used here, with L=w−2 interior carries,

    R₀=R₁=0
    Rⱼ=(Rⱼ₋₁ + j−1 + Rmax(0,j−3))/2
    inverse=L+1+R(L−1).

This is a cost for a specific schedule. It does not assert an optimum over all circuits. The exact branch tree and native checks agree on the following local domains.

| Two clean wires | Inputs checked natively | Branch leaves in proof | Forward | Reverse | Pair | Expected HMR per pair |
|---|---:|---:|---:|---:|---:|---:|
| 7-bit adder with carry-in | 32,768 | 8 | 6 | 8.125 | 14.125 | 11.25 |
| 9-bit word plus unsigned 2-bit K | 32,768 including four idle dirty bits | 88 | 8 | 12.78125 | **20.78125** | 18.3125 |
| 11-bit word plus sign-extended 4-bit source | 32,768 | 1,880 | 10 | 18.3828125 | 28.3828125 | 24.453125 |

[General adder gates](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_roll.json) · [DD6 specialization](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_dd6.json). The middle row uses 13 physical wires locally, leaving any borrowed data untouched. Its forward circuit is identical to [the old 42.5 pair](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/asymmetric.json). The new reverse has 27 static products. It saves **21.71875** on that particular H+K interface. The old 249-product HO proposal included prediction, transformation and recovery on another split. Subtracting 249 and adding 20.78125 would omit work.

### Combining the actual CR7 higher-order stages

[Q35 code](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_ho.py) · [complete replacement test](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_combine35.py) · [results](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_combine35.json)

Start with P19, v7, k3, leaving six free wires at Q35. In the last FIVE word, clear the y helper by undoing its affine part and HMR-erasing its product before the overflow splice. Rebuild y after that splice. In RECOVER put an intermediate product in the target itself, form the next two intermediates with four helpers, measure the temporary and replay the overwritten product conditional on its outcome. In LIFT use the two-clean 11-bit adder above. The wire mapping of the forward stream is checked exactly, including b46…b54. The target order at HO output is q29 followed by q0…q18. The other ten input wires are spectators.

| Stage | Q36 original | Q36 patched | Q35 with conditional-clean increment | Q35 with rolling inverse |
|---|---:|---:|---:|---:|
| FIVE | 46+49.5 | 95.5 | 47+52.75 | 99.75 |
| LIFT | 13+17.75 | 30.25 | 13+52 | 13+3.5+18.3828125 |
| RECOVER | 0+8.5 | 8.5 | 0+9 | 9 |
| Total | 134.75 | **134.25** | 173.75 | **143.6328125** |

The Q35 version has 194 static products, 165 static HMR and no rotations. [The original Q35 proof](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_ho.json) covers all **447,324** distinct reachable P words from all 3,133,452 legal x. The replacement locally proves the same forward data and debt, and an exact inverse on **every** assignment of its 15 independent inputs. The complete faster Q35 HO was also executed in Kickmix for all 447,324 words, measuring 143.634053 products on average. No data, scratch or phase failures. This establishes a working HO at Q35. It costs **9.3828125 more** than the patched Q36 HO.

### d-assistance is a decoding problem

I verified Neon's independent ideal P scaling for m=4…7 on all 2,350,089 distinct normalized mantissas in each model. Minimum spacing in each fixed-d bin is five. The actual Lane 1 P uses different units. For the canonical CR7 rows the respective minima for P, U, floor(U/2), floor(9U/16), floor(27U/32) are **10,15,8,8,12**. Include the 63 exceptional small x and these fall to **1,2,1,1,1**. There are zero collisions under each fixed d for these tested codes. Scale still has to be retained or otherwise reconstructed. [All-domain care sets](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_care.json)

Can we measure away U[0] and pay its sign for free from that smaller code? On the same fixed-k legal witness interval as CENTRE, appending U[0] to the span of all degree≤2 monomials of (v,code) increases rank **232→233, 251→252, 254→255**, respectively. Appending P[0] instead also increases every rank by one. [Exact rank check](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_assist.py). This excludes a free Clifford sign decoder using only those live bits. It does not exclude use of an intermediate elsewhere in the program. I assign **zero product or wire credit** for the collision result alone. The narrow HO above deliberately keeps U[0]. The [older DD6 decoder](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/lowtag.json) supplies an explicit expensive fallback in different units.

### Why there is still no Q35 circuit

I ran [each real Lane 1 stage in isolation](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_width.json), reducing the cap and preserving the number of input wires at that cut. The rows below concern those emitters. A failure is an implementation obstacle, not an impossibility proof.

| Stage | Q35 result |
|---|---|
| NORM, ROOT, CENTRE | Fit at 97+70+18. |
| DIV1 | `restore_bundle` runs out of space in `and_compute`. Its retained bundle is one wire too large. |
| FOLD | Fits at 2+11. |
| DIV2 | Fits at 122+129 before global affine cleanup versus 122+122.5 at Q36. |
| FIVE, LIFT, RECOVER | Original overflow and sign-extension schedules fail. Repaired as above. |
| MAIN | `restore_top` allocation fails. At the 24+7+3 data cut only one clean wire is available. |
| END | `sparse.small` needs two free wires with 34 live. |

Four early MAIN rows on the one-clean fallback alone cost 22+26+30+30=108 against 71.5 with the new two-clean schedule. That is **+36.5** before the other rows. If only HO changed and every other stage fit at zero premium, Q35 would give 60,029.35. Include the +6.5 raw DIV2 difference and the four row premiums and the illustrative score becomes 61,534.35. Neither is executable as a full Q35 program. The break-even allowance for shrinking the Q36 result by one wire is only 48.7355 products for parity with itself. To beat V30 it must instead improve net arithmetic by more than 31.9137.

**Six-bit alternatives.** The [previous CR6 projection](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt/ROUND3_NEON.md) uses 1,612.75 products, including a 132-product estimate, and 223.79 phase equivalents. It is not a gate-exact challenger. The [DD6 fixed-cost analysis](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/ROUND1_ASTRA.md) uses 1,255.25 outside HO and 227.448881 phase equivalents. Its maximum entire HO and residual budget after the verified K addition are shown below. This is a useful falsification test for the next m6 attempt.

| Q35 DD6 objective | Whole HO strictly below | Everything else in HO after H+K strictly below |
|---|---:|---:|
| V30 | 191.12883 | 170.34758 |
| 58,000 | 174.44398 | 153.66273 |
| 56,500 | 131.58683 | 110.80558 |
| 56,000 | 117.30112 | 96.51987 |
| 55,000 | 88.72969 | 67.94844 |
| 54,000 | 60.15826 | 39.37701 |
| 52,000 | 3.01540 | −17.76585 |

The old fixed DD6 transition set and the old CR6 estimate are different contracts. I found no validated low-word producer, d decoder and K recovery that meet the DD6 thresholds together. There is no unused Euclidean remainder bank at the supplied cut to credit again. `rem = (N−qs) mod 2ʷ` reduces to the quoted negative product only if N vanishes modulo 2ʷ and the surviving q,s are the exact quotient and divisor for that residue. Tapered sign rows do not establish this by their names.

## 4. Diamond 3 · Every Cut 9 uncomputation, including the conditional branches

[Meter and source matching](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_meter.py) · [Cut 9 ledger](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_meter_cut.json) · [Lane 1 ledger](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_meter_lane.json) · [branch proof](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_sign.py) · [Cut 9 sign receipt](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_sign_cut.json)

I tagged each stage and reverse fragment in the source, expanded the emitter macros, simplified, replayed all six affine replacements and matched **21,745 Cut 9 operations line for line**. The ledger contains 144 adder events and 155 block/direction records, including ungrouped operations. `intervals_1based` maps every KMX instruction to its stage, direction, block and event. `events` lists the carries, deaths, anchor positions and paid replay prices. ROOT and CENTRE use live-data inverse additions. END includes its own uncomputation in the forward booking. The zero-cost LOW rows are included in the machine ledger.

| Cut 9 stage | Forward | Reverse | HMR forward / reverse | Traced carry games | Paid conditional carry placements | Same-anchor prefix union | Verified new saving |
|---|---:|---:|---:|---:|---:|---:|---:|
| NORM | 52 | 45 | 17 / 19 | 0 | – | – | 0 |
| ROOT | 35 | 35 | 35 / 35 | 0 | – | – | 0 |
| CENTRE | 9 | 9 | 9 / 9 | 0 | – | – | 0 |
| DIV1 | 150 | 177.5 | 135 / 174 | 25 | 16.5 | 16.5 | 0 |
| FOLD | 2 | 12 | 3 / 11 | 0 | – | – | 0 |
| DIV2 | 122 | 121.5 | 105 / 106 | 17 | 0.5 | 0.5 | 0 |
| FIVE | 46 | 49.5 | 41 / 54 | 5 | 5.5 | 5.5 | 0 |
| LIFT | 13 | 17.75 | 12 / 23 | 1 | 4.25 | 3.75 | **0.5** |
| RECOVER | 0 | 8.5 | 1 / 6 | 0 | – | – | 0 |
| BM_HEAD | 39 | 44.75 | 27 / 34 | 3 | 3.75 | 3.75 | **0.375** |
| BM | 112 | 152 | 98 / 166 | 14 | 30.5 | 30.5 | **0.125** |
| BM_TAIL | 37 | 43.75 | 30 / 44 | 6 | 6.75 | 6.75 | 0 |
| END | 143 | 0 | 65 / 0 | 0 | – | – | 0 |

**Classical predicates.** Use `CCZ qA qB qC if bM`, `BIT_STORE0 bLow if bHigh` and nested `PUSH_CONDITION` / `POP_CONDITION`. The [native API probe](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/mbu.json) tests XOR and AND via classical operations. `CCZ_IF` and an inline `if b0 & b1` expression are unsafe spellings on this wheel. For background see [the instruction reference](https://github.com/quantumlib/Qualtran/blob/main/docs/kickmix/kickmix_instructions.md) and [Luongo et al. on single-qubit measurement-based uncomputation](https://arxiv.org/pdf/2407.20167). The following carry formulas are derived for this implementation.

**Exact marginal effects.** A lost cubic with all three controls available costs one CCZ on half the outcomes. In the eight existing NORM patterns direct CCZ replaces a temporary CCX and HMR, saving eight HMRs but **zero expected products**. That neutral rewrite is excluded from the measured patched streams. For a phase-only adder mask with highest set index J, the final carry is directly quadratic and the remaining number of products is max(J−1,0). The unconditional mean is w−3+2^(2−w). It cannot be subtracted from an inverse that must actually restore sum digits.

For a fixed anchor, each prefix position needed by h independent outstanding bits has union cost 1−2⁻ʰ. The original 20 classical stores already create 21 quarter-priced products. That saves **5.25** relative to charging them all at one half. The only extra 0.5 in the union column is a repeated first carry in LIFT caused by the three-wire limit. A pure highest-bit mask cannot release it. **Additional mask-only saving in the unchanged rows is zero.** A second test considered every paid conditional branch at its entrance. Of 124 Cut 9 branches, 122 contradict a degree≤2 representation on the first witness set. The other two fail on 1,792 and 1,024 legal inputs for the sample fits. Augmenting the witness set gives ranks 328→329 and 317→318, ruling out *any* quadratic fit for those two as well. Lane 1 has 125 exclusions out of 125. This applies to deleting the entire conditional sign block with a Clifford phase at that cut, without changing its inputs. [Rank certificates](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_rank.json)

**Change A, LIFT.** In [the exact rewrite](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_patch.py) find b333 after its measurement. The old block is lines 13,462–13,531 on Cut 9 and 13,360–13,429 on Lane 1 **before** changing MAIN. On that branch compute carries 1,2,3 once. Pay b330 on carry 3 and inhibit its subsequent replay. Use the repeated-sign cubic on carry 3 and digits 3,4 for carry 5. Uncompute the prefix using three HMRs. Five half-priced products become four. The [complete native reverse-adder experiment](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_local.json) on all 32,768 free input assignments and the separate all-outcome test reduce 10+14.25 to 10+13.75. Static HMR drops 28→26. No residual sign remains.

**Change B, four partial banks.** Reserve the final **seven** positions of each C=2 partial adder for the new L=5 repair. Borrow the low source prefix by reversible MAJ/UMA and settle the corresponding incoming ghosts there. [The exact row implementation](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_partial.py) and [local proof](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_partial.json) cover widths 8, 9 and 10 on 32,768 / 65,536 / 131,072 operand assignments. Forward cost remains 6,7,8 respectively. Reverse changes 8.25→8.125, 10.25→10.125 and 12.25→12.125 twice. This saves **4·0.125=0.5**. The thirteen C=3 BM rows at 10.25 and the analogous tail row were untouched. The prior carry-game optimum remains compatible with these results because it lacked the new two-position phase move and the changed partial split.

**No double counting.** Change A uses the cubic to close the LIFT gap. Change B combines carry placement, cubic payment and branch suppression. Neither the old quarter-price credit nor the prefix-union difference may be added again. The two new changes are disjoint.

| Q36 program | Static products | Expected products | Static HMR | Guard groups / local assignments | Expected score |
|---|---:|---:|---:|---:|---:|
| Cut 9 | 1,560 | 1,476.25 | 1,259 | 84 / 208 | 61,604.69 |
| Cut 9 with A+B | 1,567 | 1,475.25 | 1,261 | 84 / 224 | 61,568.69 |
| Lane 1 | 1,556 | 1,471.75 | 1,264 | 85 / 210 | 61,442.69 |
| Lane 1 with A+B | **1,563** | **1,470.75** | **1,266** | **85 / 226** | **61,406.69** |

The new Lane 1 stream contains 1,462 CCX, 88 CSWAP, 13 CCZ, 28 classical zero stores and 36 Z_POW, including 33 arbitrary and two direct T. Exactly 1,394+140/2+25/4+4/8=1,470.75. The patched Cut 9 has 1,399+139/2+25/4+4/8=1,475.25. For the proof I split at guards, checked identical data exits on every live control combination and checked each independent local HMR coefficient. This composes across groups without sampling combinations of the whole transcript. The [native run](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_native.py) separately checks the x register, every scratch bit, phase and actual counts at each x. Its canonical transient ASCII digest is `aee2792cdc64af1f937f00b6785902d3a1bb2944e0a6d16b5bf0b02c6ff7b7c6`.

## 5. Diamond 4 · M10 does not rescue the priced M3

I implemented the [bipolar multiplier and cheaper inverse](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_mac.py) using the actual arithmetic emitter, instantiated both directions in Kickmix for counts and bit-packed every gate with the relevant operands on all x. For an m-bit A and n-bit B the emitted word is

    W = 2AB − (2ⁿ−1)A − (2ᵐ−1)B + (2ᵐ−1)(2ⁿ−1).

Row zero copies the selected A or its complement. Each remaining shifted row uses m−1 temporary carries and a clean top output. The top AND erases by HMR and CZ. That gives m(n−1) forward and (m−1)(n−1) reverse. **The zero cost concerns selecting the row**, not adding it, providing B or routing the correction terms.

| Operand widths | Forward | Reverse | HMR | Isolated peak | With 11 root and four scale wires |
|---|---:|---:|---:|---:|---:|
| 12×13 | 144 | 132 | 276 | 61 | 76 |
| 12×15 | 168 | 154 | 322 | 65 | 80 |

[All-domain MAC receipt](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_mac.json). Set A=r+2048. Then −2rB=−W−(2ⁿ−1)A+B+4095(2ⁿ−1). This gives an exact centered linear contribution. It does not convert it to a phase for free. The shift plus scale takes 14 values for either B precision. The tested 15-bit branch uses shifts 15…28, and needs to provide the leading reciprocal, the quadratic correction and the integer rounding as well.

Three distinct comparisons settle the rescue question.

1. In [Fable A](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_fable/m3c_roundtrip_pricing.py) the 1,661.05 is 94.25+130+2·305.15+21+60+598.5+147. Both 305.15 terms are **divisions**. Even giving away the whole 60-product HO and assigning a 196.49146 phase charge yields **68,306.58** at Q38. Replacing both divisions by a 322-product MAC in a spreadsheet gives a tempting 60,495.41 at Q38. It requires a coefficient, different arithmetic, and a 65-wire kernel.
2. With the full 15-bit coefficient and product banks, keep the 11-bit rounded root and four scale wires. On just 747 legal squares x=s², the input functions of s, A and k plus the constant have rank 11. Appending B increases this to 25. Thus even a clean coefficient producer needs at least 14 products if it starts at this cut with no other nonlinear witnesses. Grant a free leading output, free quadratic, free phase routing and free coefficient erasure. Using Fable's NORM and ROOT prices still gives **80·(94.25+130+14+322+219.234431)=62,358.75**. This conditional estimate applies to the stated separate banks. It cannot be used as a theorem about narrow streamed or implicit coefficients.
3. For the proposed 36-tick 11-bit odd modular stream, even using Neon's cheaper tick gives 1,440 products. At Q36, with the same NORM, ROOT and phase assumptions, that is **67,805.44** before the linear MAC. This is a separate estimate. The odd-root stream and the rounded-root numerical success have distinct accuracy requirements.

**Verdict.** Each concrete architecture still loses above 62k under its stated accounting. No coherent sub-62k combination was found. The two-row MAC saving cannot be subtracted from the three-division ledger. The [cross-check](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_cross.json) includes the rank computation and all arithmetic.

### Where a product could actually be saved

The (3,2) compressor uses `majority(a,b,c)=a XOR (a XOR b)(a XOR c)` and parity a XOR b XOR c. One product suffices in the forward direction. Free HMR erase requires the controls in a suitable frame at cleanup. A true three-to-two map on bare bits would lose which input permutation produced a sum. Retain the required original controls or charge for recovery.

| Stage | What the actual circuit already does | Additional verified M10/M11 credit |
|---|---|---:|
| NORM | The [top-bit test](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/vendor/norm_root.py) is already affine since x21 and x20 cannot both be one. | 0 |
| ROOT and CENTRE | Conditional complement frames and one-product carries. Prefixes 4…15 all occur after normalization. | 0 |
| DIV1 and DIV2 | Short signed additions. A decision is needed for the next row. Deferring the ripple in a carry-save word also defers that decision. | 0 |
| FIVE, LIFT and RECOVER | [folded.py](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_xhigh_sub52k_breaker/src_cr/folded.py) already feeds folded majorities into the short rows. The new LIFT savings are counted under M9. | 0 |
| MAIN | Reused divisor, fixed odd low digit and sign frames. There is no independent controlled partial-product plane. | 0 |
| END | Routing, sparse exceptions and conditional swaps. No full-size MAC. | 0 |

Of the 1,060,852 unavailable 22-bit strings, 1,048,576 are top pair 11. Counting the promise again after a variable shift is invalid. The [one-octave recode experiment](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/care.json) costs 20 CSWAPs each way, and omitting the √2 correction fails 1,398,101 inputs. The tested complete correction adds 328.187686 equivalents. The DD6 folded-row and V30 stage descriptions do not establish another replacement. No executable V30 circuit was available for a direct gate audit, so zero credit there means **unverified**. The #52 polynomial already uses sign-selected arithmetic. A second blanket factor-of-two reduction would also double count.

## 6. Diamond 5 · Phase savings must survive real word generation

[Actual masks and Fable word](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_care.py) · [phase results](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_care.json) · [lattice and dual code](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_angles.py) · [witness weights and exact counts](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_angles.json)

The fixed Lane 1 coefficient vector passes. Unfitted nominal angles fail 40 inputs. Removing the least mask with the others frozen fails 490, rounding the raw word fails 526 and rounding the calibrated absolute phase to the 32-angle grid fails 447.

**Re-fitting cannot save the lost mask in the fixed branch of the fit.** I allowed 32 real angle changes and a free intercept on the actual remaining masks. For a fixed wrap and signed error eᵢ, each inequality is ±(eᵢ+Bᵢ·a+b)+margin ≤ tolᵢ. A single-thread LP found a dual support on a subset of 3,084 legal rows. Exact rational elimination gives 26 positive weights that sum to one, cancel all 33 free columns and bound the attainable margin by **−17,177,849,689,886 / 2,376,975 = −7,226,769.18768**. This excludes every coefficient refit within that unwrapping. Different masks, different wraps or arithmetic changes remain open.

| Phase construction | Arbitrary rotations | Ideal minimum slack | Charge including direct T | Gross saving vs Lane 1 | Failures when quantizing the calibrated Lane 1 phase |
|---|---:|---:|---:|---:|---:|
| Lane 1 calibrated | 33 | 71,998,893 | 234.99139 | 0 | 0 |
| Fable accurate 36-bit output | 33 | 402,122,068 | 223.27646 | 11.71493 | Separate numerical producer |
| Fable accurate 35-bit output | 32 | 256,136,269 | 219.23443 | 15.75696 | Separate numerical producer |
| L2, 27 fine bits | 31 | 382,696,309 | 209.67827 | 25.31312 | 465 |
| L3, 24 fine bits | 30 | 303,053,533 | 204.13767 | 30.85372 | 1,974 |
| L5, 19 fine bits, implicit origin | 29 | 338,700,456 | 196.49146 | 38.49993 | 3,034 |

For the accurate word I used the rounded integer root, 15-bit linear coefficient, 7-bit square argument, 6-bit quadratic address and 5-bit rounded quadratic scale. The table includes the 0.25 direct T charge on the binary word. The 219–223 comparison is arithmetically sound. Its producer uses r and s absent from Lane 1 at the kick. At Q36, even an entirely free substitution of the 35-bit charge leaves **60,839.44**.

For L levels the fractional coordinate is modulo one eighth-turn. Take w=3⁻ᴸ, δ=w/2ᶠ, the paired weights (−3⁻ⁱ,3⁻ⁱ+δ/2ⁱ) and binary fine spacing δ. For L5 replace the last negative weight with a positive weight controlled by the complemented selector. That realizes an origin of +1/243 without an extra arbitrary constant rotation. Neon's original shifted L5 gives 196.49462 ignoring any separate cost of the offset and fails 3,088 when applied to the calibrated phase. For each target I test every covering fine interval **and both nearest exterior endpoints**, using integer ticks. The ideal columns assume a free oracle for the nearest code. They do not prove a realizable encoder or that rounding the existing word is the only encoding strategy.

At Q36 even a zero-cost L5 encoding of the ideal phase would give **60,020.69** at the new product count. At hypothetical Q35 it gives **58,353.45** before **all** additional products. That leaves only 6.58625 for both the width reduction and the encoder to beat V30. The verified Q35 CR7 HO premium alone exceeds this. L2 and L3 already give 58,814.99 and 58,621.07 in that unattained Q35 scenario.

**R≤28.** The peer's L5 R28 fails 31,440 legal x in my nearest-point implementation. On [the N=407 candidate](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_neon/m8_exp4_results.json) I get 429,031 failures, versus 429,055 reported, with identical worst slack −13,577,380,674. Checking both adjacent interval endpoints can change the count. The decision is unaffected. The 1.0873 ratio is the sieve estimate, while the actual candidate has worst ratio about 4.078. The reported 37,964-tuple search is evidence about its family. A continuous cover requiring 45 million points cannot be used as an unrestricted lower bound for a finite set of 3,133,452 targets. Doubling by reflection also requires disjoint covered mass. Retire the tested encoders. There is no universal proof that 29 arbitrary rotations are necessary.

## 7. Build specification and falsifiable targets

**Verified implementation order.** Use the [Lane 1 source](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_end_main_sub59k/src_v2/core.py) and [existing stage ledger](D:/tri-model-blitz/04-google-quantum-vqcc/sota_strike/invsqrt_neon_q36_end_main_sub59k/output/stages.json). In the source generator replace the four `partial_bank` adjoints with [partial7](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_partial.py), reserving fresh internal measurement indices and preserving the original forward debt indices. The reference diagnostic patches the raw reverse spans for blocks 45, 43, 41 and 40 before simplification, then relocates the six existing affine rewrites by their common displacement. Re-establish the local CX frame at the LIFT cut and apply [fix5](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_patch.py) to the b333 repair. The reference code in [build_layer](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_fuse.py) asserts the baseline source matches the archived unmodified KMX before trying these changes. It creates no circuit file. For a permanent independent generator, emit the analytic operation templates before serialization and rerun the affine matching. The diagnostic uses existing source and text for comparison and is not a packaged independent submission.

| Stage | Original Lane 1 | Verified delta | Verified complete Q36 | Q35 status |
|---|---:|---:|---:|---|
| NORM | 97 | 0 | 97 | Fits |
| ROOT + CENTRE | 88 | 0 | 88 | Fits |
| DIV1 | 327.5 | 0 | 327.5 | Bundle repair missing |
| FOLD | 13 | 0 | 13 | Fits |
| DIV2 | 243.5 | 0 | 243.5 | 251 raw in isolation |
| FIVE | 95.5 | 0 | 95.5 | 99.75 |
| LIFT | 30.75 | −0.5 | 30.25 | 34.8828125 |
| RECOVER | 8.5 | 0 | 8.5 | 9 |
| MAIN head | 83.75 | −0.375 | 83.375 | Restore missing |
| MAIN body | 264 | −0.125 | 263.875 | Carry bank short |
| MAIN tail | 80.75 | 0 | 80.75 | No integrated price |
| END | 139.5 | 0 | 139.5 | Classifier missing |
| Products | **1,471.75** | **−1** | **1,470.75** | Unbuilt |
| Charge | 234.991391 | 0 | 234.991391 | Depends on output masks |
| Expected score | **61,442.69** | **−36** | **61,406.69** | Unbuilt |

**Projected end to end.** I would triage a new Q36 architecture against these strict net budgets. They are calculated directly from `target/Q − charge`. Negative savings would allow extra cost. Every new classifier, decoder, route and sign repair must be included. Rounding in the table is for reading only. [Exact calculations](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_cross.json)

| Target | Max Q36 products, current charge | Further Q36 saving required | Max Q35 products, current charge | Further Q35 net saving vs 1,470.75 | Q36 saving even with ideal L5 before encoder |
|---|---:|---:|---:|---:|---:|
| V30, 58,583.97 | 1,392.3411 | 78.4089 | 1,438.8363 | 31.9137 | 39.9090 |
| 58,000 | 1,376.1197 | 94.6303 | 1,422.1515 | 48.5985 | 56.1304 |
| 56,500 | 1,334.4531 | 136.2969 | 1,379.2943 | 91.4557 | 97.7970 |
| 56,000 | 1,320.5642 | 150.1858 | 1,365.0086 | 105.7414 | 111.6859 |
| 55,000 | 1,292.7864 | 177.9636 | 1,336.4372 | 134.3128 | 139.4637 |
| 54,000 | 1,265.0086 | 205.7414 | 1,307.8658 | 162.8842 | 167.2415 |
| 52,000 | 1,209.4531 | 261.2969 | 1,250.7229 | 220.0271 | 222.7970 |
| 45,000 | 1,015.0086 | 455.7414 | 1,050.7229 | 420.0271 | 417.2415 |

**Concrete gate allocations for a replacement search.** The following numbers are deliberately chosen spending caps. Only the first row is implemented. In each other row zero in FOLD assigns its entire job to NORM, DIV1 and END. It does not permit deleting k or its signs. The score column assumes unchanged 234.991391 phase cost and Q36. I retain the existing ROOT interface because of the rank result.

| Milestone | NORM | ROOT+C | DIV1 | FOLD | DIV2 | HO | MAIN | END | Total products | Conditional score |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Verified | 97 | 88 | 327.5 | 13 | 243.5 | 134.25 | 428 | 139.5 | 1,470.75 | 61,406.69 |
| First V30 challenge | 84 | 88 | 312 | 0 | 241 | 120 | 397 | 126 | 1,368 | 57,707.69 |
| Further headroom under 58k | 84 | 88 | 303 | 0 | 238 | 118 | 390 | 124 | 1,345 | 56,879.69 |
| 56k challenge | 82 | 88 | 289 | 0 | 228 | 108 | 375 | 119 | 1,289 | 54,863.69 |
| 55k challenge | 80 | 88 | 282 | 0 | 223 | 105 | 367 | 116 | 1,261 | 53,855.69 |
| 54k challenge | 78 | 88 | 275 | 0 | 218 | 101 | 360 | 114 | 1,234 | 52,883.69 |

**The next experiment I recommend** is a joint scale and endpoint redesign with the exact P/U care set and the current phase masks frozen. NORM+FOLD+END costs 249.5 now. A target of 210 would release 39.5. Even then the rest must release more than **38.9089** to beat V30. A MAIN target of 397 would release 31 more. That requires changing the stage contract or row arithmetic beyond the existing three-clean carry game. At least **7.9089** would still have to come from DIV1, DIV2, HO or the phase bill. These are checkable stop conditions, not claimed additional savings. For a separate DD6 effort the decisive deliverable is the complete low-word and recovery operation under the residual budget in Section 3.

## 8. Reproduction and limits

The [replay driver](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_replay.ps1) runs the Windows Python environment and local Kickmix wheel used in Round 1. From PowerShell, check the existing evidence first. The second command recomputes all 24 diagnostics serially and overwrites their local JSON receipts. It never writes a KMB.

~~~powershell
Set-Location -LiteralPath 'D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt_v2\scripts_astra'
& .\r2_replay.ps1
& .\r2_replay.ps1 -Recompute
~~~

[Verification code](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/r2_receipts.py) checks SHA-256 for the recorded dependencies, including source circuits and the official verifier, and checks proof counts, precision and branch invariants. [The manifest](D:/tri-model-blitz/00-alphaevolve-arena/council_invsqrt_v2/scripts_astra/ROUND2_RECEIPTS.json) records the current files by hash. Receipts include time and working set so their hashes may change on replay. The maximum measured Round 2 peak was **127,737,856 bytes**. The Windows native simulation used batches of 8,192 and seed 1901 plus the first x in each batch. No WSL, GPU, multiprocessing, official salts or uploads were used. All diagnostics finished. No peer Round 2 report was consulted.
