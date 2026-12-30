# q26 at reverse MAIN t12

**Result.** The chair's five-product lower bound survives independent replay and an independent combinatorial check. A stronger, separate result excludes hiding any of those five products in the first one to four carry products of a conventional low prefix, under the input restriction below. A different sign frame works for the data at the first transition. Its full inverse and phase corrections are open. I emitted no candidate and claim no net saving.

Run in this directory with Python, NumPy and g++ on PATH. Set KEY13 if the frozen folder has moved. The scripts use one thread and write only here. The first command recreates the intermediate cuts.npz. The next three use that file, never another lane's replay.

```powershell
python -B reach.py
python -B audit.py
python -B fuse.py
python -B transition.py
```

## What survives the cut

The source is key13's bm.py, core.py, reduced.py, formulae.py, vendor/invsqrt_fc_narrow.py and emitted output/invsqrt.kmx. Re-encoding with binary.py matches SHA-256 `27ff6f0e634fc544fa5d6c06cd45815756f70b02a00781f3ab9c1c85e8045737`. In reach.json the data simulator splits every distinct active data guard and rejoins only at bitwise equality on all 36 wires across 3,133,452 legal x. There are 17 such intervals through 11632. This verifies computational data for all measurement histories at the cuts. It does not simulate their phase.

At 11423 let v be q15 through q21, little endian, d=257+2v, t=q34 and s=q26. The ten-bit word on q8 through q14, q29, q27, q34 needs XOR 2 at the optimized entry. Call this normalized word Y. The exact output at 11632 is W=(Y+(1−2s)d) mod 1024, with all other wires unchanged. There are 22,849 distinct (v,Y) pairs. The 1,537,196 positive s samples are determined by address v+128t on 191 addresses, zero conflicts. Without t there are 31 conflicts. The truth string and all 65 absent addresses are in reach.json.

There are **65 independent Boolean choices** for an unrestricted completion. The restriction matrix at degrees 4, 5, 6, 7, 8 has ranks 163, 191, 191, 191, 191. Degree 4 fails. Degrees at most 5, 6, 7, 8 respectively leave **28, 56, 64, 65** independent coefficients. A five-product circuit could have degree six. Degree alone does not give the bound.

## Independent audit of prove_five.py and five_bound.json

Fix an HMR history. CCX and CSWAP add at most one new Boolean product each, with CSWAP using the data XOR. Diagonal gates cannot create classical data. Four products read at most eight original linear forms besides previous products. In their common kernel, the output difference must be a fixed linear functional. This uses the unmodified cut, no hidden retained features and a deterministic computational output s. An affine modification of s can be removed for free. The argument does not price a phase-only obligation.

In audit.json the 17 coordinates (v,Y) have at least 512 kernel vectors at zero difference on the other 15 wires. delta.cpp found 970 directions without a conflicting pair. For any direction with nonzero divisor difference the intersection of those 970 with their translate has size at most 266. A kernel is translation invariant by its own members. Thus only 773 directions survive, forcing a nine-dimensional hyperplane on Y. Exhaustion leaves exactly two projections, (v,Y8) predicting s XOR Y9, or (v,Y9) predicting s. Rank eight is already consumed there. Every other input unit therefore has a lift to the full kernel. Directly projecting each set of pairs that differs by that unit gives 511 of 512 possible (address difference,label difference) codes, missing only (0,1). Hence every lift has zero projected address and zero adjusted sign. No outside wire can help a four-product realization under these assumptions.

The remaining subtlety is whether the top form must be simple even with shared AND outputs. Eliminate product variables in reverse topological order, starting at an affine output. Each substitution can raise degree by at most one. Reaching degree five requires a rise at every substitution. In the top homogeneous part, repeated variables drop degree, so multiplication acts as exterior multiplication over GF(2). Each step contracts the old form by the eliminated variable, then wedges it with two linear forms. Contraction of a simple form is simple or zero, by choosing a basis with only one nonzero contraction. This proves the claimed necessity for arbitrary fanout.

I enumerated **three-dimensional linear flats** in eight bits. Their indicators represent every product of five independent forms modulo degree four, by complementing all factors. None of the 97,155 flats fits either partial table after a quartic correction. The 222-address alternative even fails unrestricted degree five. Each positive control admits one flat. No counterexample was found. The optimistic separate-restoration cap is 11.25−5=6.25 equivalent products, giving 59,644.135 at Q36 under fixed key13 phase pricing.

## Fusing the low carries

The experiment in fuse.json permits an arbitrary XOR–AND graph on v,t and the low m bits y of Y. Its required output is (y+(1−2s)d) mod 2^(m+1), including the toggle into the next target. It may toggle that target directly, with no read of its incoming value. No explicit s output is required. Bit 1 of the sum XOR y1 XOR y0 XOR v0 already equals s. This model excludes additional live inputs, a different output frame and deferred upper bits.

| m | Addresses with every y | Ordinary carry products | Joint lower bound |
|---|---:|---:|---:|
| 2 | 189 | 1 | 6 |
| 3 | 189 | 2 | 7 |
| 4 | 177 | 3 | 8 |
| 5 | 172 | 4 | 9 |

Restrict to the full fibers in the table. Kill the earliest remaining AND with a y-dependent operand by setting that operand to zero, solving for one free y bit. Earlier gates depend only on the address. Each step therefore restricts y to an affine space with fixed directions and address-dependent offset. Stop when every product is independent of the free bits. If two free directions remain, the input-output graph must contain the same translated two-dimensional plane directions for every signed d. Exhaustion of these small graphs finds empty intersection for every m in the table. At least m−1 gates were eliminated. Setting remaining free bits to zero still leaves a circuit for s at all full fibers.

On these smaller domains the quartic interpolation has full column rank 163. For m=4 one degree-five flat survives, for m=5 there are 147. Each determines a unique completion. The first gate's two independent controls and their XOR must each, on fixing either value, reduce the circuit to three gates. Multiplying each restricted output by its hyperplane indicator must then give a simple degree-five component or zero. Only one m=5 completion passes this test. Repeating on its slices for the next gate reduces the possible first-control normals from {32,64,96} to {64,96}, which cannot contain the required triple. Thus the residual costs at least five. At m=6 there are only 150 full fibers and even a quartic extension fits. The argument stops there.

## A different sign frame

Use the low bit as pivot. XOR its old and new values into the next eight positions around a toggle by s(v,t). This complements the low nine bits by s, leaving the high bit intact and q26 available. Two conditioned Z gates on that pivot cancel the new HMR sign m·s. The same paired CNOT trick can send s to the idle tap. A positive d addition now gives B=(Y XOR 511s)+d = W XOR 511s modulo 1024. This is a data construction requiring a synthesized pivot toggle, not a free operation.

Let g be the source w22 graph evaluated on q21 through q16 and 1 XOR s. Although (v,W9,W8) has nine conflicts for s, (v,B9,B8) has none. More usefully, **h=s XOR g depends only on q16 through q21 and B9**. It has 114 care addresses and degree at least five. The exact table is in transition.json. Toggling the low nine positions by h leaves W XOR 511g. The following projected subtraction agrees with key13 after accounting for the uncomplemented top. Subsequent original frame toggles at t13 through t16 have 0, 0, 1, 7 conflicts respectively using v plus only the projected top bit. Using the full projected remainder clears the conflicts.

The unmodified adder emitter prices t12…16 at 41.5 products. Granting four clean wires and one less bit above t12 gives 33 for the bare adders. **8.5 is gross only.** The initial toggle still needs at least five products, h at least four, and replacing the old frame networks, high carry phase debts, taps and final projection remains unpriced. The old endpoint join includes g·s, which after substitution contains s·h. The tested quadratic span on (v,t,s) and (v,B9,h) has rank 63 and misses this cross term. The next decisive test is to retain one sign feature through the first addition or use intermediate carries to settle s·h, then synthesize the later projected toggles and price the entire inverse. No rotation, error margin or final score was measured for this proposal. No salt runs.
