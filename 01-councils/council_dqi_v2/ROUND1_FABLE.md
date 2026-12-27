# Council #5 (DQI co-design) · Round 1 · Chair 3 (Fable): pebbling, register lifecycle, architecture

**Verdict.** I found no verified route to 290B, and on my numbers 270B is out of reach for every in-place decoder of the #47 family unless a multiplication kernel gets cheaper. #47 sits at a corner fixed by three laws that I can state and check. The scan needs a value interpolant, so one in-place division by Λ′ is unavoidable. The verifier's failure price forces 24-bit pivots, which fixes Q at 888–889. The compute–scan–uncompute sandwich makes T = 2·(product work) + (scaling service) + scan, and the product work already runs at 3.5–4.1 Toffoli per output bit.

What is left is 88,279 T of scaling service, where the one proven block bound (a synthesis closing, 206 against 321) sits 36% below actual cost, and the product kernels themselves, which are 84% of decode T. Reaching 290B at Q = 889 needs −18,552 T. That is 21% of all service or a 7.8% cut in every product kernel. Reaching 270B needs −39,795 T, more than the 31,780 T that service would shed if that 36% held at every site.

Blind round: I read only the official verifier and reference circuit, the #47 `source.zip` and `evidence.zip` text members, and the two Council #3 consensus files. No circuit was loaded, built or simulated at gate level.

## How to read the claims

| Tag | Meaning |
|---|---|
| **V** | Verified here by a script in [scripts_fable](scripts_fable/); receipts in [scripts_fable/receipts](scripts_fable/receipts/) |
| **L** | Read from #47's archived ledgers or source, recomputed by [s2_ledger47.py](scripts_fable/s2_ledger47.py) |
| **Q** | Quoted from Council #3 or earlier measurements, not re-derived |
| **P** | Projection from measured kernel prices; not a measured score |

## 1. Exact objective (Question 4)

All numbers in this section are **V** from [s1_objective.py](scripts_fable/s1_objective.py), which copies the verifier's formulas and cross-checks the eigenvector to 3e-16 with a 60-digit Sturm bisection.

**Weight law.** Mean weight is 31.047. The mass is entirely in weights 19–35.

| k | w_k² | P(weight ≤ k) | | k | w_k² | P(weight ≤ k) |
|---:|---:|---:|---|---:|---:|---:|
| 16 | 1.281e-07 | 1.575e-07 | | 26 | 1.709e-02 | 2.995e-02 |
| 17 | 6.137e-07 | 7.713e-07 | | 27 | 3.412e-02 | 6.407e-02 |
| 18 | 2.695e-06 | 3.466e-06 | | 28 | 6.151e-02 | 1.256e-01 |
| 19 | 1.086e-05 | 1.433e-05 | | 29 | 9.928e-02 | 2.249e-01 |
| 20 | 4.020e-05 | 5.452e-05 | | 30 | 1.418e-01 | 3.666e-01 |
| 21 | 1.367e-04 | 1.913e-04 | | 31 | 1.758e-01 | 5.425e-01 |
| 22 | 4.274e-04 | 6.187e-04 | | 32 | 1.839e-01 | 7.264e-01 |
| 23 | 1.227e-03 | 1.846e-03 | | 33 | 1.539e-01 | 8.803e-01 |
| 24 | 3.229e-03 | 5.075e-03 | | 34 | 9.199e-02 | 9.723e-01 |
| 25 | 7.778e-03 | 1.285e-02 | | 35 | 2.767e-02 | 1.000e+00 |

Weights 0–15 total 2.9e-08; the full table is in the receipt.

**R(ε₊).** With zero failures in 102,400 shots, ε₊ = 0.000866058730 and R = 1.191260464812. This 19% factor is set by the shot count and cannot be engineered away.

| Failures in one draw | ε₊ | R | T-equivalent at (889, 326,578) |
|---:|---:|---:|---:|
| 0 | 0.000866059 | 1.191260465 | 0 |
| 1 | 0.000910420 | 1.196731499 | +1,500 |
| 2 | 0.000948816 | 1.201388060 | +2,776 |
| 5 | 0.001047950 | 1.213105214 | +5,989 |
| 10 | 0.001188030 | 1.229010532 | +10,349 |

**Exchange rates.**

- One qubit at Q = 889 is worth 734.3 T/shot. The 49 ancillas cost a factor 1.12007, or 35,009 T-equivalent.
- One expected failure per draw costs about 1,500 T. A per-shot failure probability p costs 1.54e8·p T. Half a failure per draw (p = 4.9e-6) costs 724 T.
- Abandoning all weights below τ costs 24 T at τ = 17, 118 T at τ = 18, 519 T at τ = 19, 2,002 T at τ = 20 and 6,414 T at τ = 21.

**The tail floor is already optimal.** An earlier measurement on the parent build priced eight extra tail slots at +1,272 T, about 159 T per two weights (**Q**). Supporting weights 17–18 is worth 495 T and costs about 159, so it stays. Supporting 15–16 is worth 23 T, so it goes. The inherited first tail at slot 17 is the optimum.

**One draw per circuit.** The verifier seeds its sample from the SHA-256 of the circuit bytes, so a submitted circuit has one fixed draw. I price failures by expectation and assume no hash selection.

**Mean T is input independent.** The gate set has one measurement, HMR, whose outcome is a fair coin independent of the computational value. Classical bits are written only by `BIT_STORE`, `BIT_INVERT`, HMR and the mask inputs (`op_type.h`). So the number of executed Toffoli-like gates depends on the masks and the coins only. Every syndrome and every error weight costs the same. The weight law reaches the score only through the failure count.

**Classical branching cannot make mean T much smaller than static T.**

- A fix-up with a shared nonlinear core, guarded by a k-bit mask, runs with probability 1 − 2⁻ᵏ. That is 0.99976 for a 12-bit word.
- AND ladders and bilinear products already uncompute for zero Toffoli.
- #47 has 5,286 conditioned gates on the return pass (**L**) and saves 890.8 T. Firing all of them with probability ½ would save 2,643 T, which is 0.81%.

## 2. Where the 327,469 Toffolis go (Question 1)

The ledger figures in this section are **L** from [s2_ledger47.py](scripts_fable/s2_ledger47.py). The release ledger gives the stage totals. The per-family split uses the interim 327,654-gate build, which has the same schedule.

**The 3–5× overhead is not algorithmic.** The forward key equation costs less than classical Berlekamp–Massey.

| Step | Static T | Running total | Note |
|---|---:|---:|---|
| Forward key equation (extract, terminal, synthesis) | 89,625 | 89,625 | 1.74 t² products; classical range is 51,450–102,900 |
| Forward converter | 41,956 | 131,581 | 0.82 t²; exists only because of the scan (section 3) |
| Scan | 44,031 | 175,612 | 10.94 T per position |
| Mirror of the forward pass | 131,581 | 307,193 | reversibility |
| Return premium | 20,276 | 327,469 | 19,422 in the mean; section 3 |

So the three parts asked for are these.

- **(a) Algorithm and representation.** −13,275 T against 2t² for the key equation, then +41,956 for the converter.
- **(b) Reversibility.** A factor 2 on the decode, plus 20,276 of premium.
- **(c) Register pressure.** Almost nothing in T (Council #3 measured 4,607 T at +12 qubits, **Q**) and 12.0% in Q². All nine working stages peak at 889.

**Product work versus scaling service.** I split the decode by whether a family costs the same in both directions.

| Budget | T | Share of decode | Content |
|---|---:|---:|---|
| Symmetric product work | 195,344 | 68.9% | Extract 47,881 each way, synthesis body 24,948, converter 24,843 |
| Scaling, reciprocal and phase service | 88,279 | 31.1% | Extract 7,707 forward and 12,862 return; converter 17,136 and 22,521; closings 84 and 339 at 33 slots; terminal 14,094 |

Four kernel classes account for 238,950 T, which is 84.3% of the decode: 2,935 products at 42, 516 at 99, 360 aligned blocks at 166 and 26 joint blocks at 186. These run at 3.46 to 4.13 Toffoli per output bit. The best known asymptotic lower bound for bilinear multiplication of binary polynomials is about 3.52 per bit (Brown and Dobkin; cited, not checked here). Council #3's flip-graph searches found no lower rank (**Q**). The product work is on a plateau.

### Law A: the pivot-field law, and why Q = 889

[s3_pivot_field.py](scripts_fable/s3_pivot_field.py) runs a word-level in-place Thiele chain with synthesis for two families of 35 quadratic places (**V**).

| Family | Residue algebra | Shots | Correct | Non-invertible pivots |
|---|---|---:|---:|---:|
| Irreducible places (the #47 lineage) | GF(2²⁴) | 2,500 | 2,500 | 0 |
| Split places on 70 gauge-killed code positions (600 shots with planted node hits) | GF(2¹²) × GF(2¹²) | 6,000 | 5,770 | 230 |

The split family is a pure GF(2¹²) decoder, and it is algebraically sound. Each lifting product becomes two independent 12-bit products (84 T against 99). An error sitting on a node is absorbed correctly: the locator keeps that root and the numerator vanishes there, in all 2,848 completed shots that had a node hit. No completed shot was wrong.

It fails anyway. On uniformly drawn positions, 176 of 5,400 shots (3.26%) hit a non-invertible pivot: 1.85% without a node hit (the model 70 × 2⁻¹² gives 1.69%) and 5.8% with one. At that rate R ≥ 4.63, a score factor of at least 3.89.

The failure budget of about 0.5 failures per draw allows 0.02 unguarded 12-bit pivots per shot, or 82 unguarded 24-bit pivots. A 12-bit pivot vanishes with probability 2⁻¹² whatever the nodes are, and every nonzero element of GF(2¹²) is also a code position, so node hits make it worse. Safe pivots need a 24-bit residue field. Three widths follow:

- the rolling pivot (the carry, or equally the second component of the projective pair) is 24 bits;
- a word that replaces a pivot-sized word is an atomic 24 bits;
- a 24-bit reciprocal needs a 12-bit norm and its 12 to 13-bit inverse.

840 + 24 + 12 + 13 = 889. This is the extract bottleneck that Council #3 recorded for #47: 840 data, 24 carry, 12 norm and 13 lifted helpers (**Q**). The same law explains why the synthesis return divides at a quadratic node: a 12-bit closing division would add 66 pivots of 2⁻¹² each.

Read this way, the conjugate product and the norm that every 24-bit division carries (99 + 42 T) are the guard on a 12-bit reciprocal: the norm is zero only when the 24-bit pivot is. Council #3 priced the alternative, coherent pivot selection, at about +200 T per call (**Q**), so the guard #47 already uses is the cheaper one.

A fully guarded 12-bit design is the reference synchronised Euclid. Its registers alone need at least 1,815 qubits by census of the source, a factor 4.17 in Q² before any gate is counted.

**Answer to "pure GF(2¹²) at Q = 853..877".** No. The width is reachable, about 877, but the unguarded version loses a factor 3.9 to failures and the guarded version loses more than 4 to width.

### Law B: the pebbling law

[s6_width_pebbling.py](scripts_fable/s6_width_pebbling.py) prices space against time (**P** from measured prices).

**The game.** Pebbles are 12-bit words. Four moves exist.

- A lifting step x ← x + a·b costs the rank of the product and no pebble.
- Replacing a word (a scaling) needs one clean pebble of the word's size. The old value leaves for free on the forward pass and through a reciprocal service on the return (section 3).
- Any other word leaves for free only if it is a product of two live words.
- Every extra pebble costs 734 T per qubit for the whole circuit.

**The solution.** With lifts near 80 T and words at 8,812 T, the optimum holds no duplicate word. It lifts in place everywhere and keeps exactly one pivot-sized scratch word and one reciprocal. That is the #47 corner.

**The evidence.**

- A duplicate 12-bit word costs 8,812 T. A lift costs about 80 T. A word must remove more than 110 lifts to pay.
- **Blocked transfer matrices** (half-GCD or Welch–Berlekamp style). Evaluation at fixed nodes is free, so an explicit 2×2 matrix for L levels acts on a later node with two products instead of L lifts. The matrix duplicates 2L words.

| L | Extra qubits | Net T, round trip | Score change |
|---:|---:|---:|---:|
| 4 | 96 | +14,686 | +87.0B |
| 6 | 144 | +7,018 | +116.6B |
| 8 | 192 | +16,395 | +170.0B |
| 17 | 408 | +81,203 | +509.7B |

Every block size loses in T alone, before the qubits are charged.

- **Information slack.** The correctable syndromes are 2^706.84 of 2^840 (**V**). The 133-bit deficit is log₂ 35!, because positions are an unordered set. No representation the decoder reaches exposes it as idle |0⟩ wires.

**Pareto frontier.** Within in-place decoders with safe pivots, the frontier is one corner, not a curve.

| Design point | Q | T/shot | Failures | Score | Tag |
|---|---:|---:|---|---:|---|
| #47 | 889 | 326,578 | 0 in 512,000 | 307.466B | official |
| Simple-node public lineage (QV2 kit) | 889 | 333,238 | about 0.75 per draw | 313.74B at zero failures | Q |
| Council #3 narrowing to 877 | 877 | +52,772 | — | 347.6B | Q |
| Pure GF(2¹²), unguarded | about 877 | about #47 | 3.26% of shots | ≥ 3.9× | V rate, P width |
| Reference-style guarded GF(2¹²) | ≥ 1,815 | not computed | 0 | ≥ 4.17× from width | census |
| Berlekamp–Massey, riBM or explicit Welch–Berlekamp (syndromes kept, Λ and B built beside them) | ≥ 1,692 | ≥ 2t² products forward | — | ≥ 3.62× from width | P |

## 3. The converter and the return premium (Question 2)

**Why the converter exists.** The scan can afford one zero test per position (section 4). So the state at scan time must make both Λ(x_j) and the error value at a root linear in the stored bits. [s4_converter.py](scripts_fable/s4_converter.py) checks the following on 60 random weight-35 patterns (**V**).

- Λ′ = b² and Λ = a² + x·b², with a and b of degree at most 17.
- A half-size Bezout identity u·a + v·b = 1 gives 1/Λ′ ≡ x·u² + v² (mod Λ).
- N = Ω·(x·u² + v²) mod Λ interpolates the error values. In the variable y = √x this reads ν = ω/λ′ mod λ: one modular division of degree 35.
- S_i is the coefficient of x³⁴ in N·xⁱ·Λ′ mod Λ. The syndromes are the trace moments of N.

So the converter is exactly one in-place division by Λ′ in F[x]/(Λ). It is in place because (Λ, Ω) already fills the 70 words.

**A zero-converter decoder does not pay.**

| Route | Cost | Tag |
|---|---:|---|
| #47 converter, both directions | 89,280 T = 22.18 T per scanned position | L |
| Forney division at every position | +69 T per position = +277,794 T | P |
| Bilinear phase Σ rᵢ·Sᵢ with r = M mod Λ (identity checked) | 143,290 products ≈ 6.0M T | V identity, P cost |
| Keep (Λ, Ω, u, v) and scan with 12 extra ANDs | +34 words = 408 qubits | P |
| Textbook Bezout, then multiply, then reduce | 140,397 T forward, and 34 extra words | V count |

A converter-free scan wins only below 22.18 T per position for the whole Forney step. A 12-bit reciprocal alone costs 57.

The forward converter at 41,956 T is within 9% of the 918-product count of a half-size Bezoutian solve with two right-hand sides (38,556 T). I found no slack in its product work.

**Why the return costs 19,422 more.** The cause is one mechanism, which I call deferred payment.

- On the forward pass, a word erased by HMR leaves a phase debt. If that word reappears on the return pass, the debt is settled there with Z gates at zero Toffoli. #47 does this: `npclose.py` repays `record.old_target_mask` with a CZ on the reconstructed word (**L**).
- The return pass has nothing after it, so it cannot defer. It must rebuild every word by a true division, or pay a quotient-erasure phase that needs the reciprocal again.

A phase-exact toy of one scaling event confirms the accounting on 20,000 random cases (**V**). Forward costs one product. Return costs one reciprocal, one product and the reciprocal clean-up.

The ledger shows the same thing (**L**).

| Site | Forward | Return | Count | Premium |
|---|---:|---:|---:|---:|
| Synthesis closing | 84 | 339 | 33 | 8,415 |
| Quotient-erasure phases (15 carries, last pivot, 16 converter) | 0 | 219 | 32 | 7,008 |
| Converter Hermite cells and top traces | 2,079 | 6,592 | 8 cells | 4,513 |
| Narrow and wide reciprocals in extract | 3,168 | 4,625 | — | 1,457 |

These rows add to more than the 20,355 interim premium because the forward pass also has services that the return does not repeat (a first ratio of 2,320 and an upper payload division of 4,004, for example).

**Which events are cheap.** An event whose forward step multiplies (synthesis) pays one reciprocal service, on the return. An event whose forward step divides (extract heads, converter quotients) pays twice, because the forward pass needs the quotient as a value and the return pass must erase it. Decoding is a solve, so its forward steps are mostly divisions. I found no reformulation that turns them into products without storing unnormalised heads, which costs words.

**A symmetric single-representation decoder.** The premium is not a defect of #47's schedule. Any in-place decoder that normalises its intermediate words pays one reciprocal service per scaling event that the mirror image does not. The premium can shrink only if events get fewer or the division kernel gets cheaper.

## 4. Dirty qubits and the scan (Question 3)

**Supply of dirty wires is not the constraint** (**V**, [s6_width_pebbling.py](scripts_fable/s6_width_pebbling.py)). While node i of a row-oriented chain is processed, 24·(34 − i) qubits of later nodes are untouched: 816 at the first node, a lift-weighted mean of 264, zero at the last. During synthesis the heads not yet absorbed are untouched, 768 qubits at the first slot and none at the last. In the converter and the scan no wire stays untouched for the whole stage, but any single primitive touches under 100 of 889 wires, so the rest are idle while it runs.

**What a dirty wire can do is the constraint.**

- A product parked on a dirty word and used as a multiplier costs four products instead of two (identity checked on 5,000 cases).
- A word that must replace data cannot be dirty.
- An HMR target cannot be dirty.
- A zero-test ladder on dirty wires costs 40 instead of 11.
- A zero-scratch scaled swap does exist: three lifting products map (V, B) to (B/s, s·V), which is exactly a head division paired with the next node's scale-in (**V**, 5,000 cases in [s4_converter.py](scripts_fable/s4_converter.py)). It needs the reciprocal 1/s as a live 24-bit word, so it does not lower the width.

| Clean wires replaced | Saves | Costs | Result |
|---|---:|---:|---|
| 12-bit reciprocal output, about 230 sites | 8,812 T | 22,770 T | loses |
| 12-bit norm word, about 150 sites | 8,812 T | 12,600 T | loses |
| 10 scan ladder wires, 4,026 cells | 7,343 T | 116,754 T | loses |

Site counts are my estimates from the ledgers. **Savings from dirty borrowing: zero qubits and zero T.**

**The scan** (**V**, [s5_scan.py](scripts_fable/s5_scan.py)).

- The mask gauge is exactly 70 positions. A syndrome-linear phase zeroes the mask on any 70 positions and preserves the phase (checked on 400 random weight-35 errors). The gauge space is 840 bits, so 70 is the maximum.
- Zero tests cannot share work. The values at any 36 positions are jointly unconstrained (40 of 40 random Vandermonde systems invertible). An isolated 12-bit zero test costs 11 ANDs.
- My port of #47's parity-check planner reproduces its 255 checks at 14 lanes. There are 3,395 relations in total, but a lane yields 15 to 31 checks and costs 734 T as a qubit. Lanes pay only on scratch that other stages already force.
- Additive FFT or subspace evaluation changes CX counts only. Evaluation at fixed points is linear, so it costs zero Toffoli in any order.
- Classical folding of the masks skips only all-zero masks: 0.98 expected cells, 10.8 T. #47 gets 37.2 T with its label gauge.

The scan floor in this architecture is 11 × 4,026 minus the checks, which is the 44,031 that #47 has.

## 5. Round 1 blueprint and scaling limits

**The cost law.** Score = R₀ · Q² · (2L + E + S), with R₀ = 1.19126.

| Term | #47 | Floor argument | Status |
|---|---:|---|---|
| Q | 889 | Law A gives 888–889 | at floor |
| L, product work each way | 97,672 | 3.5–4.1 T per bit; no lower rank found | on a plateau |
| E, scaling service | 88,279 | #47's own block bound is 206 against 321 for a closing | only budget with a proven gap |
| S, scan | 44,031 | 11 per independent zero test | at floor |

**What each target needs** (**V** arithmetic).

| Target | At Q = 889 | As share of service | As uniform cut in product kernels | At Q = 877 | At Q = 865 |
|---|---:|---:|---:|---:|---:|
| 304.332B | −3,329 T | 3.8% | 1.4% | +5,577 | +14,857 |
| 300B | −7,930 T | 9.0% | 3.3% | +849 | +9,997 |
| 290B | −18,552 T | 21.0% | 7.8% | −10,065 | −1,222 |
| 280B | −29,174 T | 33.0% | 12.2% | −20,979 | −12,441 |
| 270B | −39,795 T | 45.1% | 16.7% | −31,893 | −23,660 |

**Projected end-to-end scores.** Only the first row is measured.

| Scenario | T/shot | Q | Score | Basis |
|---|---:|---:|---:|---|
| #47 as released | 326,578 | 889 | 307.466B | official 3-draw mean |
| Council #3 consensus patches | 325,977 | 889 | 306.90B | Q; unbuilt |
| All 33 closings at the 206 block bound (321 today on the same value path) | about 322,780 | 889 | about 303.9B | P; bound not known to be achievable |
| Every scaling service at 0.64× (the same ratio everywhere) | about 294,800 | 889 | about 277.5B | P; a ceiling, not an expectation |
| Product kernels 42→39, 99→92, 166→154, 186→172 | about 309,480 | 889 | about 291.4B | P; no such kernel is known |

The fourth row is the important limit. Even if every division service met a lower bound that is not known to be attainable, the family stops near 277B. So 270B needs cheaper products as well.

**What I recommend for Round 2.**

1. **Stop spending on width, alternative decoders and scan variants.** Laws A and B and section 4 close them. The single exception is 889 → 888, worth 0.69B if it is free.
2. **Put the service budget on one ledger.** List the word-scalings (roughly 150 per direction by my count) with their reciprocal services, and mark which events pay twice. #47 has 185 narrow and 6 wide reciprocal sites in all (**L**), so service averages about 460 T per reciprocal, most of it in the products around the reciprocal. The target is any event where one live reciprocal can serve both the value and the erasure.
3. **Test whether Toffoli count can beat bilinear rank.** A non-bilinear circuit can in principle use as few as half the rank. One Toffoli off the 42-gate product is worth 2,935 to 3,373 T. An exhaustive search on GF(8), GF(16) and GF(64) multiplication is cheap and decides whether the plateau is real.
4. **Price every guard with the table in section 1.** A guard is worth 1,500 T per expected failure per draw that it removes, and no more.

**Acceptance test for any proposal in this council.** State the pivot field and the number of unguarded reciprocals; the atomic scratch word; the number of scaling events and which side divides; the product work in bit-levels with kernel density; and the peak of every stage. A proposal that cannot fill in those five lines cannot be priced.

## 6. Limits of this analysis

- The laws cover in-place decoders that reach (Λ, N) through normalised intermediate words. They are structural arguments with checked identities and checked prices, not circuit lower bounds.
- Law A concerns reciprocals of generic 12-bit quantities. It does not forbid 12-bit quantities that are nonzero by algebra, such as norms, which #47 already uses.
- The product-versus-service split uses the interim build's family ledgers. The release differs by 185 reciprocal gates.
- Site counts in the dirty-borrowing table and all rows tagged **P** are estimates from measured kernel prices.
- The pivot simulation uses weight-35 errors and simple nodes. #47 uses 17 confluent nodes; the failure arithmetic is the same, the product counts differ.
- #47's zero failures in 512,000 shots do not establish a zero population rate. The parent build was predicted at 0.35 failures per draw (**Q**), which would be worth about 510 T.

## 7. Reproduction

All scripts are CPU only, single thread, with no circuit files, no WSL and no GPU. Each prints its peak working set and exits non-zero above 200 MB.

~~~powershell
cd D:\tri-model-blitz\00-alphaevolve-arena\council_dqi_v2\scripts_fable
python -I -B s1_objective.py
python -I -B s2_ledger47.py
python -I -B s3_pivot_field.py 2500 6000 20261227
python -I -B s4_converter.py 60 7
python -I -B s5_scan.py
python -I -B s6_width_pebbling.py
~~~

| Script | Peak RSS | Wall time |
|---|---:|---:|
| s1_objective.py | 27.3 MiB | 1.1 s |
| s2_ledger47.py | 18.5 MiB | 0.2 s |
| s3_pivot_field.py | 16.7 MiB | 319 s |
| s4_converter.py | 16.6 MiB | 2.4 s |
| s5_scan.py | 23.9 MiB | 7.5 s |
| s6_width_pebbling.py | 16.3 MiB | 0.1 s |

The full output of the long run is in [receipts_s3_stdout.txt](scripts_fable/receipts_s3_stdout.txt).
