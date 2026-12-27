# Santa 2026 Elf Calculator: information theory of the 118k gap

Research sub-agent report (Fable 5.2), 2026-12-26. Workspace: `sota_strike/research_fable52_santa_math`.
Reference for every comparison: `submission_crosscone_22.csv`, 123,778 instructions, replayed with my own referee and with `elf-calc.exe verify`.

## 0. Verdict

**No strict improvement over 123,778 was found.** Every prototype result below is a tie or a loss against the reference. Zero Kaggle uploads, CPU only.

What the work does establish, each item measured on the real `puzzles.csv`:

1. **`independent` targets carry no hidden structure.** 6,809 targets contain 220 primes; a uniform draw predicts 220.2. Residues modulo the starting values are at the null rate (661 hits against 688 expected).
2. **The 48-register cap, not target size, explains the bit-size trend of the frontier.** The ratio ρ = length / LB₄₈ (LB₄₈ is the counting bound with at most 48 live operands) is 1.49 at 20 bits, 1.52 at 30, 1.57 at 40, 1.60 at 50 and 1.59 at 60. Against the uncapped bound the same ratio climbs from 1.49 to 1.76.
3. **The frontier is uniformly tight.** Over the 215 independent puzzles longer than 120 instructions, ρ ranges from 1.519 to 1.634 (median 1.585). There is no slack outlier to harvest.
4. **118,211 corresponds to ρ ≈ 1.45 on random-target material**, which is 8.2 raw bits per instruction. At ρ = 1.45 the independent family alone gives back 3,720 instructions; at ρ = 1.50 (the level the frontier already holds on 20 and 30-bit puzzles) it gives back 2,331.
5. **Per-target search cannot produce that.** An exhaustive tree oracle over the real live window finds a tree of at most 5 instructions for 0.7 to 2.3 % of random 40-bit targets (four windows, two puzzles). The frontier finishes its own remaining targets in 2.4 to 3.8 instructions each because its shared layer is tuned to them. Deeper per-target meet-in-the-middle as a stand-alone method, on any hardware, attacks the wrong term.
6. **Exact division adds nothing on random targets** (2.25 % coverage with division, 2.33 % without, 0 division steps in the trees found at depth 5). **LCM hubs lose**: on the seven flagged multiplicative puzzles the hub route for the largest cluster needs 7 to 11 instructions where the reference spends 4 to 5.
7. **Shared-divisor coincidences exist at the predicted rate and are useless.** On `scored_0098`, 65 mid-size divisors serve two or more targets with cheap remainders; 0 of their 131 forced cofactors is present or one instruction away.
8. **A static or streaming S₁ → S₂ dictionary cannot work.** A two-instruction top `a·b ± c` over one-instruction mids supplies 35.8 bits; a 40-bit target needs 41.15. The predicted hit rate 2^(−5.35) = 2.5 % matches the measured 2.25 %.

The mechanism behind the gap is therefore not a different formula. It is a higher borrowing rate inside the same structure: each target must fill more of its operand slots with values tuned for other targets. Section 8 turns that into an engine design. I could not demonstrate it at prototype scale.

## 1. Model and entropy

A program is a sequence of n instructions on K = 48 registers. Its value graph has one node per new value; node j is `x ∘ y` with x and y among the starts and earlier nodes. Targets are m values that must appear.

For an `independent` puzzle the targets are a uniform m-subset of an interval. I use two entropies:

- tight: H = Σ_{i<m} log₂(span − i) − log₂(m!), with span = T_max − T_min + 1
- raw: m · log₂(value_limit)

The tight figure is conservative (the observed span is smaller than the generator's range). The forensic report's 7.23 "raw" uses a third convention; my raw figures are about 0.3 higher for the same programs.

## 2. Counting bounds

### 2.1 Derivation

Instruction j chooses an operand pair among c_j available values and an operation. For an unordered pair, `a+b`, `|a−b|` and `a·b` are the generic outcomes, so the number of choices is about 1.5·c_j². A program of n instructions therefore describes at most Π 1.5·c_j² target sets, and n must satisfy

Σ_{j=1..n} log₂(1.5·c_j²) ≥ H

- **LB_unb** uses c_j = s + j − 1 (every earlier value available). Counting all four operations for every unordered pair, equal operands included (2·c_j·(c_j + 1) choices), makes it fully rigorous in the incompressibility sense: all but a vanishing fraction of target sets need at least that many instructions. That version gives 25,000 instructions for the 242 puzzles, against 44,010 in the reference (ratio 1.76).
- **LB₄₈** uses c_j = min(s + j − 1, 48). This is a capacity heuristic, not a theorem: it assumes the order in which values die carries no information. A fully rigorous window-aware count must also encode which live value each instruction retires, and that costs more bits than the cap saves. The forensic report's "exact Shannon bound" of 25,590 has the same status.

### 2.2 Measured ratios (independent family, reference programs)

The tables use 242 puzzles: the 241 labelled `independent` plus `scored_0635`, which my range-based classifier also selects.

| Bin | n | avg length | LB_unb | LB₄₈ | length / LB_unb | ρ = length / LB₄₈ | tight bits/op | raw bits/op |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 20-bit | 8 | 39.9 | 26.8 | 26.8 | 1.491 | 1.491 | 5.70 | 7.05 |
| 30-bit | 12 | 59.7 | 39.2 | 39.2 | 1.520 | 1.520 | 6.11 | 7.11 |
| 40-bit, m ≤ 16 | 7 | 79.0 | 49.1 | 49.1 | 1.608 | 1.608 | 5.96 | 6.56 |
| 40-bit, m ≥ 28, below wall | 45 | 156.7 | 95.0 | 99.9 | 1.649 | 1.569 | 6.78 | 7.71 |
| 40-bit, m ≥ 28, at wall | 36 | 161.3 | 97.7 | 103.1 | 1.652 | 1.565 | 6.84 | 7.81 |
| 50-bit | 74 | 203.7 | 118.3 | 127.7 | 1.722 | 1.595 | 6.80 | 7.55 |
| 60-bit | 60 | 241.5 | 137.5 | 151.7 | 1.757 | 1.592 | 6.92 | 7.39 |
| all | 242 | 181.9 | 106.7 | 114.8 | 1.704 | 1.584 | 6.81 | 7.54 |

Two readings follow.

First, the flatness of ρ from 40 to 60 bits is the evidence that LB₄₈ is the right normaliser, heuristic or not. The apparent loss of efficiency on bigger puzzles is the register cap.

Second, 40-bit puzzles at the wall and below it have the same ρ (1.565 and 1.569). Being pinned at 48 live values is not associated with a worse ρ, which suggests that scheduling quality at the wall is not where the loss is. The sibling register-aware run points the same way: it lowered the peak on 234 programs and gained no instruction from it.

### 2.3 What 118,211 means

| Bin | reference ops | length at ρ = 1.50 | saved | length at ρ = 1.45 | saved | raw bits/op at 1.45 |
|---|---:|---:|---:|---:|---:|---:|
| 40-bit, m ≥ 28 | 12,859 | 151.9 | 552 | 146.9 | 962 | 8.38 |
| 50-bit | 15,072 | 191.6 | 897 | 185.2 | 1,370 | 8.31 |
| 60-bit | 14,491 | 227.6 | 838 | 220.0 | 1,293 | 8.12 |
| all independent | 44,010 | 172.2 | 2,331 | 166.5 | 3,720 | 8.23 |

The gap from the reference to Kaggle #1 is 5,567 instructions (4.50 %). Applying the 8.5 % that ρ = 1.45 gives on independent to the 12,839 HIGH-only random-target instructions of `mixed` adds about 1,090, for 4,810 in total. The remaining 750 is 1.1 % of the structured material. This agrees with the forensic report's budget and replaces its bits-per-op target with a size-independent one: **ρ ≈ 1.45**.

Whether ρ = 1.45 is near a hard floor is unknown. The frontier holds 1.49 to 1.52 on the 20 small puzzles, and my annealer could not improve any of them (Section 7.2). A structural first-moment bound that charges every target a two-instruction top gives ρ ≈ 1.09 to 1.13, far below anything demonstrated, so it does not constrain the answer.

## 3. Trees against graphs: the sharing dividend

### 3.1 Leaf-entropy estimate for private trees

A value built by d private instructions over a pool of K live values is an expression tree with d + 1 leaves. For generic leaf assignments the number of distinct expressions is C_d · 3^d · K^(d+1) / 2^d (C_d is the Catalan number), so the bits a private tree can address are at most

(d + 1)·log₂K + d·log₂3 + log₂C_d − d

| d | bound at K = 48 | bits per instruction |
|---:|---:|---:|
| 3 | 26.4 | 8.81 |
| 5 | 41.8 | 8.37 |
| 7 | 57.5 | 8.22 |
| 9 | 73.4 | 8.15 |

The slope is log₂K + log₂3 + 1 = 8.17 bits per instruction, against log₂(1.5·K²) = 11.75 for an instruction whose two operands are both free. A chain instruction has one operand forced, and that is the whole difference.

### 3.2 Measured: the exact oracle on real frontier windows

`wm3.exe capacity` builds the exact sets of one- and two-instruction values over a live window and decides, exhaustively over all tree shapes, whether a value has a tree of at most 5 new instructions. Beyond 5 it searches the shape `a·b ± c` with exact sub-trees, which gives an upper bound.

Window of `scored_0098` (40-bit, 172 instructions, at the wall), 48 live values: |V₁| = 3,159 and |V₂| = 239,076, against the generic counts 3,528 and about 455,000.

| Window | value_limit bits | live | random targets: private cost | real remaining targets: private cost | frontier instructions left per remaining target |
|---|---:|---:|---|---|---:|
| `scored_0098` at 30 % | 41.3 | 47 | ≤ 5 for 3 / 300 (1.0 %) | 24 of 32 above 5 | 3.78 |
| `scored_0098` at 50 % | 41.3 | 48 | ≤ 5 for 9 / 400 (2.25 %) | 20 of 25 above 5 | 3.44 |
| `scored_0098` at 70 % | 41.3 | 46 | ≤ 5 for 2 / 300 (0.67 %) | mean 2.95, 1 of 22 above 5 | 2.36 |
| `scored_0481` at 50 % | 39.9 | 44 | ≤ 5 for 7 / 300 (2.33 %) | 19 of 23 above 5 | 3.74 |
| `scored_1000` at 50 % | 51.8 | 48 | mean 8.57 (cost 7: 1, 8: 24, 9: 35 of 60) | mean 7.09 | 4.95 |
| `scored_1000` at 80 % | 51.8 | 44 | cost 8: 6, 9: 36, above 9: 18 of 60 | mean 4.46 | 3.38 |
| `scored_0183` at 50 % | 59.8 | 48 | cost 10: 11, above 10: 1 of 12 | 15 reached (mean 8.3), 7 of 22 above 10 | 6.00 |
| `scored_0183` at 80 % | 59.8 | 47 | above 10 for 12 of 12 | 12 reached (mean 3.7), 3 of 15 above 10 | 3.53 |
| `scored_0493` (mixed) at 50 % | 59.6 | 47 | above 5 for 200 of 200 | 6 of 21 at 5 or less | 4.95 |
| `scored_0939` (mixed) at 50 % | 59.8 | 46 | above 5 for 200 of 200 | 2 of 17 at 5 or less | 6.06 |

Costs of 5 or less are exhaustive; costs above 5 are upper bounds from the structured search. The 60-bit rows have only 12 random samples each, and the two mixed rows were run to depth 5 only (the deeper search did not finish in 12 minutes on a mixed window).

No random 40-bit target had a tree of 4 or fewer in 1,300 samples. A coverage of 2.25 % of a 2^41.15 range is 2^35.7 distinct in-range values, 6.1 bits below the leaf estimate. Wrong magnitudes, overflow and collisions cost that much, so the effective private-tree rate is 7.1 bits per instruction.

The windows are tuned to their own targets, and more so as the program advances. At 70 % of `scored_0098`, 21 of the 22 remaining real targets have a tree of at most 5, while 99.3 % of random targets do not. At 80 % of `scored_1000` the real targets cost 4.46 on average and random ones more than 9. At 80 % of `scored_0183` twelve of the fifteen real targets cost 3.7 on average and no random target was reached within 10.

Even so, the frontier beats its own windows. At 50 % of `scored_1000` the 22 remaining targets would cost 156 instructions as private trees; the frontier finishes them in 109. At 50 % of `scored_0183` the private cost is about 9 per target (counting the seven unreached targets as 11) and the frontier spends 6.00.

**Conclusion.** Private trees over a real window cost about 6 instructions at 40 bits, 8.6 at 50 and about 10 at 60. The frontier pays 5.33, 6.76 and 8.09 for everything, dictionary included. The difference is sharing, and no depth of per-target search recovers it.

## 4. Multi-tier dictionaries

### 4.1 Per-equation solvability

The brief's design is a top `T = s_a·s_b ± s_c` over a mid tier S₂ built from a small tier S₁. Each operand slot of a target equation is filled by one of:

| slot content | cost | bits (measured at K = 48) |
|---|---:|---:|
| a live value | 0 | 5.58 |
| a one-instruction value | 1 | 11.6 |
| a two-instruction value | 2 | 17.9 |

The equation closes with probability about 2^(Σ slot bits + 1 − B), where B = log₂(0.9·L).

| target | cheapest closing slots | cost | predicted hit rate at one instruction less | measured |
|---|---|---:|---:|---:|
| 40-bit (B = 41.15) | 2, 1, 1 | 6 | (1,1,1): 2^(−5.35) = 2.5 % at cost 5 | 2.25 % |
| 50-bit (B = 51.65) | 2, 2, 2 | 8 | (2,2,1): 2^(−3.3) = 10 % at cost 7 | 1.7 % |
| 60-bit (B = 59.65) | 3, 2, 2 | 9 | (2,2,2): 2^(−5) = 3 % at cost 8 | 0 of 12 at cost ≤ 9, 11 of 12 at cost 10 |

The 40-bit prediction is accurate. At 50 bits it is optimistic by a factor of six and at 60 bits by a full instruction, because not every one- or two-instruction value has a usable magnitude and because the search above 5 is not exhaustive.

A static S₂ of k₂ values covers k₂³ targets: for k₂ = 24 at 40 bits that is 2^(−27.4) of the range. So S₂ must be tuned to the targets, and a tuned one-instruction mid supplies only 11.6 bits. Three of them supply 35.8 bits: 5.3 short at 40 bits, 15.9 short on the 50-bit test puzzle and 23.8 short at 60. **A two-tier scheme with one-instruction mids is information-starved at every size in the brief.**

### 4.2 What the frontier actually does

Decomposition of the reference per target (independent family):

| Bin | total | private | shared, read directly by a target (R) | shared, auxiliary | instructions before the first target |
|---|---:|---:|---:|---:|---:|
| 20-bit | 2.98 | 1.25 | 1.15 | 0.58 | 13.5 |
| 30-bit | 4.39 | 1.74 | 1.62 | 1.03 | 13.9 |
| 40-bit | 5.33 | 2.08 | 1.92 | 1.33 | 31.5 |
| 50-bit | 6.76 | 2.98 | 2.40 | 1.38 | 41.2 |
| 60-bit | 8.09 | 3.61 | 2.73 | 1.74 | 51.5 |

A 40-bit puzzle carries about 55 R-values. A crude first-moment count for a single batch (k₁ = 24 small values, mids one instruction from the pool) gives 54; I treat the agreement as suggestive only.

Live registers by tier while at least 44 are live (tiers split at B/3 and 2B/3):

| Bin | small | mid | high | share of steps with ≥ 44 live |
|---|---:|---:|---:|---:|
| 40-bit | 11.3 | 21.1 | 13.5 | 17 % |
| 50-bit | 18.1 | 21.2 | 7.0 | 46 % |
| 60-bit | 22.8 | 17.4 | 6.1 | 59 % |

At 60 bits half of the registers hold small values and only 17 hold mids. The share of instructions with a forced operand rises from 15 % at 20 bits to 43 % at 60, and values used twice or more fall from 54 % to 45 %. That is the cap at work: three tiers must share 48 registers, the mid tier is squeezed, and targets fall back on private chains.

### 4.3 Borrowing, measured

For every target I took the leaves of its private cone and counted how many targets read each shared value directly (`borrow_stats.py`).

| Bin | operand slots per target | shared values read per target | distinct shared values per target | borrowed reads per target | targets reading each shared value |
|---|---:|---:|---:|---:|---:|
| 20-bit | 2.24 | 2.05 | 1.36 | 0.69 | 1.51 |
| 30-bit | 2.74 | 2.52 | 1.77 | 0.75 | 1.43 |
| 40-bit | 3.08 | 2.99 | 2.09 | 0.91 | 1.43 |
| 50-bit | 3.98 | 3.87 | 2.53 | 1.34 | 1.53 |
| 60-bit | 4.61 | 4.47 | 2.86 | 1.61 | 1.56 |

Between 53 and 63 % of the shared values a target reads are read by that target alone, 31 to 39 % by two targets and under 8 % by three or more. The reading rate of 1.4 to 1.6 targets per shared value is the same at every size. (This table counts targets used as operands among the shared values, so its 40-bit figure of 2.09 is slightly above the 1.92 of Section 4.2.)

Sharing runs through the additive slot (`role_stats.py`, 40 to 60-bit puzzles). Of 24,367 reads of a shared value by a target cone, 68 % are operands of an addition or subtraction and 32 % are factors. Among the 5,879 values read by exactly two targets, 53 % are additive in both, 35 % additive in one and a factor in the other, and 11 % factors in both. Two targets sharing a factor is the rarest pattern in the frontier, which is consistent with the shared-divisor result of Section 5.2.

**Ownership accounting (an interpretive fit, not a derivation).** At 40 bits a target reads 2.99 shared values; 2.09 are counted for it and 0.91 are reads of a value counted for another target, worth log₂48 = 5.58 bits of choice each. Solving

41.15 = 2.09·t + 0.91·5.58 + 1

gives t = 16.8 bits per owned value. The shared layer costs 3.25 instructions per target, 1.56 per owned value, so it runs at 10.8 bits per instruction: 92 % of the 11.75 ceiling. The shared layer is not where the loss is.

The lever is the reading rate. Holding the slots, the private cost (2.08) and the 10.8 bits per shared instruction fixed:

| targets reading each shared value | instructions per 40-bit target | change |
|---:|---:|---:|
| 1.43 (reference) | 5.33 | 0 |
| 1.8 | 5.11 | −4.1 % |
| 2.0 | 5.03 | −5.6 % |
| 2.25 | 4.94 | −7.3 % (ρ = 1.45 is −7.5 % at 40 bits) |
| 3.0 | 4.77 | −10.5 % |

On this model the top teams' level is a shared layer in which each value is read by about 2.2 targets instead of 1.4. I did not fit the 50 and 60-bit bins.

## 5. Inverse birthday and joint covering

### 5.1 Hit rates from a real window (40-bit, K = 48)

| representation | measured rate |
|---|---:|
| one instruction (T in V₁) | about 2^(−32) |
| two instructions (T in V₂) | about 2^(−25) (69,000 two-instruction values in the top decade) |
| five instructions, all shapes | 2^(−5.5) |

### 5.2 Shared divisors

If a divides both T_i ∓ c_i and T_j ∓ c_j for cheap shifts c, then a is a mid shared by two targets with cheap remainders. With 2·|C| signed shifts, a divisor a serves a given target with probability about 2|C| / a. The predicted column below sums, over every a in the range, the probability that at least r of the m targets are served. For r ≥ 2 that is roughly C(m, r)·(2|C|)^r / ((r − 1)·G^(r−1)) for divisors above G.

Census on `scored_0098` (m = 32, 44 cheap shifts, divisors between 2^15 and 2^22, 2,816 numbers factored):

| divisors serving at least | observed | predicted |
|---|---:|---:|
| 1 target | 12,969 | 13,553 |
| 2 targets | 65 | 113 |
| 3 targets | 1 | 1.5 |

The coincidences are there. Their value is nil: of the 131 forced cofactors b = (T ∓ c) / a, none is in the reference's 174 values and none is among its 33,368 one-instruction values. None of the 65 divisors is in the reference, and one is a single instruction away. The cofactor is a forced number of about B/2 bits; the coincidence moves the cost from the remainder to the cofactor.

### 5.3 Why the tops are rigid

Over the full value set of a 40-bit program (about 170 values, 43,000 one-instruction values) the expected number of alternative private trees for a target is about 0.02 at cost 4 and about 5 at cost 5. Targets with a two-instruction cone therefore have no alternative within two extra instructions. This is an estimate from the counting model, not a census. It is consistent with the public result that the frontier is optimal against every one-new-value neighbourhood, and it says where flexibility remains: in the shared layer, where a change moves several values at once.

## 6. Exact division and LCM hubs

**Random targets.** Removing division from the oracle changes coverage at depth 5 from 9/400 to 7/300, inside sampling noise, and no tree found at depth 5 used a division. In the deeper structured trees at 50 bits, 2.7 % of steps are divisions. The reference uses division for 1.6 to 2.2 % of instructions on `independent`, mostly to make 1 or 2.

Multiples do not help either: dT must stay below value_limit, and the median value_limit / T_max is 2.15.

**LCM hubs.** A hub P = lcm of k targets gives each target as P / q_i, which costs one instruction for P at best, one division per target, and the cofactor q_i.

| Puzzle | cluster | reference private ops for the cluster | hub route, optimistic | cofactors present in reference |
|---|---:|---:|---:|---:|
| `scored_0532` | 5 | 5 | 11 | 0 |
| `scored_0951` | 4 | 4 | 9 | 0 |
| `scored_0913` | 4 | 4 | 9 | 0 |
| `scored_0831` | 4 | 4 | 9 | 0 |
| `scored_0522` | 4 | 5 | 9 | 0 |
| `scored_0500` | 4 | 5 | 9 | 0 |
| `scored_0472` | 4 | 5 | 7 | 2 |

The clusters exist because the targets share large latent factors, and the reference already reaches each of them in about one private instruction from those factors. The hubs are missing from the frontier because they cost more.

## 7. Prototype experiments on real puzzles

Code: `wm.cpp` (built as `wm3.exe`), drivers `run_wm.py`, `run_anneal.py`, `cap_window.py`. Every program below was replayed by `elflib.replay`.

### 7.1 Forward window constructor

`wm3.exe construct` builds a program forward. At each step it computes the exact cheapest tree for every remaining target over the live registers, emits the cheapest, keeps the intermediates in the window and evicts the least used. Every program it emits is register-feasible by construction.

| Puzzle | family | constructed | reference | difference |
|---|---|---:|---:|---:|
| `scored_0701` | independent 20-bit | 32 | 26 | +23 % |
| `scored_0914` | independent 20-bit | 43 | 35 | +23 % |
| `scored_0773` | independent 30-bit | 47 | 38 | +24 % |
| `scored_0532` | multiplicative | 96 | 72 | +33 % |
| `scored_0951` | multiplicative | 99 | 81 | +22 % |
| `scored_0098` | independent 40-bit | failed: no target solvable from the 3 starting values | 172 | n/a |
| `scored_0006` | shared | did not finish in 9 minutes | 107 | n/a |

This is the expected result of Section 3: a per-target oracle without joint design lands 22 to 33 % above the frontier where it completes, and it cannot bootstrap a 40-bit puzzle at all.

### 7.2 Shared-set annealing with exact private completion

`wm3.exe anneal` anneals only the shared set S. After every move it rebuilds the oracle and completes every target exactly (minimum private tree of at most 4 instructions over starts ∪ S). Cost is |S| plus the private costs.

Started from the reference (initial S = every non-target value of the reference plus the targets it uses as operands), 100 to 200 s per puzzle:

| Puzzles | reference instructions | result |
|---|---:|---|
| the 20 small independent puzzles (20 and 30-bit, 26 to 76 instructions each) | 1,035 | 20 ties, 0 improvements |

Started from an empty set (240 s, cooling cut short by the time limit):

| Puzzle | annealed | reference |
|---|---:|---:|
| `scored_0701` | 29 | 26 |
| `scored_0635` | 36 | 32 |
| `scored_0914` | 43 | 35 |
| `scored_0773` | 69 (never bootstrapped) | 38 |

### 7.3 Summary against the brief's test set

| Puzzle | type | reference | best of mine | status |
|---|---|---:|---:|---|
| `scored_0098` | independent 40-bit, wall | 172 | none (constructor failed to bootstrap) | oracle and shared-divisor census measured |
| `scored_1000` | independent 50-bit, wall | 218 | not attempted | oracle measured |
| `scored_0183` | independent 60-bit, wall | 264 | not attempted | oracle measured |
| `scored_0493` | mixed, wall | 208 | not attempted | oracle measured to depth 5 |
| `scored_0939` | mixed, wall | 205 | not attempted | oracle measured to depth 5 |
| `scored_0532` | multiplicative, LCM hub | 72 | 96 | loss |
| `scored_0951` | multiplicative, LCM hub | 81 | 99 | loss |
| `scored_0006` | shared | 107 | none | constructor did not finish |

I did not run the constructor or the annealer on the 50-bit, 60-bit and mixed puzzles: the oracle is too slow there on CPU (about 14 thread-seconds per random 50-bit target). Those rows are measurements of the reference, not attempts to beat it.

## 8. Blueprint for an engine below 118,211

The measurements point at one quantity, the borrowing rate, and at the register cap as the binding resource. The design follows from that. None of it is validated end to end.

1. **Objective.** Keep the value-set formulation the public engines use. Report progress as ρ per puzzle, and stop spending on a puzzle when ρ reaches 1.45. Because ρ varies by only ±4 % across large puzzles, there is no outlier to pick: allocate compute in proportion to LB₄₈. `priority_independent.csv` ranks the 242 independent puzzles by expected saving at ρ = 1.50 and 1.45. Use the 20 small independent puzzles as a calibration set: an engine that cannot push them below ρ = 1.49 has not found a better search, only more compute.
2. **Move evaluation by exact global consequence.** For a candidate shared value w, compute the exact change in every target's private cost, not a sampled rebuild. The annealer in `wm.cpp` does this at 5 to 10 ms per move for pools up to 40 values. It needs an incremental table (adding w touches about 13·K² entries) and a GPU pass over all one-instruction candidates (about 43,000 per large puzzle) to become a best-move scan instead of a random walk.
3. **Moves that raise borrowing.** The useful move is not "add a helper". It is "replace an owned value of target i by a value already tuned for target j", which needs a pair of values changed together. Enumerate, for each target, the trees at private cost + 1 and + 2 that use only existing shared leaves, and select jointly. Section 5.3 estimates about 5 such trees per target at cost 5 on a 40-bit puzzle, so the enumeration needs depth 5 over 170 values: about 4·10¹⁰ probes per target, a GPU job.
4. **Tier-aware register policy.** At 60 bits the mid tier holds 17 registers. Schedule in phases that evict small values once a batch of mids is built and recompute them (one instruction each) for the next batch. Whether the recomputation pays is untested; the public rematerialisation result (length + 1, wall unchanged) was measured on programs already fitted to 48 registers, which is a different question.
5. **Lineage portfolio.** The frontier's tops are rigid and its shared layer is 92 % efficient, so local edits are exhausted, which matches the public dead-end atlas. New lineages should be drawn by resampling the small tier and the multiplicative anchors (about 10 products per 40-bit puzzle) and rebuilding above them, with early stopping on ρ.
6. **Do not build**: deeper per-target meet-in-the-middle, division or LCM-hub constructors, shared-divisor constructors, static tiered dictionaries. Sections 3 to 6 measure each of them at zero or negative.

## 9. Limits of this report

- LB₄₈ is a heuristic normaliser. The claim that ρ is size-independent is empirical.
- The 118,211 decomposition assumes the top teams' gain sits on random-target material. I have no data on their per-puzzle lengths.
- The ownership model is a one-equation fit at 40 bits.
- Costs above 5 instructions come from a structured search and are upper bounds.
- The alternative-tree counts in Section 5.3 are model estimates.
- My annealer is slow (about 100 moves per second on 20-bit puzzles) and was run for 100 to 240 seconds per puzzle. Its failure to improve small puzzles is weak evidence that they are optimal.
- **Memory.** Through a process-cleanup mistake, seven annealer processes ran together for about two minutes and used 937 MB, above the 500 MB limit. After the fix the engine uses 36 to 70 MB per process.
- **Interrupted runs.** At 18:08 another lane's `taskkill /IM python.exe` stopped my Python drivers in the middle of an annealing batch and a capacity run. The interrupted jobs were rerun to completion; results that had already finished were kept.
- The forward constructor's eviction rule and the annealer's schedule were not tuned.

## 10. Files and reproduction

| File | Content |
|---|---|
| `wm.cpp`, `wm3.exe` | exact window oracle, forward constructor, shared-set annealer |
| `elflib.py` | loader, referee, value graph, liveness |
| `bounds.py`, `theory_tables.py` | counting bounds, ρ tables, `priority_independent.csv` |
| `anatomy_all.py`, `web_stats.py`, `tier_live.py`, `borrow_stats.py`, `role_stats.py` | structure of the reference |
| `cap_window.py` | oracle measurements on reference windows |
| `gcd_collide.py`, `lcm_hub.py`, `nulltests.py` | shared-divisor census, hub economics, uniformity tests |
| `run_wm.py`, `run_anneal.py`, `batch_anneal.py` | prototype drivers |
| `official_check.py`, `official_check.json` | prototype programs substituted into the reference and passed through `elf-calc.exe verify` (123,847, all valid) |
| `make_results.py`, `RESULTS.json` | all numbers in this report |
| `priority_independent.csv` | the 242 independent puzzles ranked by expected saving at ρ = 1.50 and 1.45 |

```
g++ -O2 -std=c++17 -march=native -o wm3.exe wm.cpp -lpthread
python analyze_ref.py && python bounds.py && python theory_tables.py      # bounds and rho
python anatomy_all.py && python web_stats.py && python tier_live.py && python borrow_stats.py && python role_stats.py
python cap_window.py scored_0098 0.5 400 5 4          # exact oracle on a reference window (id, position, samples, depth, threads)
python cap_window.py scored_1000 0.5 60 5 4 9         # same, with the structured search up to cost 9
python cap_window.py scored_0098 0.5 300 5 4 0 1      # division disabled
python gcd_collide.py scored_0098 && python lcm_hub.py
python run_wm.py scored_0532 threads=4                # forward constructor
python run_anneal.py scored_0701 iters=9000 Dex=4 tlimit=150 T0=0.5 T1=0.08   # annealer from the reference (ref=0 for an empty start)
python official_check.py && python make_results.py
```
