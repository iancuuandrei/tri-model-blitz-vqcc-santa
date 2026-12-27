# Santa 2026 · 20 Dead Ends, Measured

**This version: 123,788 instructions.** `submission.csv` is the program file published by [goodpjw2008](https://www.kaggle.com/code/goodpjw2008/santa-2026-gap-guided-gpu-rebuild-lb-123-788), replayed here program by program; the atlas below is our own work.

Three weeks, a laptop running 14 search processes day and night, dozens of Kaggle CPU sessions, and **20 ideas that each saved
zero instructions** against the public frontier. This notebook writes them down with the numbers, so nobody has to spend those
CPU-hours again, and shows what the numbers say about where the remaining instructions are.

| What you get | |
|---|---|
| **`submission.csv`** | the shortest program per puzzle among the attached program files, every one replayed by an exact referee |
| **The atlas** (section 3) | 20 approaches: what we ran, how much, the result, the lesson |
| **The lineage log** (section 4) | 5,692 frontier improvements from 635 snapshots (19 Nov to 11 Dec), each tagged with how many values the new program shares with the program it replaced |
| **An engine** (section 6) | cluster-destroy LNS, the only engine of our own that ever beat the frontier (9 programs), full C++ source, ready to run on the freshest puzzles |

**Three findings** (measured 18 Nov to 11 Dec, when the frontier stood at 124,787; it has moved since)

1. **The frontier is locally optimal far beyond small edits.** Every neighbourhood we could *prove* has no shorter program:
   one new intermediate value, regions of up to 12 values with two levels of new values, hidden "atoms" on 820 puzzles,
   private chains rebuilt with up to five operations. CP-SAT certified 4,299 regions and all 820 atom cases optimal.
2. **Half of all savings came from new lineages.** Improvements whose new program shares less than half of its values with the
   old one are 30 % of the improvements but **51 % of the saved instructions** (4.1 against 1.7 per improvement), and 77 % of
   the improvements worth 5 or more. From 1 to 11 December they almost stopped (12 % of the savings).
3. **Building from scratch is still 3 to 44 % short, and the registers are full.** Our best constructor plus polishing ends
   3 % above the frontier, and most frontier programs with 200 or more instructions hold 48 live values at their busiest
   step even in the best-ordered public version, so most moves on them cannot even be scheduled (section 5 recomputes this).

**How to use:** *Copy & Edit → Run All → submit `submission.csv`*. By default it only merges and verifies (a minute or two);
set `SEARCH_MINUTES = 90` to also run the search of section 6. To refresh the merge, attach newer public notebooks or datasets: every `id,program` CSV under
`/kaggle/input` is picked up and replayed.

## 1 · The rules, as an exact referee

* 48 registers. The starting values sit in registers `0 … k−1`, the others are empty.
* An instruction `["op", i, j, d]` writes `R[i] op R[j]` into `R[d]`, with `op` one of `+ − × ÷`.
* Every result is a positive integer `≤ value_limit`: subtraction must stay positive, division must be exact.
* A target counts as soon as its value appears in **any** register at **any** step.
* **Score = total number of instructions over the 1,000 puzzles; lower is better.**

Nothing below counts unless it replays through this function.

## 2 · The frontier: replay every attached program file, keep the shortest

Every CSV under `/kaggle/input` with `id` and `program` columns is read, every row is replayed, and the shortest valid program
of each puzzle wins. The table shows what each file brings: its total, and on how many puzzles it holds a shortest program
(*co-best*) or the only one (*sole best*).

## 3 · The atlas: 20 ideas that gave zero

Every row was run against the frontier of its day, and every candidate went through scheduling into 48 registers and a full
replay. "0" means no program shorter than the frontier, not "nothing happened". Where a solver *proved* there is no shorter
program, the row says so, because that is the stronger result: no larger budget will help.

**A · Local rewrites of a frontier program**

| # | Idea | What we ran | Result | Lesson |
|---|---|---|---|---|
| 1 | **One new intermediate value** (value-domain e-graph, depth 1: add any `z = x∘y` that gives an existing value a new recipe, extract with exact CP-SAT) | 25 puzzles, up to 4,000 candidate values each; 6 deep runs (120 to 180 s × 4 threads) | 0; current length **proved optimal** on 4 of the 6 deep runs | no rewrite of the form `a·c + b·c → (a+b)·c` is left: a win needs at least two new values at once |
| 2 | **Two levels of new values, globally** | 6 puzzles, 40 to 90 thousand candidate derivations each | 0; CP-SAT bounds 29 to 38 against lengths 73 to 96 | exact search over the whole program stops at depth 1 |
| 3 | **Exact LNS on regions of up to 12 values** (inputs = everything the region does not feed; candidates include two-level new values) | 25 puzzles: 5,884 backward cones and 1,568 "helper + all its consumers" regions | 0; **4,299 regions proved optimal** | the frontier is optimal in every small region |
| 4 | **Hidden atoms** (targets ≈ q·B + e around a shared base B: seed B and the paths q·B ± e, exact CP-SAT) | all 1,000 puzzles: 14,441 atom paths on 820 puzzles | 0; **820 of 820 proved optimal** | frontier programs build one target next to B and reuse it, so B itself is never needed |
| 5 | **Meet-in-the-middle re-synthesis** of private chains (replace a value's private cone with up to 4, then 5 new instructions) | 688 jobs on 20 puzzles; 2,832 chains × 3 operand-pool sizes; 313 cones of 6 or more operations at depth 5 | 0 hits | matches a public GPU run (2,393 chains, 0): private chains are already minimal |
| 6 | **Joint re-synthesis of two outputs** with shared ancestors | 12 pairs | infeasible 12 of 12 | sharing between two outputs opens no shorter region |
| 7 | **Reassociation and factoring** (`a·c + b·c ↔ (a+b)·c`, regrouped sums), equal-length moves allowed | 1,000 puzzles, up to 8 passes | 0 | |
| 8 | **Removing a shared intermediate value** and rewiring all its consumers | 1,000 puzzles | 0 | |
| 9 | **CP-SAT over the computation order** (the program's order fixed, or free), then branching on recipes | 20 puzzles; 44 recipe branches on 4 puzzles | fixed order proved no shorter on 20 of 20; free: 4 proved, 16 unknown at 30 s | the order is not where savings hide |
| 10 | **Rematerialization** (compute a value twice to free a register) | 10 programs at 48 live registers | peak stays 48 (74 to 88 steps at the wall), length +1 | freeing one value does not move the wall |
| 11 | **Exhaustive search where it is possible** (breadth-first over value sets) | the 16 puzzles with `value_limit ≤ 20` | current lengths optimal | no slack in the tiny tier |

**B · Building from scratch** (gap above the frontier program of the same puzzles; the chart below)

| # | Idea | What we ran | Result | Lesson |
|---|---|---|---|---|
| 12 | **Distance-vector constructor** (Boyar–Peralta / Hcub style: add the value with the best weighted benefit for every open target) | 25 puzzles, 8 seeds | +26 % (per-target greedy on the same machinery: +44 %) | choosing helpers jointly beats per-target greedy, but the frontier is far ahead |
| 13 | **Two-step dictionary beam** with look-ahead, beam over targets, top-K, noise (our re-implementation) | 3 puzzles | +17 to 24 % raw | width, beam, noise and palette do not close it |
| 14 | **Construction beam** (backward beam per target with exact checks up to 3 new operations, beam over construction states), then polish, then crossover of 4 lineages | mid-size mixed and multiplicative puzzles; the independent family | raw +10 % (independent +3 to 7 %), +5 % after a 50k-round anneal, +3 % after crossover; about 1.6 CPU-hours per puzzle | the gap is in how targets are assembled from a shared high-value layer, not in finding the right atoms |
| 15 | **Rebuild from scratch around hidden atoms**, then polish | 8 puzzles; 3 puzzles × 10,000 rounds | +40 % → +25 % with atoms; +11 % after 10k rounds | atoms help a constructor, not enough |
| 16 | **Polishing fresh lineages** (anneal a new from-scratch program) | 6 independent puzzles, 20k rounds | 1 of 6 moved, by 1 | a fresh lineage is already a tight local optimum |

**C · Recombination and transfer**

| # | Idea | What we ran | Result | Lesson |
|---|---|---|---|---|
| 17 | **Recombination**: shortest row over 2,244 archived program files; transplanting donor chains (4,419 graphs) with strict and equal-length moves; CP-SAT over donor-recipe banks | 1,000 puzzles | 0 | every donor idea is already in the frontier |
| 18 | **Cross-puzzle transfer** (shared starts, targets, divisors) | 1,000 puzzles | coincidences only | the puzzles are independent |

**D · Search at scale**

| # | Idea | What we ran | Result | Lesson |
|---|---|---|---|---|
| 19 | **Public engines at scale** (graph annealing and incremental search on the freshest 143 puzzles, 4 Kaggle sessions × 11 h × 4 cores) | 1,532 runs | 0 (on a lineage published that day, 23 Nov: about 0.3 wins per worker-hour) | re-searching pays only in the hours after a public jump |
| 20 | **Value-set walk** (our own: swap, grow and rebuild moves on the set of values, register-aware) | 2,146 runs, 61 CPU-hours | 0 | drifts to best + 2 to 8 and rarely comes back; on large programs its schedule sits at 48 registers and rejects thousands of moves |

And one that did work, for four days: **cluster-destroy LNS** (section 6): 9 programs shorter than the frontier of the
moment between 26 and 29 Nov, searching puzzles the frontier had just changed; 0 on converged programs.

## 4 · Why: the frontier moves by new lineages, not by edits

Our frontier watcher merged every new public program file every 20 minutes and kept a snapshot whenever the merged total
dropped: 635 snapshots from 19 Nov to 11 Dec, attached as the dataset
[Santa 2026 Frontier Lineage Log](https://www.kaggle.com/datasets/omralinovtllama/santa-2026-frontier-lineage-log).
For every puzzle whose program changed between two snapshots, `lineage_changes.csv` records the old and new length and the
**value overlap**: the share of the new program's computed values that the old program also computed. An overlap near 1 is an
edit; below 0.5 the new program is a different construction of the same targets, a new lineage.
(The snapshots also hold a few dozen programs of our own; everything else is public.)

**What this says**

* The local rewrites of section 3 (rows 1 to 11) are exactly the moves that produce high-overlap changes, and the frontier is
  certified optimal against them. The big savings came from programs built differently: they put the first target later and
  share more of a middle layer of values between targets.
* From 1 to 11 December (where the log ends) the jumps nearly stopped and the frontier gained a few dozen instructions a day,
  mostly from long value-set anneals: their changes keep most of a program (median overlap printed above) yet replace far more values at
  once than any exact local method can handle, and they are still not new lineages.
* The most promising open direction is therefore the one with the weakest tools: **a constructor that designs the shared
  high-value layer**, good enough that polishing it lands below the frontier (ours stops at +3 %, section 3).

## 5 · The register wall

Many moves die before they are scored: the shorter value graph exists but cannot be scheduled into 48 registers. The peak
below is the largest number of values that must be held at once, computed by backward liveness on the registers as written
(a value is live from the step that writes it to its last read). The peak depends on the order of the instructions, so when
several attached files hold a shortest program of the same puzzle, the table takes the **lowest** peak among them.

A program at the wall has no free register at its busiest step, so any move that adds even one value alive across that step
is unschedulable, however short it is. Below about 150 instructions the wall is far away; above 200 it is the rule. That is
why our value-set walk (row 20) rejects thousands of moves per run on large programs, and why rematerialization (row 10)
cannot help: on the programs we tried, the wall is held for 74 to 88 steps, not one.

## 6 · What did work, for a while: cluster-destroy LNS

One step of the walk:

1. pick a random target and the `k − 1` targets whose cones overlap it most (`k` = 3 to 6);
2. destroy their **exclusive cones**, the values no other target needs;
3. rebuild those `k` targets **jointly** with the construction beam (row 14), every surviving value a free start;
4. accept a shorter rebuild, and an equal-length one with probability 0.3 (a plateau move);
5. schedule into 48 registers (dependency-respecting greedy orders, then annealing of the order) and replay.

Each job walks 30 steps. Between 26 and 29 November it found 9 programs shorter than the frontier of the moment, searching
puzzles the frontier had changed in the previous day or so; on converged programs it found 0 in 425 attempts. With
`SEARCH_MINUTES > 0` it runs on the freshest puzzles: those the frontier changed after our log ended, then those changed
last in the log. It is off by default; our last 90-minute run of it here (11 Dec) made 116 walks and saved 0.

The constructor is ours (C++17, no dependencies). It compiles in a few seconds.

## 7 · `submission.csv`

The merged frontier plus every shorter program the search found, written with a CSV writer (programs are JSON and need
quoting), then read back and replayed once more from the file itself.

## Method notes and credits

* **Numbers in section 3** come from our own run logs between 18 Nov and 11 Dec; each run was measured against the frontier
  of its day. Most tools are our own code; the polishing in rows 14 to 16 and the search in row 19 used public Apache-2.0
  engines, and rows 12 and 15 reuse a public beam core for single-target paths. "Proved optimal" always means optimal
  *within that neighbourhood*, never for the whole puzzle.
* **The lineage log** is the merged per-puzzle best of every public program file our watcher found (public notebooks and
  datasets, polled every 20 minutes), plus a few dozen programs of our own; a snapshot was kept whenever the total dropped.
* **Programs merged here:** the public notebook attached as input (linked at the top). The atlas and the measurements also
  build on [SOTA Portfolio](https://www.kaggle.com/datasets/ozertuu/santa-2026-sota-portfolio-programs) (Ertuğrul Özer),
  Deep Rebuild Annealing ([goodpjw2008](https://www.kaggle.com/goodpjw2008)) and HYPERWALK
  ([Sefa Çiçek](https://www.kaggle.com/sefacicek46)), and through them everyone whose programs they collect. Thank you all.
* **Ideas tested** come from the literature (Boyar–Peralta, Voronenko–Püschel's Hcub, e-graphs, MITM synthesis) and from this
  competition's forum and notebooks: hidden atoms and affine bases (forum), the dictionary solver of Tony Li and its wider
  variants, wilanw's experiment log (GPU re-synthesis, rebuild around seeds), goodpjw2008's notes on fresh programs and the
  register wall, and the value-set walks of goodpjw2008, sefacicek46 and Victor Barbarich.

If this saved you a few CPU-days, an upvote helps others find it. Comments with your own dead ends are very welcome:
the more of them are written down, the less compute the whole field burns.