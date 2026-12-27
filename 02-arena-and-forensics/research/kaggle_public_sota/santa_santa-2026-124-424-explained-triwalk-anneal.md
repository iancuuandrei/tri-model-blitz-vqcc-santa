# Santa 2026 | 124,317 Explained | Triwalk Anneal

> **Score 124,317** (lower is better), the best public score at the time of writing (18 Dec 2026, 00:41 CET).
> This notebook is a **described fork** of [Santa 2026 | Deep Rebuild Annealing | LB 124,317](https://www.kaggle.com/code/goodpjw2008/santa-2026-deep-rebuild-annealing-lb-124-423) by **goodpjw2008**.
> All programs, the referee, the merge logic and the `triwalk` engine are theirs (and, through them, of everyone listed in the credits at the end).
> **Please upvote the original notebook first.**

## What this notebook adds

* A plain-language walk-through of the problem and of every code cell.
* No charts: the code that runs is only the code that produces and checks `submission.csv`.
* A small, switchable **experiment cell** (section 5) that runs the public `triwalk` annealer on the longest programs.
  Each new version of this notebook changes one thing there, and the table below reports the honest result.

## The problem in one paragraph

For each of 1,000 puzzles you get a few small **starting values** in registers and a list of large **targets**.
You write a program of instructions `[op, i, j, d]`: compute `R[i] op R[j]` with `op` in `+ - * /` and store it in register `d`.
Every intermediate value must be a positive integer not above the puzzle's `value_limit`, division must be exact,
there are only **48 registers**, and every target must appear at least once. **Score = total number of instructions over all 1,000 programs.**
It is a shortest *addition-multiplication chain* problem with a memory limit, so the work is (a) finding short value sets that reach all targets and
(b) scheduling them so that no more than 48 values must be alive at once.

## Versions

| Version | Change | Public LB |
|---|---|---|
| V1-V2 | described fork of goodpjw2008 (their v237 programs + live merge of the attached sources, experiment cell off) | 124,427 |
| V3 | E1: triwalk (25 Nov public build) annealing on the 48 longest programs, 1,200 s each on 4 CPU cores | running, result in the next version |
| V4 | attached sources refreshed to the new public top (goodpjw2008 v238, ozertuu v71), experiment cell off | 124,426 |
| V5-V7 | E2-E4: triwalk on other length ranks / seeds (see section 5) | running, results in a later version |
| V19 | ported public top 124,317 (ozertuu Open Frontier, new source version), experiment off |
| V21 | port public top 124,317 (ozertuu Open Frontier + goodpjw2008 Deep Rebuild), experiment off | ported |
| V22 | E8: triwalk longest 48 programs, 300 s each, seed 1002 (experiment) | running |
| V23 | E9: triwalk longest 48 programs, 300 s each, seed 1003 (experiment) | running |
| V24 | port public top 124,317 (goodpjw2008 Deep Rebuild update), experiment off | ported |
| V25 |  E11: triwalk longest 48 programs, 300 s each, seed 1005 (experiment) | 124,317 (ties top) |
| V26 |  E12: 300s x48 longest, seed 1006 | 124,322 (ties top, no gain) |
| V27 |  port of public top 124,317 (goodpjw2008 Deep Rebuild, ozertuu Open Frontier), no experiment | 124,321 (ties top) |
| V28 |  port of public top 124,317 (goodpjw2008 Deep Rebuild; Open Frontier 124,319), no experiment | 124,318 (ties top) |
| V29 | port of public top 124,317 (Deep Rebuild, Open Frontier 124,317), no experiment | running |
| V16 | ported public top 124,325 (goodpjw2008 Deep Rebuild, new source version), experiment off |
| V12 | sources refreshed to the new public tops (ozertuu Open Frontier and goodpjw2008 Deep Rebuild Annealing, both LB 124,317); assert and print use 124,331 |
| V11 | attached sources refreshed to the new public tops (ozertuu Open Frontier v74 and goodpjw2008 Deep Rebuild Annealing, both LB 124,317), experiment cell off | 124,423 |
| V8 | attached sources refreshed to the new public tops (ozertuu Open Frontier v72 = 124,425, goodpjw2008 Deep Rebuild Annealing v240 = 124,423), experiment cell off | 124,423 |

## Contents

1. Setup and data loading
2. The exact referee (official rules, re-implemented)
3. Live merge of every attached source
4. How the programs were found (short explanation)
5. Experiment: triwalk annealing on the longest programs
6. Write and verify `submission.csv`
7. Credits

## 1 · Setup

* `puzzles.csv` (competition data): starting values, targets, `value_limit` and register count of each puzzle.
* `our_programs.csv` from the dataset [santa-2026-dag-lns-programs](https://www.kaggle.com/datasets/goodpjw2008/santa-2026-dag-lns-programs): goodpjw2008's programs (= the submission of the original notebook).
* `public_frontier.csv`: the shortest public program per puzzle as it stood when the dataset was built.
* `_PATCH`: programs that changed after the dataset version was uploaded; the original author ships them compressed inside the notebook, we keep that byte for byte.

## 2 · The exact referee

Before any program counts it is **replayed** instruction by instruction, with the same rules as the official metric:
at most 4,096 instructions, register indices 0..47, both sources defined, results in `[1, value_limit]`, exact division, all targets produced.
A self-test on the toy puzzle from the Data page (and on five deliberately illegal programs) runs first.

## 3 · Live merge of every attached source

Every attached CSV with the header `id,program` (the dataset files and the outputs of the attached public notebooks) is replayed,
and for each puzzle the **shortest valid** program is kept. Invalid programs are silently skipped, so a broken source can never break the submission.
The table shows the total of each source that is complete.

## 4 · How these programs were found (short version)

The original author's write-up is in the original notebook; in short:

* **Start**: backward dictionary search (Tony Li, konbu17) gave the first full set of programs; everyone builds on it.
* **triwalk** (goodpjw2008): treat a program as a *set of values*, each held together by one triple `c = a ∘ b`.
  Moves: *swap* a value for another one that serves two triples, *rebuild* a value from nearby values, and simulated annealing that first accepts
  longer programs and then cools into a new, shorter structure. A scheduler then checks that the value set fits into 48 registers.
* **Deep rebuild on GPU** (goodpjw2008, ideas from Nagi and xinzex): pick a large value X and search exhaustively for X = d1 ∘ d2 where d1, d2 are
  one or two steps away from the rest of the set, or Horner chains X = ((s ∘ c) ∘ b) ∘ a. If found, the instructions that existed only to build X disappear.
* **Merging**: public notebooks improve different puzzles, so the per-puzzle minimum over all sources is what moves the leaderboard.

## 5 · Experiment: triwalk annealing on the longest programs

`triwalk.cpp` (the 25 Nov build, from the original dataset) is compiled here and run on the `EXP_TOP` most recently improved programs (where some attached sources are still longer) for about `EXP_SECS` seconds each,
one process per CPU core. Every result is replayed by the referee and is used **only if it is valid and strictly shorter**.
With `EXP_SECS = 0` (V1) nothing runs and the submission equals the original.

## 6 · Write and verify `submission.csv`

For each puzzle we take the shortest of: the original author's programs (`OURS`), the live merge (`BEST`) and any experiment result (`IMPROVED`).
The file is written with a CSV writer (the JSON cells contain quotes), read back, and **every program is replayed again** before we trust the total.

## 7 · Credits

* **goodpjw2008**: [Santa 2026 | Deep Rebuild Annealing | LB 124,323](https://www.kaggle.com/code/goodpjw2008/santa-2026-deep-rebuild-annealing-lb-124-423), the notebook this one forks: programs, referee, merge, `triwalk` engine and its dataset. Please upvote it.
* The original notebook credits, unchanged, are below.

### Credits of the original notebook

| Source | Author | What we used |
|---|---|---|
| [Santa 2026 · 124,430 · Six steps, 48 registers](https://www.kaggle.com/code/minoriendou/santa-2026-124-430-six-steps-48-registers) | Bonoron | programs (its output file); total 124,430 |
| [Santa 2026 · Live Intel & Frontier · LB 124,431](https://www.kaggle.com/code/boruikang/santa-2026-live-intel-frontier-lb-124-431) | Borui | programs (its output file); total 124,431 |
| [Santa 2026 Error-Chunk Merge](https://www.kaggle.com/code/ghazarosbarseghyan91/santa-2026-error-chunk-merge) | Ghazaros Barseghyan | programs (its output file); total 124,431 |
| [Rudolph the Red-Nosed Register Allocator](https://www.kaggle.com/code/alexchilton/rudolph-the-red-nosed-register-allocator) | alex chilton | programs (its output file); total 124,431 |
| [Santa 2026 v124 boruikang fork](https://www.kaggle.com/code/sharad9369/santa-2026-v124-boruikang-fork) | Sharad9369 | programs (its output file); total 124,431 |
| [Santa 2026 Verified Merge](https://www.kaggle.com/code/ghazarosbarseghyan91/santa-2026-verified-merge) | Ghazaros Barseghyan | programs (its output file); total 124,431 |
| [Santa 2026 v123 ghazaroserror fork](https://www.kaggle.com/code/sharad9369/santa-2026-v123-ghazaroserror-fork) | Sharad9369 | programs (its output file); total 124,431 |
| [Santa 2026 v123 omralinov fork](https://www.kaggle.com/code/sharad9369/santa-2026-v123-omralinov-fork) | Sharad9369 | programs (its output file); total 124,431 |
| [Santa 2026 v123 viktor3blue fork](https://www.kaggle.com/code/sharad9369/santa-2026-v123-viktor3blue-fork) | Sharad9369 | programs (its output file); total 124,431 |
| [Santa 2026 v122 kaliden fork](https://www.kaggle.com/code/sharad9369/santa-2026-v122-kaliden-fork) | Sharad9369 | programs (its output file); total 124,431 |
| [Santa 2026 v122 hyperwalk fork](https://www.kaggle.com/code/sharad9369/santa-2026-v122-hyperwalk-fork) | Sharad9369 | programs (its output file); total 124,431 |
| [Santa 2026 v122 ozertuu fork](https://www.kaggle.com/code/sharad9369/santa-2026-v122-ozertuu-fork) | Sharad9369 | programs (its output file); total 124,431 |
| [Arithmetic Recipe Pool and MILP](https://www.kaggle.com/code/wangjakie/santa-2026-arithmetic-recipe-pool-and-milp) | Wang Jakie | **search engine** — its public C++ graph-search strategies, run unchanged at scale (our `*_seeded` variants add a two-line edit) |
| [Public Frontier · seeded / retained graph search](https://www.kaggle.com/code/royalacecat/santa-2026-public-frontier-score-134-459) | E-Max AI (royalacecat) | the near-length seeding idea and the donor-retaining `*_diverse` crossover pool from its public dataset [Retained Graph Search Source](https://www.kaggle.com/datasets/royalacecat/santa-2026-retained-graph-search-source), run unchanged |
| [Joint Recipes for Large Puzzles](https://www.kaggle.com/code/atakanaldemir/santa-2026-joint-recipes-for-large-puzzles) | Atakan Aldemir | **optimizers** — its public multiplier-frontier and interface-closure C++ code, run unchanged (source + NOTICE in our dataset) |
| [Santa is not happy](https://www.kaggle.com/code/prvsiyan/santa-is-not-happy) | prvsiyan | **engine design** — our value-DAG LNS re-implements the structure of its `lns.cpp` |
| [Elf Calculator With Register Reuse](https://www.kaggle.com/code/tonylica/elf-calculator-with-register-reuse) | Tony Li | the backward dictionary search (with konbu17's wider dictionary) that produced the programs everyone builds on |
| [GPU D2 Lateral Rebuild](https://www.kaggle.com/code/nagendraadisesha/santa-2026-gpu-d2-lateral-rebuild-lb-125-190) | Nagi (nagendraadisesha) | **idea** — rebuild a large value on the GPU from two values that are each two instructions away, inside the annealing walk (their engine builds on our public triwalk). Since 5 Dec we run our own CUDA version of this move; their code was read, not run |
| [Cross Cone Cascade](https://www.kaggle.com/code/xinzex/santa-2026-cross-cone-cascade-lb-125-061) | xinzex | **idea** — Horner-type cascades T = r0 ± A×(r1 ± B×C). Since 8 Dec our GPU rebuild also tries every such three-step chain over all pairs of values in the set; their code was read, not run |
| [Santa 2026 Elf Calculator Proved (dataset)](https://www.kaggle.com/datasets/rosswade/santa-2026-elf-calculator-proved) | Ross Wade | **search engines** (CC0) — his slack-annealing C++ engine `sa.cpp` and his GPU exact-repair search, run unchanged from 24 Nov to 5 Dec on our programs with our archive of equal-length alternatives as the variant pool; every result is replayed by our referee |
| [Santa_2026 (GitHub)](https://github.com/Hansen0223/Santa_2026) | Hansen0223 | programs from its public-assisted checkpoint and independent-solver candidate (its README credits the Apache-2.0 upstream work) |

The public programs are themselves merges of earlier work (IceFire credits Tony Li, konbu17, lightningv08, Atakan Aldemir, Aman Atar,
Elias T.-H. Shieh, Ángel Jacinto Sánchez Ruiz, Georgy Mamarin, Bikram Basnet, Hanif Noer Rofiq, Nilanjan Saha and lucifer19).
Please upvote their notebooks too.

## What we added

1. **triwalk** (`triwalk.cpp`, sections 2 and 3), a search engine over value sets with swap, rebuild and annealing moves. The dataset has the build of 25 Nov, 09:54 KST, the one the demo compiles;
   the builds that run on our machine now are faster and tuned, and are not included.
2. **Polishing other lineages** (`lineages.py`, `tri_driver.py`): public and archived programs within 8% of the best length that share less than 70% of their intermediate values with it
   are polished instead of the best program itself. That a different lineage is worth more than polishing one further is the finding of wilan's
   [177-experiment write-up](https://www.kaggle.com/code/wilanw/santa-2026-claude-coding-lb-128524) — thank you.
3. **The measurements in section 4**, from our own run logs.
4. **Fresh-program re-search** (22–25 Nov, `schedule21.sh`): a puzzle whose best program just changed was re-searched next with Atakan Aldemir's optimizers, Wang Jakie's graph search with royalacecat's
   donor-retaining pool and Ross Wade's engine, on many seeds. Today most of our CPU time goes to triwalk annealing.
7. **GPU deep rebuild** (since 5 Dec): on programs of 150+ instructions the GPU now runs triwalk with one more rebuild move: a large value is re-derived from two values that are
   each up to two instructions away from the rest of the set, searched over all such pairs on the GPU and checked exactly on the CPU. The idea is Nagi's
   [GPU D2 Lateral Rebuild](https://www.kaggle.com/code/nagendraadisesha/santa-2026-gpu-d2-lateral-rebuild-lb-125-190) (credited above); the CUDA code is ours and, like the other
   builds after 25 Nov, is not in the dataset. First comparison, 12 programs of 150–260 instructions, 120 s each: one saving with the move (`scored_0850`, 166 → 164), none without it.
   Since 8 Dec the GPU also checks every linear chain X = ((s op c) op b) op a, with a and b from the set and the inner value looked up in the same GPU filter
   (xinzex's Horner-type cascades in [Cross Cone Cascade](https://www.kaggle.com/code/xinzex/santa-2026-cross-cone-cascade-lb-125-061), credited above).
   Side by side on 16 programs of 150–250 instructions, 90 s each, same seeds: rewrites that shortened the program inside the walk went from 334 to 385.
5. **Source-aware merge** (from our second notebook, [Source-Aware Frontier](https://www.kaggle.com/code/goodpjw2008/santa-2026-source-aware-frontier-lb-130-841)): programs that top notebooks keep only in their source or
   attached datasets are parsed as data — nothing is executed — and replayed before they count.
6. Our first notebook, [LNS + CP-SAT Recombine](https://www.kaggle.com/code/goodpjw2008/santa-2026-lns-cp-sat-recombine-lb-132-256), documents our value-DAG LNS engine and CP-SAT recombination.

<details><summary><b>The current top public notebooks: what each one does</b> (click to open)</summary>

Notes are based on each notebook's own text or code; notebooks we have not read are marked. *Total* = the total of its programs as we replayed them at our last refresh.

| # | Notebook | Author | Total | Where its programs live | Method |
|---:|---|---|---:|---|---|
| 1 | [Santa 2026 · 124,430 · Six steps, 48 registers](https://www.kaggle.com/code/minoriendou/santa-2026-124-430-six-steps-48-registers) | Bonoron | 124,430 | output file | *not read by us yet* |
| 2 | [Santa 2026 · Live Intel & Frontier · LB 124,431](https://www.kaggle.com/code/boruikang/santa-2026-live-intel-frontier-lb-124-431) | Borui | 124,431 | output file | *not read by us yet* |
| 3 | [Santa 2026 Error-Chunk Merge](https://www.kaggle.com/code/ghazarosbarseghyan91/santa-2026-error-chunk-merge) | Ghazaros Barseghyan | 124,431 | output file | *not read by us yet* |
| 4 | [Rudolph the Red-Nosed Register Allocator](https://www.kaggle.com/code/alexchilton/rudolph-the-red-nosed-register-allocator) | alex chilton | 124,431 | output file | merge of public datasets and notebook outputs, plus its own backward beam builder and register allocator |
| 5 | [Santa 2026 v124 boruikang fork](https://www.kaggle.com/code/sharad9369/santa-2026-v124-boruikang-fork) | Sharad9369 | 124,431 | output file | *not read by us yet* |
| 6 | [Santa 2026 Verified Merge](https://www.kaggle.com/code/ghazarosbarseghyan91/santa-2026-verified-merge) | Ghazaros Barseghyan | 124,431 | output file | *not read by us yet* |
| 7 | [Santa 2026 v123 ghazaroserror fork](https://www.kaggle.com/code/sharad9369/santa-2026-v123-ghazaroserror-fork) | Sharad9369 | 124,431 | output file | *not read by us yet* |
| 8 | [Santa 2026 v123 omralinov fork](https://www.kaggle.com/code/sharad9369/santa-2026-v123-omralinov-fork) | Sharad9369 | 124,431 | output file | *not read by us yet* |
| 9 | [Santa 2026 v123 viktor3blue fork](https://www.kaggle.com/code/sharad9369/santa-2026-v123-viktor3blue-fork) | Sharad9369 | 124,431 | output file | *not read by us yet* |
| 10 | [Santa 2026 v122 kaliden fork](https://www.kaggle.com/code/sharad9369/santa-2026-v122-kaliden-fork) | Sharad9369 | 124,431 | output file | *not read by us yet* |

</details>

<details><summary><b>Version history of this notebook</b> (click to open)</summary>

| Version | Date (KST) | Our LB | Merged public frontier then | What changed |
|---:|---|---:|---:|---|
| v234 | 2026-12-17 11:04 | **124,430** | 124,430 | Re-merged the public frontier (124,430); added 0 of our shorter programs (−0) |
| v233 | 2026-12-17 02:55 | **124,431** | 124,432 | Re-merged the public frontier (124,432); added 1 of our shorter programs (−1) |
| v232 | 2026-12-17 02:44 | **124,432** | 124,433 | Re-merged the public frontier (124,433); added 1 of our shorter programs (−1) |
| v231 | 2026-12-17 02:34 | **124,433** | 124,434 | Re-merged the public frontier (124,434); added 1 of our shorter programs (−1) |
| v230 | 2026-12-16 23:27 | **124,434** | 124,434 | Re-merged the public frontier (124,434); added 0 of our shorter programs (−0) |
| v229 | 2026-12-16 23:14 | **124,435** | 124,435 | Re-merged the public frontier (124,435); added 0 of our shorter programs (−0) |
| v228 | 2026-12-16 22:02 | **124,436** | 124,437 | Re-merged the public frontier (124,437); added 1 of our shorter programs (−1) |
| v227 | 2026-12-16 16:44 | **124,437** | 124,438 | Re-merged the public frontier (124,438); added 1 of our shorter programs (−1) |
| v226 | 2026-12-16 16:12 | **124,438** | 124,438 | Re-merged the public frontier (124,438); added 0 of our shorter programs (−0) |
| v225 | 2026-12-16 14:45 | **124,444** | 124,445 | Re-merged the public frontier (124,445); added 1 of our shorter programs (−1) |
| v224 | 2026-12-16 13:18 | **124,445** | 124,446 | Re-merged the public frontier (124,446); added 1 of our shorter programs (−1) |
| v223 | 2026-12-16 11:26 | **124,446** | 124,447 | Re-merged the public frontier (124,447); added 1 of our shorter programs (−1) |

</details>

**Notes.** Nothing from other notebooks is executed by our merge; their programs are parsed as data and replayed. Programs, merge pipeline (`publish_cycle.py`, `src_extract.py`),
drivers and engine source (triwalk: the build named above) are in the attached dataset. In this version **0** puzzles are shorter than every public program we could read.

*If this helped you, an upvote here and on the credited notebooks is appreciated.*