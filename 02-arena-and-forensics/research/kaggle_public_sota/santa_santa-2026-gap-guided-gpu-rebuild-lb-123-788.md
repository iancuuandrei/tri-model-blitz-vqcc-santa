# Santa 2026 | Gap-Guided GPU Rebuild | LB 123,788

> **123,788 instructions**, all 1,000 programs replayed by the exact referee below.
> Best other public notebook we replayed: **123,788** ([LB 123,788 · Verified Public Merge + What Changed](https://www.kaggle.com/code/siemmebrahtu/lb-123-788-verified-public-merge-what-changed)).
> The public frontier was **132,236** on 22 Nov, 09:00 KST and is **123,788** now, about 808 hours later.

**Why a new notebook.** Our [Deep Rebuild Annealing](https://www.kaggle.com/code/goodpjw2008/santa-2026-deep-rebuild-annealing-lb-124-308) notebook received a gold medal, like
[Triwalk Live Annealing](https://www.kaggle.com/code/goodpjw2008/santa-2026-triwalk-live-annealing-lb-125-012) before it — thank you to everyone who voted. This notebook keeps the same search and pipeline
(exact referee, live triwalk demo, merge of every public source) and adds one ingredient: **other teams' published lengths as a map of where shorter programs exist.**

**The idea.** Two teams publish only the *length* of their program for every puzzle, no programs:
[pawekonrad](https://www.kaggle.com/datasets/pawekonrad/santa-2026-pawekonrad-lengths) (total 124,305) and
[yashashmathur01](https://www.kaggle.com/datasets/yashashmathur01/santa-2026-lengths-124k) (124,319); since 20 Dec also [liuzewen123](https://www.kaggle.com/datasets/liuzewen123/santa-2026-lengths-124053) (124,053), since 22 Dec [englishpatient](https://www.kaggle.com/datasets/englishpatient/santa-2026-per-puzzle-lengths) (124,109) and [mfurkanyumsak](https://www.kaggle.com/datasets/mfurkanyumsak/santa-2026-lengths-124138) (124,138). On 17 Dec the first two were below ours on
**169 puzzles, 275 instructions in total** — a published length is a proof that a shorter program exists. Since 17 Dec 22:20 KST our GPU deep rebuild
draws each of these puzzles 6 more times (15 for programs under 100 instructions) and our CPU annealing fills its queue with them. Since then a GPU run found a
shorter program **1.6×** as often on these puzzles as on the others (the dashboard above); our total per day changed little, because the runs moved
from other puzzles to these. The lengths are read as data; every program in this notebook is a public program or one our own search found.

**The move** (as in Deep Rebuild Annealing). Pick a large value X of a program. If X can be rebuilt from values that are only a step or two away from the *rest* of the value set,
the instructions that existed only to build X can be dropped. We search two shapes exhaustively on the GPU:

| Shape | New values | Idea from |
|---|---|---|
| **(2,2) split**: X = d1 ∘ d2, each of d1, d2 at most two instructions away from the set | up to 4 | Nagi, [GPU D2 Lateral Rebuild](https://www.kaggle.com/code/nagendraadisesha/santa-2026-gpu-d2-lateral-rebuild-lb-125-190) |
| **Horner chain**: X = ((s ∘ c) ∘ b) ∘ a, with a, b in the set and s one instruction away (since 8 Dec) | 3 | xinzex, [Cross Cone Cascade](https://www.kaggle.com/code/xinzex/santa-2026-cross-cone-cascade-lb-125-061) (T = r0 ± A×(r1 ± B×C)) |

∘ is any of + − × ÷. The GPU only proposes candidates through a Bloom filter; the CPU re-derives every new value exactly before the walk uses it, and every
program is replayed by the referee before it counts. Both ideas come from the notebooks named above (their code was read, not run); the CUDA code is ours and,
like every engine build after 25 Nov, is not in the dataset — the dataset keeps the 25 Nov triwalk build that the demo below compiles.

**What you will find here**

| | Section | Why open it |
|---|---|---|
| 📈 | the dashboard above | where published lengths showed a shorter program, how often a run found one there, what we saved per day, and how long each one-instruction lead lasted before another notebook matched it |
| 🔥 | [2 · Live demo](#demo) | compiles triwalk on this machine and anneals four real puzzles for 90 seconds: programs first get *longer*, then collapse into a new structure |
| 🧩 | [3 · How triwalk sees a program](#how) | a program is a *set of values*, held together by sums and products — the picture behind the rebuild move |
| 📊 | [4 · What still saves instructions](#measured) | saved-per-hour for every search pass we ran since 22 Nov |
| 🔍 | [5](#merge) · [6](#where) · [7](#rewrites) | live merge of every attached source, where the top notebooks keep their programs, and real before/after rewrites |
| 🙏 | [Credits](#credits) | everything we reused, and from whom |

**Quick start.** *Copy & Edit → Run All → submit `submission.csv`.* To try the engine on your own program, call `anneal(puzzle_id, program, seconds)` from section 2.

Built on the public work of Nagi, xinzex, Wang Jakie, E-Max AI (royalacecat), Atakan Aldemir, Ross Wade, wilan, prvsiyan, Tony Li, Hansen0223, pawekonrad, yashashmathur01, liuzewen123, englishpatient and mfurkanyumsak (published lengths that show where shorter programs exist) and everyone whose programs the frontier merges.

## 1 · The calculator and an exact referee

48 registers; the starting values sit in registers `0..k-1`. An instruction `["op", i, j, d]` writes `R[i] op R[j]` into `R[d]`,
`op ∈ {+, −, ×, ÷}`. Every result must be a positive integer `≤ value_limit`, division must be exact, and every target must appear
in some register at least once. **Score = total number of instructions over 1,000 puzzles (lower is better).**

<a id="demo"></a>
## 2 · 🔥 Live demo: anneal real puzzles now

The next cell compiles `triwalk.cpp` (C++20, from our dataset) and anneals the **public programs of 22 Nov** of four puzzles, one process each, for 90 s.
The engine is heated so that it accepts longer programs, then cooled. *Light line*: the current state. *Dark line*: the best program that is valid with 48 registers.
We picked these four because the re-structuring shows well on them; on most puzzles 90 s saves less, and results differ from run to run.
Every result is replayed by the referee. **Nothing from this cell goes into `submission.csv`.**

<a id="how"></a>
## 3 · 🧩 How triwalk sees a program

A program of *n* instructions computes *n* values, and no good program computes a value twice. So forget the order, the registers and even which instruction made what:
**a state is just the set of values.** Inside the set, every sum `a + b = c` and every product `a × b = c` is a *triple*: any two of its members give the third
(`c = a + b`, `a = c − b`, `b = c − a`; with division for products). A set is a valid program exactly when the starting values generate all of it through its triples.
The picture is a real improvement, 22 → 21 instructions: 5, 133 and 272 go, 32 and 968 come in, and every target is still reachable.

* **Swap**: add a value that takes part in at least two triples (one to derive it, one to help somebody else) and drop one that is no longer needed. A pair table of every
  sum, difference, product and quotient of the set keeps the candidates up to date.
* **Rebuild**: pick a value, remove it together with everything that exists only for it, and re-derive it with one to four new values, searched over all pair
  results of the remaining set plus product near-misses `A × B ± R`.
* **Anneal**: let the set grow by useful values with a small probability that falls from 2% to 0.05%. This is what re-structures whole programs in section 2.
* **Schedule**: a small order annealer fits each candidate best into 48 registers before it counts.

Small single-run comparisons on our machine, same starts and seconds: the first build (swaps only) saved 33 instructions on 24 programs of the 20 Nov frontier (20 s each) against 7 for
Ross Wade's slack annealing (slack 2, kick 6, no variant pool), and 19 against 4 on 57 alternative programs (30 s each); our older `elfopt` saved 0 there. Adding the rebuild move took
triwalk from 21 to 45 on 114 such programs (15 s each).

**triwalk in other public notebooks** (as we read them on 27 Nov): Asterios Panoras'
[Santa is Back: a Gift per Run](https://www.kaggle.com/code/asteriospanoras/santa-2026-santa-is-back-a-gift-per-run) publishes a shorter program
(`scored_0524`, 107 → 106) that it found by running the public triwalk from an older lineage, and Arsen Zakaryan's
[Diverse Programs, Exact Replay](https://www.kaggle.com/code/arsen123/elf-calculator-diverse-programs-exact-replay) lists our `triwalk.cpp` as its engine.
Thank you both for crediting it.

<a id="measured"></a>
## 4 · 📊 What still saves instructions on a converged frontier

Once every top notebook merges everyone else's programs, re-running the public engines on the whole frontier finds almost nothing. Until 25 Nov the best use of CPU was **re-searching a
program the moment someone had just changed it**; since 25 Nov it is **annealing whole programs** with triwalk. From our own search logs since 22 Nov (`search_stats.csv`):

| Search pass | Runs | Hours | Saved | Saved per hour |
|---|---:|---:|---:|---:|
| converged · triwalk (ours) | 4 | 0.4 | −17 | **38.7** |
| fresh · triwalk (ours) | 6 | 0.1 | −3 | **27.3** |
| fresh · WJ diverse multi-seed | 365 | 5.4 | −60 | **11.0** |
| fresh · Atakan optimizers | 537 | 0.3 | −2 | **5.8** |
| converged · Atakan long passes | 34 | 0.5 | −1 | **2.2** |
| converged · deep sweep 20k rounds | 305 | 40.2 | −53 | **1.3** |
| annealing · triwalk (ours) | 1,953 | 549.8 | −721 | **1.3** |
| converged · Ross Wade slack annealing | 34 | 4.0 | −5 | **1.2** |
| hot list · 20k rounds | 57 | 15.2 | −18 | **1.2** |
| other lineages · triwalk (ours) | 485 | 112.9 | −91 | **0.8** |
| converged · focus sweep 1.5k rounds | 47 | 1.9 | −0 | **0.0** |
| fresh · Ross Wade slack annealing | 2 | 0.0 | −0 | **0.0** |

With the public engines, fresh programs gave **10.7** instructions per search-hour and converged ones **1.2** (about **9×**).
triwalk annealing saved **721** in 549.8 h, **1** per hour, on programs the other passes had left converged. These are wall-clock hours on a shared 20-core machine, and the passes ran on
different puzzles at different times, so read them as a rough guide rather than a controlled test. The triwalk rows of this table come mostly from newer, faster builds than the one in the dataset.

**Program size matters.** In the last 7 days our annealing runs found a shorter program **0** times per 1,000 runs on programs of 100–149 instructions,
but only **0** times per 1,000 on programs of 200+ (with up to 3× more time per run). The hero chart shows why we think this happens: 88% of today's 200+ programs need all
48 registers at some step, and while triwalk anneals such a program, its periodic 48-register check fails on 86–100% of the checks we measured, sending the walk back to its last schedulable state.
With a much stronger check (3 tries × 60,000 iterations instead of 1 × 4,000) the failure rate fell to 51–63% on two of four programs and stayed at 97–99% on the other two, so it is partly a weak scheduler
and partly a real shortage of registers. Making the walk register-aware is what we are working on next.

<a id="merge"></a>
## 5 · Live merge of every attached source

Every attached CSV with the header `id,program` is replayed program by program; the shortest valid program per puzzle is kept.
`our_programs.csv` is this version's submission; `public_frontier.csv` is the merged public frontier (outputs **and** sources) as it
stood when we ran. Ties are credited to the public author.

<a id="where"></a>
## 6 · Where the top notebooks keep their programs

Output files are what most merge notebooks read. The table counts, for each public notebook in our last refresh, whether its
programs came from its **output file** or had to be read from its **source / attached dataset** — and the total each one reaches.

<a id="rewrites"></a>
## 7 · How programs were rewritten since 22 Nov

Each pair shows only the part of a program that changed between the public frontier of 22 Nov 09:00 (132,236) and today (123,788).
Left: removed instructions (red) and the values they fed; right: the replacement (green). Grey boxes are values the program already
had; blue boxes are targets. The usual trick is **re-using a value the program already computes** instead of building a fresh chain.

## 8 · Our own programs in this version

Puzzles where our program is **strictly shorter** than every public program we could read (outputs, sources and datasets).

## 9 · Write the submission

`submission.csv` is **exactly the attached `our_programs.csv`**, so its score is the score in the title and on this version's
leaderboard chip (123,788). The per-puzzle best over every attached source is written separately to `submission_live_merge.csv`.

<a id="credits"></a>
## Credits: what we reused — thank you 🙏

| Source | Author | What we used |
|---|---|---|
| [LB 123,788 · Verified Public Merge + What Changed](https://www.kaggle.com/code/siemmebrahtu/lb-123-788-verified-public-merge-what-changed) | Siem Mebrahtu | programs (its output file); total 123,788 |
| [Santa 2026 · Triwalk Live Annealing · LB 123,788](https://www.kaggle.com/code/gamerdsinghvi/santa-2026-triwalk-live-annealing-lb-123-788) | dsinghvi | programs (its output file); total 123,788 |
| [Santa 2026 · Beam-Dict Open Frontier · LB 123,788](https://www.kaggle.com/code/sefacicek46/santa-2026-beam-dict-open-frontier-lb-123-788) | Sefa Çiçek | programs (read from its source / attached dataset); total 123,788 |
| [Santa 2026 · HYPERWALK Pollard-Rho · LB 123,788](https://www.kaggle.com/code/sefacicek46/santa-2026-hyperwalk-pollard-rho-lb-123-788) | Sefa Çiçek | programs (read from its source / attached dataset); total 123,788 |
| [Santa 2026 · Public Frontier · LB 123,789](https://www.kaggle.com/code/ozertuu/santa-2026-public-frontier-lb-123-789) | Ertuğrul Özer | programs (its output file); total 123,789 |
| [Santa 2026 Elf Calculator Public Merge](https://www.kaggle.com/code/dennis6886/santa-2026-elf-calculator-public-merge) | 奶龙 | programs (its output file); total 123,789 |
| [Santa 2026 O Engine Log](https://www.kaggle.com/code/moranzavdi/santa-2026-o-engine-log) | Moran Zavdi | programs (its output file); total 123,789 |
| [Rudolph the Red-Nosed Register Allocator](https://www.kaggle.com/code/alexchilton/rudolph-the-red-nosed-register-allocator) | alex chilton | programs (its output file); total 123,790 |
| [Santa 2026 · 124,424 Explained · Triwalk Anneal](https://www.kaggle.com/code/banany338/santa-2026-124-424-explained-triwalk-anneal) | banany338 | programs (its output file); total 123,790 |
| [Santa 2026 Verified Merge](https://www.kaggle.com/code/ghazarosbarseghyan91/santa-2026-verified-merge) | Ghazaros Barseghyan | programs (its output file); total 123,790 |
| [Santa 2026 Error-Chunk Merge](https://www.kaggle.com/code/ghazarosbarseghyan91/santa-2026-error-chunk-merge) | Ghazaros Barseghyan | programs (its output file); total 123,790 |
| [🔓 Cut & Regrow · Value-Set Search, Santa 2026](https://www.kaggle.com/code/leoprovorov/cut-regrow-value-set-search-santa-2026) | AlekseiProvorov | programs (its output file); total 123,790 |
| [Arithmetic Recipe Pool and MILP](https://www.kaggle.com/code/wangjakie/santa-2026-arithmetic-recipe-pool-and-milp) | Wang Jakie | **search engine** — its public C++ graph-search strategies, run unchanged at scale (our `*_seeded` variants add a two-line edit) |
| [Public Frontier · seeded / retained graph search](https://www.kaggle.com/code/royalacecat/santa-2026-public-frontier-score-134-459) | E-Max AI (royalacecat) | the near-length seeding idea and the donor-retaining `*_diverse` crossover pool from its public dataset [Retained Graph Search Source](https://www.kaggle.com/datasets/royalacecat/santa-2026-retained-graph-search-source), run unchanged |
| [Joint Recipes for Large Puzzles](https://www.kaggle.com/code/atakanaldemir/santa-2026-joint-recipes-for-large-puzzles) | Atakan Aldemir | **optimizers** — its public multiplier-frontier and interface-closure C++ code, run unchanged (source + NOTICE in our dataset) |
| [Santa is not happy](https://www.kaggle.com/code/prvsiyan/santa-is-not-happy) | prvsiyan | **engine design** — our value-DAG LNS re-implements the structure of its `lns.cpp` |
| [Elf Calculator With Register Reuse](https://www.kaggle.com/code/tonylica/elf-calculator-with-register-reuse) | Tony Li | the backward dictionary search (with konbu17's wider dictionary) that produced the programs everyone builds on |
| [GPU D2 Lateral Rebuild](https://www.kaggle.com/code/nagendraadisesha/santa-2026-gpu-d2-lateral-rebuild-lb-125-190) | Nagi (nagendraadisesha) | **idea** — rebuild a large value on the GPU from two values that are each two instructions away, inside the annealing walk (their engine builds on our public triwalk). Since 5 Dec we run our own CUDA version of this move; their code was read, not run |
| [Cross Cone Cascade](https://www.kaggle.com/code/xinzex/santa-2026-cross-cone-cascade-lb-125-061) | xinzex | **idea** — Horner-type cascades T = r0 ± A×(r1 ± B×C). Since 8 Dec our GPU rebuild also tries every such three-step chain over all pairs of values in the set; their code was read, not run |
| [Santa 2026 Elf Calculator Proved (dataset)](https://www.kaggle.com/datasets/rosswade/santa-2026-elf-calculator-proved) | Ross Wade | **search engines** (CC0) — his slack-annealing C++ engine `sa.cpp` and his GPU exact-repair search, run unchanged from 24 Nov to 5 Dec on our programs with our archive of equal-length alternatives as the variant pool; every result is replayed by our referee |
| [Santa 2026 pawekonrad per-puzzle lengths](https://www.kaggle.com/datasets/pawekonrad/santa-2026-pawekonrad-lengths) · [Santa 2026 per-puzzle lengths (124.3k)](https://www.kaggle.com/datasets/yashashmathur01/santa-2026-lengths-124k) · [Santa 2026 per-puzzle lengths 124053](https://www.kaggle.com/datasets/liuzewen123/santa-2026-lengths-124053) · [Santa 2026 per-puzzle lengths 124109](https://www.kaggle.com/datasets/englishpatient/santa-2026-per-puzzle-lengths) · [Santa 2026 lengths 124138](https://www.kaggle.com/datasets/mfurkanyumsak/santa-2026-lengths-124138) (datasets) | pawekonrad, yashashmathur01, liuzewen123, englishpatient, mfurkanyumsak | **targeting** — their published per-puzzle *lengths* (no programs) show on which puzzles a shorter program exists; since 17 Dec our GPU and CPU search pick those puzzles more often (liuzewen123's lengths since 20 Dec, englishpatient's and mfurkanyumsak's since 22 Dec). The programs themselves are found by our own search |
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
8. **Gap-guided draw** (since 17 Dec): puzzles where another team's published length is below ours are drawn more often by the GPU and CPU search (the dashboard above;
   the lengths come from pawekonrad's and yashashmathur01's datasets, credited above).
5. **Source-aware merge** (from our second notebook, [Source-Aware Frontier](https://www.kaggle.com/code/goodpjw2008/santa-2026-source-aware-frontier-lb-130-841)): programs that top notebooks keep only in their source or
   attached datasets are parsed as data — nothing is executed — and replayed before they count.
6. Our first notebook, [LNS + CP-SAT Recombine](https://www.kaggle.com/code/goodpjw2008/santa-2026-lns-cp-sat-recombine-lb-132-256), documents our value-DAG LNS engine and CP-SAT recombination.

<details><summary><b>The current top public notebooks: what each one does</b> (click to open)</summary>

Notes are based on each notebook's own text or code; notebooks we have not read are marked. *Total* = the total of its programs as we replayed them at our last refresh.

| # | Notebook | Author | Total | Where its programs live | Method |
|---:|---|---|---:|---|---|
| 1 | [LB 123,788 · Verified Public Merge + What Changed](https://www.kaggle.com/code/siemmebrahtu/lb-123-788-verified-public-merge-what-changed) | Siem Mebrahtu | 123,788 | output file | *not read by us yet* |
| 2 | [Santa 2026 · Triwalk Live Annealing · LB 123,788](https://www.kaggle.com/code/gamerdsinghvi/santa-2026-triwalk-live-annealing-lb-123-788) | dsinghvi | 123,788 | output file | *not read by us yet* |
| 3 | [Santa 2026 · Beam-Dict Open Frontier · LB 123,788](https://www.kaggle.com/code/sefacicek46/santa-2026-beam-dict-open-frontier-lb-123-788) | Sefa Çiçek | 123,788 | notebook source / attached dataset | *not read by us yet* |
| 4 | [Santa 2026 · HYPERWALK Pollard-Rho · LB 123,788](https://www.kaggle.com/code/sefacicek46/santa-2026-hyperwalk-pollard-rho-lb-123-788) | Sefa Çiçek | 123,788 | notebook source / attached dataset | *not read by us yet* |
| 5 | [Santa 2026 · Public Frontier · LB 123,789](https://www.kaggle.com/code/ozertuu/santa-2026-public-frontier-lb-123-789) | Ertuğrul Özer | 123,789 | output file | verifies and emits its best programs from its dataset (deep cone re-synthesis and joint scaffold optimizer run offline) |
| 6 | [Santa 2026 Elf Calculator Public Merge](https://www.kaggle.com/code/dennis6886/santa-2026-elf-calculator-public-merge) | 奶龙 | 123,789 | output file | public program merge by puzzle with an exported per-puzzle source table |
| 7 | [Santa 2026 O Engine Log](https://www.kaggle.com/code/moranzavdi/santa-2026-o-engine-log) | Moran Zavdi | 123,789 | output file | *not read by us yet* |
| 8 | [Rudolph the Red-Nosed Register Allocator](https://www.kaggle.com/code/alexchilton/rudolph-the-red-nosed-register-allocator) | alex chilton | 123,790 | output file | merge of public datasets and notebook outputs, plus its own backward beam builder and register allocator |
| 9 | [Santa 2026 · 124,424 Explained · Triwalk Anneal](https://www.kaggle.com/code/banany338/santa-2026-124-424-explained-triwalk-anneal) | banany338 | 123,790 | output file | *not read by us yet* |
| 10 | [Santa 2026 Verified Merge](https://www.kaggle.com/code/ghazarosbarseghyan91/santa-2026-verified-merge) | Ghazaros Barseghyan | 123,790 | output file | *not read by us yet* |

</details>

<details><summary><b>Version history of this notebook</b> (click to open)</summary>

| Version | Date (KST) | Our LB | Merged public frontier then | What changed |
|---:|---|---:|---:|---|
| v184 | 2026-12-26 00:33 | **123,788** | 123,788 | Re-merged the public frontier (123,788); added 0 of our shorter programs (−0) |
| v183 | 2026-12-26 00:21 | **123,789** | 123,789 | Re-merged the public frontier (123,789); added 0 of our shorter programs (−0) |
| v182 | 2026-12-25 19:38 | **123,790** | 123,790 | Re-merged the public frontier (123,790); added 0 of our shorter programs (−0) |
| v181 | 2026-12-25 19:21 | **123,791** | 123,791 | Re-merged the public frontier (123,791); added 0 of our shorter programs (−0) |
| v180 | 2026-12-25 16:35 | **123,792** | 123,792 | Re-merged the public frontier (123,792); added 0 of our shorter programs (−0) |
| v179 | 2026-12-25 15:55 | **123,793** | 123,793 | Re-merged the public frontier (123,793); added 0 of our shorter programs (−0) |
| v178 | 2026-12-25 15:40 | **123,794** | 123,794 | Re-merged the public frontier (123,794); added 0 of our shorter programs (−0) |
| v177 | 2026-12-25 15:29 | **123,795** | 123,795 | Re-merged the public frontier (123,795); added 0 of our shorter programs (−0) |
| v176 | 2026-12-25 11:06 | **123,796** | 123,796 | Re-merged the public frontier (123,796); added 0 of our shorter programs (−0) |
| v175 | 2026-12-25 10:45 | **123,797** | 123,798 | Re-merged the public frontier (123,798); added 1 of our shorter programs (−1) |
| v174 | 2026-12-25 05:37 | **123,798** | 123,798 | Re-merged the public frontier (123,798); added 0 of our shorter programs (−0) |
| v173 | 2026-12-25 05:27 | **123,800** | 123,800 | Re-merged the public frontier (123,800); added 0 of our shorter programs (−0) |

</details>

**Notes.** Nothing from other notebooks is executed by our merge; their programs are parsed as data and replayed. Programs, merge pipeline (`publish_cycle.py`, `src_extract.py`),
drivers and engine source (triwalk: the build named above) are in the attached dataset. In this version **0** puzzles are shorter than every public program we could read.

*If this helped you, an upvote here and on the credited notebooks is appreciated.*