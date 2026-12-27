# Search recipe

Run from the folder containing this file. The only program inputs to the initial search are the pinned seed and the two constructors. The reference adapter is `isolation.py`. It exports lengths, gap order and the hashes of our own rows. No solver has a reference CSV argument.

The local optimizer sources are compiled against the Apache 2.0 value-set library under `00-alphaevolve-arena/research/sota_repos/zikuanqi-santa/vendor/slow_cooling`. The library's standard entry point is renamed and never called by either custom executable. The prebuilt triwalk, local reg_triwalk and local santa_sniper run in WSL. The CUDA binary uses the local precompiled sm_120 kernels. The two unused Windows fallback executables and the interrupted native pilot contributed no candidates.

## Exact reproduction

With the recorded artifacts, run the following PowerShell commands in this folder. This takes no search time. The verifier and public digest audit use the pinned files on this machine.

```powershell
python -B certify.py
python -B trace_check.py
```

The first command checks source hashes in `lineage.json`, repeats the strict merge, verifies the CSV twice and runs the canonical comparison. The second audits job inputs, intermediate checkpoints and the final rows. Both expect standard Python with assertions enabled.

## Rebuilding and extending

The custom tools are already built. To recompile them after changing source, run `wsl.exe --exec bash build.sh`. With no other search here running, the next command runs one additional round from the previous verified output. It pins the old checkpoint, prechecks a separate candidate, and only then rebuilds the final audit. Additional rounds preserve previous candidate archives. The three workers are split into disjoint queues.

```powershell
python -B advance.py --workers 3 --rows 620 --seconds 1.06 --rng 459875
python -B trace_check.py
```

## Initial search provenance

The following operations describe the initial run. To retain the original audit, use the stored artifacts for exact replay. Search is clock-limited and concurrent completion affects the intermediate snapshots.

1. `python -B isolation.py prepare`, `python -B inputs.py` and `python -B prepare_fresh.py` generate the exact numeric gap table and the clean seed blocks. The hottest 960 positive-gap rows are ordered by descending gap. No reference program is passed to the engines.
2. With `source env.sh` in Bash, the single-worker commands below start the first generation. Jobs in this record used at most three simultaneous search workers. The GPU and CPU runs write atomic candidates to their own `wins` directory. The hardware test log is `wsl_gpu.log`.
 
```bash
"$bin/triwalk" --cpu --time 0.18 --seed 765847 --rb 0.26 --cap 2 --pu0 0.0007 --pu1 0.00001 --verbose <seed.pfmt >tri.raw 2>tri.log
"$reg/reg_triwalk" press 471262 0.172 700 1 800 <seed.pfmt >press.out 2>press.log
./clean_anneal "$b/data/official/puzzles.csv" 0.39 1 1.65 0.018 0.55 112315 1 <seed.jobs >cool.raw 2>cool.log
"$sniper/santa_sniper" gpu 1 36 seed.cases >cuda1.log 2>&1
head -n 128 fresh.puzzles | ./construct 2 >fresh.raw 2>fresh.log
```

3. `python -B stages.py fresh` checks both constructor streams and writes their own jobs. `python -B stages.py a press wins cool tri` freezes the first checkpoint and partitions it by size. The checkpoint uses the candidates complete at freeze time. The underlying first-pass archives were completed afterwards.

```bash
./clean_anneal "$b/data/official/puzzles.csv" 0.235 1 4.1 .022 .43 551111 1 <fresh.jobs >cold.raw 2>cold.log
./clean_anneal "$b/data/official/puzzles.csv" 0.505 1 4.7 .025 .25 974392 1 <heat.jobs >hot.raw 2>hot.log
mkdir -p cpu1/wins
(cd cpu1 && "$sniper/santa_sniper" cpu 1 80 ../a.cases >../cpu1.log 2>&1)
awk '/^J /{i++} i<=75' large.jobs >tight.jobs
./clean_anneal "$b/data/official/puzzles.csv" .55 1 .31 .013 .905 873452 3 <tight.jobs >tight.raw 2>tight.log
./bridge "$b/data/official/puzzles.csv" .60 1 1998 <dense.jobs >bridges.raw 2>bridges.log
```

4. `python -B refine.py b mid press wins cool tri fresh cold cpu1 tight hot bridges` and later `python -B refine.py d large press wins cool tri fresh cold cpu1 tight hot bridges` froze two more verified snapshots. The last GPU queue excludes the first 36 IDs.

```bash
./clean_anneal "$b/data/official/puzzles.csv" 1.095 1 1.95 .012 .61 939766 1 <b.jobs >mid.raw 2>mid.log
mkdir -p cuda2/wins
cp kernels.cu kernels_sm_120.cubin cuda2/
(cd cuda2 && "$sniper/santa_sniper" gpu 1 54 ../d.cases >../cuda2.log 2>&1)
```

5. The initial final merge used `python -B certify.py press wins cool tri fresh cold cpu1 tight hot bridges mid cuda2`. Subsequent rounds are recorded individually in `epoch*_plan.json`, including timings, seeds, command lines and input digests.

The public lengths only guide priority and reporting. A failed search is not an optimality certificate. The supplied executable establishes local puzzle validity, and no Kaggle request or upload is part of this pipeline.
## Additional clean rounds

A second register-aware pass consumed the first 180 cases from checkpoint A. It ran as a single worker.

```bash
"$reg/reg_triwalk" release 8512953 0.25 180 2 1100 <a.pfmt >release.out 2>release.log
```

The next two timed searches ran against certified local checkpoints. The first used three search workers, and the second used two alongside the separate graph scheduler. The new scheduler combines the local reverse beam from the sniper with the same arithmetic hypergraph as the C++ cooling worker.

```powershell
python -B advance.py --workers 3 --rows 620 --seconds 1.06 --rng 459874
python -B project_pass.py prepare
python -B advance.py --workers 2 --rows 438 --seconds 1.15 --rng 459875
```

The scheduler reads a frozen branch from the first additional round plus the second register-aware pass. Each window retains as targets every value required by the untouched suffix, along with puzzle targets produced there. The window itself is an arithmetic search space. Each proposed rewrite is reinserted into the entire program, dead work is discarded and the whole program is allocated in 48 registers. For infeasible large rewrites, individual components are also tested. The last three savings columns before elapsed time in `project.log` are successful beam placements, operations saved by whole edits and operations saved by partial edits.

```bash
./project .78 1 220 8604087 <project.cases >project.raw 2>project.log
```

`python -B project_pass.py merge` completed the final strict merge of both branches. The final CSV can be reproduced without rerunning these timed searches.
After the project merge, a third independent round used `python -B advance.py --workers 3 --rows 534 --seconds 1.14 --rng 459876`. Its three input shards, accepted candidates and exact CLI arguments are recorded separately. This final round also passed through the verifier and canonical hash audit. The original source tables, candidate archives and earlier checkpoints are retained.

The final audit additionally runs `python -B tests.py` for arithmetic and canonicalization smoke tests and `python -B trace_check.py` for complete lineage checks. The SHA comparisons intentionally do not normalize register renaming or algebraically equivalent expressions.
