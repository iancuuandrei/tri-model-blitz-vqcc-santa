**Just need the best circuit for one task?** You don't have to mount or run this notebook. Attach the dataset
[VQCC Apache public circuits](https://www.kaggle.com/datasets/manwithacat/vqcc-apache-public-circuits) and
import its helper, which picks with the same rule as this notebook:

```python
import glob, os, sys; sys.path.insert(0, os.path.dirname(glob.glob("/kaggle/input/**/vqcc_picks.py", recursive=True)[0]))
import vqcc_picks as vp
vp.best("dqi")                                          # path, SHA-256, qubits, cost, author, source
vp.write_submission("/kaggle/working/submission.zip")   # best per task, hash-checked; prints the credits
```

## How the public frontier developed

Each point is a public circuit, placed by release time and how many times cheaper it is than the reference (higher is better). The staircase is the frontier: numbered markers are records, darker = later. The second chart shows where each gain came from (left = fewer qubits, down = fewer Toffolis; chemistry plots Toffolis against λ_eff). Every step is listed below and saved as `frontier_steps.csv`.

## Public-circuits dataset frontier

This short summary is generated from this run's public-circuits dataset history. It also names any Hedge Wizardry overlay selected for the assembled portfolio. Its percentages compare task costs, not portfolio-score changes or leaderboard scores. The bounded fact packet is saved in the Output tab for independent review.

## New circuits in the dataset (latest day)

Every circuit added to the public-circuits dataset on its latest day, whether or not it set a record, with its
standing against the task's current pick. Costs are local official-verifier task costs (DQI: the ranking cost
named in the basis column); percentages compare task costs only.

## Chemistry: progress on the current word table

New to the chemistry task? The [VQCC chemistry primer](https://www.kaggle.com/code/manwithacat/vqcc-chemistry-primer-df-thc-task-explained) explains the factorization, the angle loaders (QROM lookup tables), word tables and the cost model in one place. This section shows only where the current word table stands; every table's history and per-loader data are in the dataset's `parts/` folder.

### How the frontier moved between word tables

The best public chemistry cost over time, coloured by the word table that held it (stable labels W01, W02, … by first public appearance); numbered markers are the switches, listed in the table under the chart; the last few switches are magnified in a second panel.

## Where the heat is

Where have people been changing the public circuits, and where not? Each circuit in the dataset has a *structure card* (`structure/cards/`): its canonical stages, its most likely public parent, and what changed against that parent. Summing the static Toffolis moved by each edit, stage by stage and week by week, gives a change-heat map for DQI and the inverse square root. The table beside it sets each stage's recent heat against its weight in the cheapest public circuit, with a status read from the [negative-results ledger](https://www.kaggle.com/datasets/manwithacat/vqcc-chemistry-negative-results): a heavy stage that stays cold is either at its floor (closed) or not yet explored, and the ledger rows say which. The heat-map idea comes from Evgeny Dvorkin's [Deep EDA with Analogies](https://www.kaggle.com/code/evgendvorkin/google-quantum-ai-deep-eda-with-analogies), which maps bit activity in the chemistry angle words.

*Static counts on stage labels that are often transferred from a relative; near-identical sibling files can count one change more than once; a status is our reading of the ledger, not a proof.*

## What didn't work

Negative results are part of the frontier: a measured dead end, with its numbers and the condition that would reopen it, saves everyone else the day it cost. [VQCC Negative Results](https://www.kaggle.com/datasets/manwithacat/vqcc-chemistry-negative-results) collects them for all three tasks, ours and those others have reported, each credited and linked to its evidence. Check it before starting an idea, and please share your own: post them in the discussion (or comment on the dataset) and we will add them with credit.

## Context: the leaderboard versus the public frontier

*Secondary analysis, for motivation; not frontier work.* The history charts above follow the **public-circuits dataset**. This run's selected portfolio may also include a public Hedge Wizardry refinement, recorded separately. The Kaggle leaderboard holds teams' own submissions, most of them never published. The chart compares the dataset frontier with the leaderboard over time, using aggregate snapshots in `leaderboard/leaderboard_summary.csv` (counts and scores only, no team names).

## Credits

The base circuits are credited public work under Apache 2.0. A selected Hedge Wizardry refinement credits both its base author and James Barlow's change. The first table names the exact files used in this blend. The second table lists every circuit in the separate public-circuits dataset; it is saved as `credits.csv` (and `credits.parquet`) in the Output tab.

## How this notebook works

> **A compilation, not a method.** It adds no circuits of its own. For analysis, use the dataset [VQCC public circuits (Apache-2.0)](https://www.kaggle.com/datasets/manwithacat/vqcc-apache-public-circuits): every public circuit, its local score, credits and, for chemistry, the factorization and its metrics.

- **Selection.** Start with the cheapest public circuit per task from `manifest.csv`, then consider hash-checked Hedge Wizardry entries from the attached `entries.csv`. invsqrt and chemistry rank by `local_task_score` (official verifier, default salt). DQI ranks by `dqi_zero_failure_cost`, R at zero failed shots × Q² × mean Toffolis of the default-salt run (Hedge DQI entries: the same formula from their `qubits` and `toffoli_mean`). A scored DQI cost R(k) × Q² × Toffolis also depends on how many sampled shots fail, which is the draw's luck, not the circuit's efficiency; `dqi_expected_cost` (a salt-sweep mean, where one exists) is kept as information. Any strictly lower cost takes the pick, for every task (raw rule since 8 Dec for invsqrt and chemistry, since 11 Dec for DQI, where a file whose public-board failures are known from observed scores is ranked at that measured cost); an exact tie keeps the earlier public circuit. Many of these gains are in the fifth or sixth decimal place: real, but likely to be overshadowed by the luck of the final, private DQI draw (about 0.15% per failed shot), so treat a small change in this notebook's score as information, not a forecast.
- **Chemistry from parts.** When `parts/assembly_best.json` lists a cheaper verified combination of public angle loaders and weights than any single published entry, it is built from the dataset files and every part's author is credited.
- **Checks.** Every file is checked against its listed SHA-256, then verified at full official settings: the competition's own verifier code run by our Rust [kickmix-engine](https://github.com/manwithacat/kickmix-engine) (from the [engine wheels dataset](https://www.kaggle.com/datasets/manwithacat/kickmix-engine-wheels)), which reproduces the official verifier's results field for field (status, cost and every metric, checked on PASS and FAIL controls), installed offline via [`kickmix_tools`](https://www.kaggle.com/code/manwithacat/kickmix-tools); the kickmix fork that loads the circuits comes from the [fork wheels dataset](https://www.kaggle.com/datasets/manwithacat/kickmix-fork-wheels). Setting `FORCE_FULL_VERIFY = True` runs the unchanged official verifier on all three. A pick whose exact bytes already have an official-verifier PASS (the dataset's local report, the parts assembly's, or a Hedge Wizardry entry's verifier gate) is not verified again; the receipt names the report each task relies on and its date. Output includes `submission.zip`, `check.json`, `checks.csv`, and the Hedge decision receipt.
- **The official score** comes from Kaggle's grader with its own DQI draw; ours is a preview. The [salt-check notebook](https://www.kaggle.com/code/manwithacat/dqi-salt-check-public-frontier) measures how far DQI moves between draws.
- **Updates.** Run a new notebook version after the public dataset changes to refresh the picks, charts, credits and commentary. Automatic reruns are currently off; Kaggle scheduling is a separate notebook setting.