# SPDX-License-Identifier: Apache-2.0
"""Render the verified results without introducing new measurements."""
import json,os
from pathlib import Path
os.chdir(Path(__file__).resolve().parent)
r=json.loads(Path('RESULTS.json').read_text(encoding='utf-8'))
T=r['tracks'];K=r['search_ledgers'];rows=r['per_puzzle'];lines=[]
def add(x=''):lines.append(x)
def gate(t):return 'met' if t['met_goal'] else 'missed'
def direction(v,k):
    return f"{v['before'][k]:.6f} → {v['after'][k]:.6f}"
add('# Astra Santa 73 — measured results')
add()
add('Both full submissions passed the unmodified local elf-calc verifier and the Fable Python replay, each with 1,000 puzzles and zero errors. Neither score target nor the borrowing target was reached. No Kaggle submission was made.')
add()
add('| Track | Supplied | Final | Saved | Improved rows | Regressions | Goal | Above goal |')
add('|---|---:|---:|---:|---:|---:|---:|---:|')
for label,t in T.items():
    add(f"| {label} | {t['initial']:,} | {t['score']:,} | {t['gain']:,} | {t['improved_rows']} | {t['regressions']} | {t['goal']:,} | {t['above_goal']:,} |")
add()
if not T['A']['gain']:add('The delivered frontier file is the original seed, byte for byte. It remains 48 operations above the 123,730 comparison supplied in the brief. The supplied comparison is not a live leaderboard measurement.')
add()
add('The C++ solver was written for this task. Each track was optimized from its own supplied submission, and B received no A programs. The ranking selects puzzle IDs only. The provenance of the earlier B seed was supplied in the brief and was not independently reconstructed.')
add()
add('## Changed puzzles')
add()
add('| Track | ID | Dossier family | Priority | Before | After | Saved | Readers per shared value | Stage |')
add('|---|---|---|---:|---:|---:|---:|---:|---|')
for n in T:
    for row in rows:
        rec=row[n]
        if not rec['gain']:continue
        old,new=rec['before'],rec['after']
        a=old['reads']/old['R'] if old['R'] else 0
        b=new['reads']/new['R'] if new['R'] else 0
        add(f"| {n} | {row['id']} | {row['family']} | {row['priority'] or '—'} | {old['ops']} | {new['ops']} | {rec['gain']} | {a:.4f} → {b:.4f} | {', '.join(rec['stages'])} |")
add()
add('On B, scored_0796 provides a concrete joint improvement. Removing 3,643, 18,227 and 202,867 allowed the program to substitute 340 and 2,788. The new value 340 supplies 3,589 and 16,769. The latter also unlocks 16,770 and 16,771. The other helper, 2,788, serves both 15,430 and 18,218. The full row went from 231 to 230 operations.')
add()
add('The four-value B17 move on scored_0087 created the shared intermediate 135,394,402 in three operations. It removed 5,163,152, 6,038,396,000, 6,043,559,152 and 140,685,762,820,053. The following identities show how the three new instructions feed both branches. The final three lines replace existing definitions at unchanged cost.')
add()
add('~~~text')
add('735174          = 7426 × 99')
add('946814          = 735174 + 211640')
add('135394402       = 946814 × 143')
add('172931047       = 135394402 + 37536645')
add('6043680067      = 5870749020 + 172931047')
add('140685589889006 = 140685725283408 − 135394402')
add('~~~')
add()
add('## Highest-priority puzzles')
add()
add('| Rank | ID | A operations | B operations | A private nodes | B private nodes | A / B peak slots |')
add('|---:|---|---:|---:|---:|---:|---:|')
for row in sorted([q for q in rows if q['priority'] in [1,2,3]],key=lambda q:q['priority']):
    a,b=row['A']['before'],row['B']['before']
    add(f"| {row['priority']} | {row['id']} | {a['ops']} | {b['ops']} | {a['private']} | {b['private']} | {a['peak']} / {b['peak']} |")
add()
add('These are seed measurements. On scored_0183 both programs fill all 48 slots. B spends 48 extra operations in private cones and 16 fewer elsewhere, for a net cost of 32. Its 195 direct shared reads over 101 boundary values give 1.931 readers per value, above A’s 147 over 94, or 1.564. A higher ratio can coexist with longer private expressions.')
add()
add('## Borrowing')
add()
add('For each target, trace its first definition backwards through intermediates which are read once and are not targets themselves. Count every non-start boundary value once per reading target. R is the number of distinct such values, summed separately per puzzle. Readers per R is the pooled read count divided by R. Borrowed reads per target subtracts R from reads and divides by the number of targets requiring computation. The 2.0 goal refers to readers per R.')
add()
add('| Cohort | Puzzles | A readers/R | B readers/R | A borrowed/target | B borrowed/target |')
add('|---|---:|---|---|---|---|')
for k in ['all','independent','independent_20b','independent_30b','independent_40b','independent_50b','independent_60b','priority_large_215','mixed','shared','multiplicative','tiny']:
    a,b=T['A']['groups'][k],T['B']['groups'][k]
    add(f"| {k} | {a['before']['count']} | {direction(a,'readers_per_R')} | {direction(b,'readers_per_R')} | {direction(a,'borrowed_per_target')} | {direction(b,'borrowed_per_target')} |")
add()
add('The dossier’s 1.43 is specific to the 30- and 40-bit frontier groups. In the independent family, B had higher readers per R and used more instructions than A. This comparison does not establish a causal effect. Moving the private-cone boundary can also change the denominator. The 241 family-labelled independent puzzles differ from the 242 priority rows by scored_0635. The 215 large rows use the dossier reference length above 120.')
add()
add('## What was searched')
add()
add('Every scored puzzle was searched on each track. The original seed of each track passed the official check before search. A topological schedule is accepted only with legal last-use slot reuse, positive results, exact division, the per-puzzle limit and complete target coverage. The set of tested replacements and the scheduling search are bounded. The absence of a shorter program found by a pass does not certify local or global optimality.')
add()
for tag in ['A3','B3']:
    z=K[f'{tag}.csv.tsv']
    add(f"* {tag} examined {z['groups']:,} multi-root bundles and generated {z['trees']:,} expression entries. Its net gain was {z['gain']}. The beam is capped at 26 states, with up to 128 retained options per root. Each candidate counts reused helpers and original ancestors by set union.")
for tag in ['A13','B13','A15','B17']:
    if f'{tag}.csv.tsv' not in K:continue
    z=K[f'{tag}.csv.tsv']
    add(f"* {tag} tested {z['groups']:,} candidate hub groups across {z['rows']:,} rows with a net gain of {z['gain']}. Each suspended hub had to be reconstructed before output.")
add('* The final A18 and B18 passes added neutral substitutions to the virtual-hub search. Both completed all 1,000 puzzles with no further gain.')
add('* On frontier scored_0051, the duplicate value 16,003 occurs at zero-based steps 17 and 129. Merging it in the supplied order requires 49 slots at seven writes. The pressure walk and bounded forward and reverse order searches did not find a legal 258-operation program. The duplicate remains in the output.')
add('* B16 was stopped by its own PID after 21 completed rows with no gain. B17 prioritizes smaller hub values, caps the number of hub dictionaries per row and scans the complete set. The optional fixed-order packing diagnostic originally failed on a compiler-dependent state copy and was rerun after switching the state input to a reference.')
add()
add('Each solver is single-threaded, with at most two search processes active. GPU access was disabled. Observed solver peak working sets were below 40 MB in the sampled passes. This was process sampling, not continuous aggregate process accounting.')
add()
add('## Reproduction and audit trail')
add()
add('The admitted-row replay regenerated each accepted checkpoint and both final SHA-256 digests from the corresponding original seed. See [reproduce.log](reproduce.log). Arithmetic, physical slot allocation, fixed-DAG scheduling and the mutable pair index passed the checks in [tests.log](tests.log).')
add()
add('Build and replay commands are in [README.md](README.md). [gains.csv](gains.csv) holds all 1,000 paired rows. [RESULTS.json](RESULTS.json) contains the per-puzzle counts, stages, verification commands, exact transcripts, digests and raw measurement counters. Each ledger counts candidate events, including overlapping or repeated cuts. Counts are not proofs of distinct solutions.')
add()
for k in ['input_sha256','verifier_sha256','python_referee_sha256']:add(f"* {k} `{r[k]}`")
for label,t in T.items():
    add(f"* {label} seed `{t['seed_sha256']}`")
    add(f"* {label} output `{t['sha256']}`")
add()
add('## Exact final verification output')
for label,t in T.items():
    add()
    add(f"### Track {label}")
    add()
    add('~~~text')
    add(t['official']['stdout'].rstrip('\n'))
    add('~~~')
    add()
    add(f"Python referee replayed {t['python_referee']['puzzles']:,} puzzles with {t['python_referee']['errors']} errors and a score of {t['python_referee']['score']:,}.")
add()
add('<details><summary>All 1,000 paired puzzle lengths and gains</summary>')
add()
add('| ID | A before | A after | A gain | B before | B after | B gain |')
add('|---|---:|---:|---:|---:|---:|---:|')
for row in rows:
    a,b=row['A'],row['B']
    add(f"| {row['id']} | {a['before']['ops']} | {a['after']['ops']} | {a['gain']} | {b['before']['ops']} | {b['after']['ops']} | {b['gain']} |")
add()
add('</details>')
Path('RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')



