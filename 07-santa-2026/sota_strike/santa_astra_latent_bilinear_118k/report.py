"""Build a short score and reproducibility note from the files that passed verification."""
from campaign import *
a=json.loads(Path('audit.json').read_text())
c=json.loads(Path('checks.json').read_text())
stats=a['all.stats']
f=a['final'];r=a['fresh'];z=a['fresh_with_explicit_products']
rows=list(csv.DictReader(open('provenance.csv')))
def score(file):
    return total(read(file+'.csv'))
def num(v):return f'{v:,}'
assert all(a['final_overlap'][name]['any_id']==0 for name in a['final_overlap'])
title="Santa 2026 clean-room factor-pool search"
result=f"""# {title}

The combined submission scored **{num(f['score'])}** on the supplied verifier. It saved {num(a['wave1']-f['score'])} instructions relative to the 138,692 clean-room seed. The 130,000, 125,000, 124,000 and 120,000 goals remain unmet. Nothing was submitted to Kaggle.

| Verified submission | Programs | Score | Shorter than public length | Equal length |
|---|---:|---:|---:|---:|
| [Selected rows](submission_latent_bilinear_cleanroom.csv) | 1,000 | {num(f['score'])} | {f['beats']} | {f['ties']} |
| [Only fresh programs](from_scratch_latent.csv) | 1,000 | {num(r['score'])} | {r['beats']} | {r['ties']} |

The public length comparison uses the 123,788 reference, puzzle by puzzle. Each of the {z['puzzles']} fresh programs with at least one surviving selected product route was checked against its corresponding public length. **{z['beats']} beat that length** and {z['ties']} tied. A route counts only if the final program contains the exact multiplication and any subsequent shift, scaling and correction required to produce the target. An independently discovered equivalent route can go uncounted.

[Selected verifier log](submission_latent_bilinear_cleanroom.verify.log) and [fresh verifier log](from_scratch_latent.verify.log) both cover 1,000 puzzles with zero verifier failures. The selected CSV has SHA-256 `{a['files']['submission_latent_bilinear_cleanroom.csv']}`.

## What changed the score

| Phase | Total |
|---|---:|
| First clean-room seed | 138,692 |
| Other clean-room seed | 138,825 |
| Per-puzzle minimum of those seeds | {num(a['initial'])} |
| Two value-set walks from the minimum | {num(score('base2'))} |
| Best warm result including joint rewrites | {num(a['warm_score'])} |
| Fresh synthesis before polishing | {num(score('fresh'))} |
| Fresh programs after the first walks and annealing | {num(score('frunion'))} |
| Same fresh programs after reverse scheduling | {num(score('repacked'))} |
| Best independently constructed set | {num(r['score'])} |
| Final per-puzzle selection | {num(f['score'])} |

{a['better_than_wave1']} final rows improved on the first clean-room seed. {a['fresh_selected']} selected rows came from independent synthesis, including {len(a['final_fresh_with_products'])} with exact surviving product routes. These fresh rows saved {a['fresh_gain_over_warm']} instructions relative to the best warm result. A further {1000-a['fresh_selected']} rows retained the supplied clean-room programs or their optimized descendants. The full lineage is in [provenance.csv](provenance.csv).

## Testing the structural hypothesis

There are {num(stats['targets'])} official target entries. Four occur in the initial registers, leaving {num(c['missing_targets'])} required writes. For each puzzle, offsets include zero, integers 1 through 32 and every positive value through 4,096 reachable in at most two operations from the initial registers. Both signs were tested when the candidate product fit the puzzle limit. Inputs too small for even a pair were skipped.

The C++ scan tested {num(stats['tests'])} eligible values. It enumerated {num(stats['pair_edges'])} unordered pair and {num(stats['triple_edges'])} unordered triple witnesses with individual bit lengths in [12, 26]. An [independent streaming check](edge_verification.json) validated the arithmetic, bounds and legal offsets of all {num(c['edge_verification']['witnesses'])} witnesses. The table counts targets with at least one match.

| Test | All | Initial program at least 150 instructions | Shorter initial program |
|---|---:|---:|---:|
"""
for label,key in [('Any 12–26-bit pair','by_pair'),('Any 15–22-bit pair','narrow'),('15–22-bit pair with both factors reused','narrow_both_reused'),('12–26-bit pair with both factors reused','both_reused'),('Perturbed multiple including multiplier one','perturbed')]:
    result+=f"| {label} | {num(stats[key])} | {num(a['long_structure'][key])} | {num(a['short_structure'][key])} |\n"
result+=f"""
Reuse means that each factor also participates in some candidate pair for another target in the same puzzle. This permissive test still does not establish that the pairs are economical to synthesize together. The reported 14,109 narrow hits were not reproduced with the specified offset dictionary. The perturbed-multiple test uses a smaller target of at least 1,000 and the nearest integer quotient up to 65,536. Both shifts and residuals are bounded by 4,096. Requiring a quotient of at least two leaves {num(c['perturbed_q_ge_2'])} hits. Tightening the residual to 32 leaves {num(c['perturbed_q_ge_2_r32'])}.

The initial per-puzzle minimum already used {num(a['baseline_with_plan_products'])} of the selected product routes. The final submission used {num(a['selected_with_plan_products'])}. The {a['at_least_150']['n']} initially long programs account for {num(a['at_least_150']['score']-a['at_least_150']['public_length'])} of the {num(f['score']-a['public_length'])} instructions separating this result from the public length sum.

## Method and evidence limits

- [scan.cpp](scan.cpp) uses the supplied clean-room arithmetic helpers and enumerates bounded divisors. [cover.hpp](cover.hpp) also detects product triangles, squares, perturbed multiples and common exact-division hubs. The proposed routes include {a['cover']['pair']} pairs, {a['cover']['triple']} triples, {a['cover']['chain']} target-to-target arcs, {a['cover']['shifted_hub']} shifted product hubs and {a['cover']['division']} exact-division hubs. The cost model uses heuristic fixed charges, greedy repricing and multiple restarts. Orienting parent arcs from smaller to larger targets prevents cycles. There is no global optimality certificate.
- [recover.cpp](recover.cpp) generated {len(read('pool_start.csv'))} nonempty helper sets. The supplied `gcg` reduced their combined construction cost from {num(score('pool_start'))} to {num(score('pg1'))}. [synth.cpp](synth.cpp) emits covered targets and uses arithmetic chains for uncovered targets. [repack.cpp](repack.cpp) reverses the order of demand and recomputes cheap values when 48 registers are full.
- All 1,000 fresh programs were presented to the supplied `hyperwalk`, `triwalk` and `gcg` binaries. The last of these hit its per-process time limit on {c['timed_out_then_bounded']} long rows. [bounded.cpp](bounded.cpp) reran the installed GCG engine with a time-limited final schedule and `reheat.cfg` on all 1,000. Only verified shorter outputs entered the running minimum. [splice.cpp](splice.cpp) tests rewrites sharing a helper among several calculations.
- [oracle.py](oracle.py) reads public solutions only to compute compact-JSON SHA-256 digests and the first reference's numeric lengths. Optimizers receive no public programs. [audit.json](audit.json) records zero canonical matches for both submissions across all IDs against zikuanqi and both local yeshenyue snapshots. Hash equality detects exact canonical duplicates. It cannot establish independent authorship on its own.
- The under-50% test is relative to each supplied clean-room seed. It compares sets of arithmetic instructions expressed as values with commutative inputs normalized, and separately compares helper values excluding initial values and targets. {a['fresh_under_half']['puzzles']} fresh programs passed both Jaccard tests against both seeds. Only passing rows could enter the final selection through the fresh branch. Public instruction overlap was not measured, in keeping with the length-only boundary.

## Reproduction

Use this directory in WSL2 for `python3 -B run.py search`. The search requires the supplied neighboring project, the installed engines and C++20 with `-O3 -march=native`. It regenerates the outputs in place. Save the retained CSVs first if you need their exact bytes. Wall-clock searches can vary by machine load. Each stage uses at most three CPU workers. No GPU or network is required.

To recheck the retained winners from this directory in Windows PowerShell, run `python -B run.py audit`. This repeats the numeric and hash audit, reconstructs the selection, runs the supplied Windows verifier on both files and checks [the resulting records](checks.json). The pinned clean-room support code in `arithmetic.inc` and `chains.inc` came from the supplied forensic solver. [arithmetic.py](arithmetic.py) documents the extraction.

[Per-puzzle scan counts](all.stats.csv), [cover assignments](decisions.txt) and [per-puzzle costs](cover.csv) are retained for further search.
"""
Path('README.md').write_text(result,encoding='utf-8')


