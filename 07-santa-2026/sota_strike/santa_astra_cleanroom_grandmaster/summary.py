from inputs import *
import collections
r=json.loads(Path('result.json').read_text())
s=json.loads(Path('trace_check.json').read_text())
a=Path('submission_cleanroom_astra.csv')
assert r['sha256']==sha(a)==s['admitted']['submission_cleanroom_astra']['sha256']
assert s['status']=='PASS'
size=list(reader('per_size.csv'))
top=max(int(u['saved'])+int(u['gap']) for u in size)
def fmt(x):return f'{int(x):,}'
chart=[]
for u in size:
    lower,upper,rem,saved=map(int,(u['min_seed'],u['max_seed'],u['gap'],u['saved']))
    label=f'{lower}–{upper}' if upper<399 else '250+'
    chart.append(f'<div class="row"><span>{label}</span><div class="bar" role="img" aria-label="{label} operations per seed program. {fmt(saved)} saved and {fmt(rem)} left."><i style="width:{100*saved/top:.4f}%"></i><b style="width:{100*rem/top:.4f}%"></b></div><strong>{fmt(saved)}</strong><span class="num">{fmt(rem)}</span></div>')
page="""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Clean-room operation gap</title>
<style>
*{box-sizing:border-box}body,figure{margin:0}figure{font:13px/1.35 var(--font-sans,system-ui);color:var(--foreground,inherit);font-variant-numeric:tabular-nums}
.row{display:grid;grid-template-columns:72px minmax(40px,1fr) 70px 72px;gap:12px;align-items:center;height:32px}
.num,strong{text-align:right}strong{font-weight:550}.key{font-size:12px;font-weight:500;height:34px;border-bottom:1px solid var(--border,#84848455);margin-bottom:5px}
.bar{display:flex;height:13px;overflow:hidden;border-radius:3px}.bar i,.bar b,.mark{display:inline-block}i{background:var(--success,#149978)}b{background:color-mix(in srgb,var(--foreground,#677a94) 27%,transparent)}.mark{width:9px;height:9px;border-radius:2px;margin-right:5px}
figcaption{font-size:12px;margin-top:8px;opacity:.8}
@media(max-width:420px){.row{grid-template-columns:59px 1fr 54px 60px;gap:6px;font-size:12px}.key{font-size:11px}}
</style></head><body><figure><div class="row key"><span>Seed ops</span><span>Initial gap</span><span class="num"><i class="mark"></i>Saved</span><span class="num"><b class="mark"></b>Gap left</span></div>"""+''.join(chart)+f"""<figcaption>Operations by original program length, across 1,000 puzzles. Saved {fmt(r['saved'])} of the {fmt(r['initial_gap'])} operations separating the seed from the numeric benchmark.</figcaption></figure></body></html>"""
Path('gap_by_size.html').write_text(page,encoding='utf8')
prog_stats=r['marginal_by_source']
proof=s['blocks']
gpu=r['gpu']
over=sum(int(u['gap']) for u in size if int(u['min_seed'])>=150)
proj=r['runs']['project']
dossier=f"""# Santa 2026 clean-room search

**{fmt(r['score'])} verified operations across 1,000 puzzles, zero errors.** This saves {fmt(r['saved'])} operations on {r['improved']} rows from the pinned 142,558 seed, with {r['retained_seed']} seed rows retained unchanged and no regressions. The initial 18,770-operation gap fell to {fmt(r['gap'])}. The count against the 123,788 numeric benchmark is **{r['beat']} shorter, {r['tied']} equal, {r['behind']} longer**.

The requested score gates remain open. No Kaggle upload was attempted. This is a local verifier result.

| Strict threshold | Additional savings required |
| ---: | ---: |
"""+''.join(f"| < {fmt(k)} | {fmt(v['additional_ops_needed'])} |\n" for k,v in r['strict_gates'].items())
dossier+=f"""
## Verification and provenance

- [Final CSV](submission_cleanroom_astra.csv) with SHA-256 `{r['sha256']}`.
- [Verifier output](verify_final.log) and [input hashes](result.json). The supplied verifier checked all {fmt(r['target_count'])} targets with initial-and-write coverage. Highest register index was {r['max_used_register']}.
- [Initial gaps](gap.csv), [all final lengths](submission_cleanroom_astra_lengths.csv), [strict wins](strict_wins.csv), [size groups](per_size.csv) and [the improvement ledger](submission_cleanroom_astra_admissions.csv).
- [Canonical SHA-256 audit](final_audit.json) and [final program digests](final_sha256.csv). Parsing each program as JSON and re-encoding it without whitespace preserves instruction order, operand order and register indices. The checker compares each digest with all 1,000 digests in each reference. Both comparisons returned zero cross-ID and same-ID matches. [Trivial matches](final_trivial.csv) and [other matches](final_matches.csv) are empty apart from their headers.
- [Lineage manifest](lineage.json) and [input and candidate replay](trace_check.json). The replay checked {fmt(sum(s['replayed'].values()))} candidate records and {fmt(sum(proof.values()))} job or case blocks. Each retained row was traced to an admitted local search output or the designated seed. The seed's history before this run is trusted as supplied. Exact non-overlap alone cannot establish provenance or external competition compliance.

## Search results

The two puzzle-only constructors produced 256 independently replayed starting programs across the largest 128 initial gaps. Neither the raw constructors nor their first cooling runs displaced a seed winner. Improvements came from searches descended from the trusted seed. The code used the public rows only for the numeric priority table and exact-match audits.

Windowed cooling and partial rewrites ran {fmt(proj['trials'])} trials on {proj['rows']} large puzzles. Whole edits saved {proj['full_savings']} operations within that branch and partial edits saved {proj['partial_savings']}. The global beam found {proj['beam_success']} feasible schedules in {proj['beam128']} attempts. After accounting for overlaps, the branch contributed {prog_stats['project']['operations_saved']} additional operations to the merged score.

The two RTX 5050 passes processed {sum(u['rows'] for u in gpu.values())} distinct puzzle IDs and {fmt(sum(u['examined_cones'] for u in gpu.values()))} eligible subgraphs, including {fmt(sum(u['five_step_cones'] for u in gpu.values()))} five-step searches. The scheduler used width-128 reverse and forward beam fallback. The six [GPU arithmetic tests](wsl_gpu.log) agreed with the scalar reference. The shorter-register restart pass on 75 large programs found 96 raw savings but only 13 executable savings before merging. Rows with seed length at least 150 still account for {fmt(over)} of {fmt(r['gap'])} remaining operations.

| Stage in admission order | Strict admissions | Additional operations saved | Rows retained |
| --- | ---: | ---: | ---: |
"""+''.join(f"| `{k}` | {v['admissions']} | {fmt(v['operations_saved'])} | {v['retained']} |\n" for k,v in prog_stats.items())
dossier+="""
These are marginal savings in the exact recorded merge order. The ledger may contain more than one improving program for a puzzle. A final row has a single retained source. Time-limited search is heuristic.

## Reproduction

Run `python -B certify.py` followed by `python -B trace_check.py` from this folder to rebuild the final file from the pinned artifacts. Run `python -B summary.py` to refresh this report. [Search recipe](search_recipe.md) records the inputs, engines and bounded three-worker continuation. Stored candidates reproduce the CSV exactly. The search timers can yield different candidates on a new run.
"""
Path('README.md').write_text(dossier,encoding='utf8')
print(a,sha(a),r['score'])