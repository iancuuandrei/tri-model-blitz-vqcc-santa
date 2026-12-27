from report import *
from trace import certify
def summary():
    metric=metrics()
    assert metric['unpolished']==0 and metric['deep_top200']==200
    assert metric['regressions']==0
    score=metric['score']
    print(verify(FINAL,score,'verify_final.log'))
    subprocess.run([sys.executable,'-B','audit.py','final'],check=True)
    audit=json.loads(Path('final_audit.json').read_text())
    screened={}
    for f in Path().glob('siblings*.json'):
        for folder,files in json.loads(f.read_text()).items():
            for entry in files:
                if 'sha256' in entry:screened[(entry['file'],entry['sha256'])]=entry
    table('screening.csv','folder name file_sha256 score zikuanqi_any yeshenyue_any zero_overlap official_pass archived',
          ([str(Path(x).parent.relative_to(w.parent)),Path(x).name,h,a['operations'],a['references']['zikuanqi']['any_id'],a['references']['yeshenyue']['any_id'],int(a['zero_overlap']),int('verified' in a),int((Path('donors')/(h+'.json')).exists())] for (x,h),a in sorted(screened.items())))
    assert audit['zero_overlap'] and audit['sha256']==metric['sha256']
    certify()
    print(verify('reproduced.csv',score,'verify_reproduced.log'))
    wins=list(rows('top25.csv'))
    bysize=list(rows('size_groups.csv'))
    bysource=list(rows('sources.csv'))
    gpus=metric['stage_b']
    walks=list(rows('walks.csv'))
    horizon=[r for r in walks if r['batch'].startswith(('pioneer','horizon'))]
    def sums(arr):
        return len(arr),sum(int(r['start'])-int(r['end']) for r in arr),sum(int(r['start'])-int(r['raw_min']) for r in arr)
    upper=sums([v for v in horizon if int(v['start'])>=240])
    lower=sums([v for v in horizon if int(v['start'])<240])
    assert len(horizon)==178
    stored=json.loads(Path('lineage.json').read_text())
    def filetable(keys,rr):
        return '\n'.join('| '+' | '.join(str(row[k]) for k in keys.split())+' |' for row in rr)
    report=f"""# Santa 2026 · Wave 2

**{score:,} verified operations across 1,000 puzzles.** The official verifier accepted the entire file. The result saves {metric['saved']:,} operations on {metric['improved']} rows from the pinned 138,930 seed. No row regressed. The 123,788-operation numeric comparison gives {metric['beat']} shorter rows, {metric['tied']} equal and {metric['behind']} longer, with {metric['gap']:,} operations remaining.

[Submission](submission_cleanroom_wave2.csv) · [Official verification](verify_final.log) · [Canonical audit](final_audit.json) · [Replay](lineage.json) · [All results](results.csv) · [Top 25](top25.csv)

Submission SHA-256 `{metric['sha256']}`

Seed SHA-256 `{metric['seed_sha256']}`

Local results only. There was no Kaggle submission.

| Strict score target | Further operations to save |
| ---: | ---: |
""" + '\n'.join(f'| < {int(k):,} | {v:,} |' for k,v in metric['strict_gates'].items())
    report+=f"""

## Search and evidence

The [initial ranking](rank.csv) subtracts each numeric reference length from the pinned seed length and sorts by descending gap, breaking ties by puzzle ID. The 200 highest gaps among rows starting at 150 operations or more total 6,968. These 200 rows account for {metric['top200_saved']:,} verified savings. With the new seed, all rows starting at 150 or more account for {metric['large_initial_gap']:,} of the original 15,142-operation gap. The historical 11,846 used the earlier 142,558 seed to define membership.

All 200 priority puzzles had at least one 60-second cooling run. Two eight-puzzle queues used the unmodified `gcg` binary with `anneal.cfg` and `reheat.cfg`. Three puzzles used hyperwalk and three used triwalk with the geometric presets. The remaining 178 used the same GC transition code with geometric cooling, with a separate copy for sampled DAGs. Min-cut chooses combinations of seed and trial derivations. The program then rejects cycles, prunes dead work and attempts a register schedule. Shorter follow-up searches include constrained sections and a trial that can recompute values to free registers.

Of the {metric['timed_search_seconds']:,.1f} accounted search seconds, {metric['timed_top200_seconds']:,.1f} ({metric['timed_top200_fraction']:.1%}) concerned the 200 priority puzzles. This is a timing estimate. {metric['timing_method']} See [timings](timing.csv), [walk diagnostics](walks.csv) and [stock annealer results](stock_cooling.csv).

The 178 long walks produced the following outcomes before merging competing candidates. A raw saving is a reduction in a sampled value set, which may exceed 48 registers. A feasible saving is a shorter executable program. Crossover can also find a smaller solution than any individual sampled set.

| Program length at start of walk | Walks | Sampled raw savings | Feasible savings |
| --- | ---: | ---: | ---: |
| Below 240 | {lower[0]} | {lower[2]} | {lower[1]} |
| At least 240 | {upper[0]} | {upper[2]} | {upper[1]} |

Every improved final row was an input to, or the verified result of, a complete pass through dual, rebuild, CUDA and width-128 reverse beam. The {gpus['batches']} batches covered {gpus['rows']} row visits, including repeat visits after further changes. The RTX 5050 inspected {gpus['cones']:,} eligible cuts. Of these, {gpus['five_step']:,} received a five-step search including the (2,2) split. Programs without a qualifying cut have zero CUDA probes. [The six scalar checks](checkgpu.log) passed. The reverse beam had a forward fallback. Only shorter programs were admitted.

## Row provenance

[Reference isolation](audit.py) checks the two pinned source files in a separate process. The public numeric table used for sorting was verified against zikuanqi. The public reference programs never enter a search queue. The audit parses each JSON instruction list and serializes it compactly in UTF-8, excluding the ID and preserving instruction order, register numbers and operand order. It compares all 1,000 final SHA-256 digests with all digests from each reference. Same-ID and any-ID matches are zero for each. Exact matching cannot detect algebraic rewrites or register renaming, or independently establish how historical seeds were produced.

The [sibling screening record](screening.csv) covers file versions from all scans. Eligible clean-room files were independently verified before any strict wins were archived. The 123,779 forensic snapshot with hash prefix `5343949b` had 992 matches against zikuanqi and 823 against yeshenyue. It was excluded entirely. A different file later appeared at that path. The replacement, with hash prefix `54bf739e`, was screened independently. Each archived donor is pinned by file hash. Trust in upstream histories is limited to the designated seed and the approved clean-room siblings. Existing algorithms and local binaries were reused as requested.

Each of {metric['ledger_entries']:,} [strict admissions](admissions.csv) carries a digest and its predecessor. {metric['verified_checkpoints']} [checkpoints](checkpoints.csv) passed the official verifier before publication. [Lineage replay](lineage.json) checked {stored['search_inputs']:,} input blocks in {stored['search_batches']} batches. It retrieved each accepted candidate from its artifact, replayed it and reconstructed the submission byte for byte. [Reproduced verification](verify_reproduced.log) independently checked the result again.

| Source | Admissions | Distinct rows | Marginal savings | Final rows |
| --- | ---: | ---: | ---: | ---: |
{filetable('source admissions unique_rows marginal_saved last_source_rows',bysource)}

These contributions depend on admission order. A single puzzle may improve more than once. [The per-row table](results.csv) records the source responsible for each final program.

## By seed length

| From | To | Rows | Seed | Final | Saved | Initial gap | Final gap | Improved |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
{filetable('min max rows seed final saved original_gap final_gap improved',bysize)}

## Largest reductions

| Puzzle | Seed | Final | Saved | Numeric reference | Remaining |
| --- | ---: | ---: | ---: | ---: | ---: |
{filetable('id seed final saved public_numeric remaining',wins)}

## Recheck locally

From the Wave 2 folder in PowerShell, run `python -B finalize.py` with assertions enabled to reproduce the reports, independent ledger replay and both official verifications. No search runs during the recheck. The verifier and the pinned seed, puzzles, reference files and Wave 1 numeric table must still be present. The search is time-limited and a new run may produce different programs. [Search notes](search.md) identify each executable and command family.
"""
    Path('README.md').write_text(report,encoding='utf8')
    chart="""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1"><style>
    *{box-sizing:border-box}body{margin:0;color:var(--foreground);font:13px/1.35 var(--font-sans);font-variant-numeric:tabular-nums}
    .row{display:grid;grid-template-columns:70px minmax(100px,1fr) 40px 50px 50px;align-items:center;gap:12px;min-height:25px;border-bottom:1px solid var(--border)}
    .row span{text-align:right}.row .id{text-align:left;font-family:var(--font-mono)}.track{height:9px;border-radius:2px;background:var(--secondary);overflow:hidden}.track i{display:block;height:100%;background:var(--chart-1);border-radius:2px}
    .head{padding-bottom:6px;min-height:28px;color:var(--muted-foreground);font-weight:500}.head span:first-child,.head span:nth-child(2){text-align:left}
    .intro{display:flex;align-items:baseline;gap:16px;flex-wrap:wrap;margin-bottom:12px}.intro strong{font-size:21px;letter-spacing:-.03em}.intro span{color:var(--muted-foreground)}
    @media(max-width:480px){.row{grid-template-columns:42px minmax(56px,1fr) 38px 35px 36px;gap:7px}.intro{gap:4px}.intro strong{font-size:18px}}
    </style><body>"""
    chart+=f'<div class="intro"><strong>25 largest reductions</strong><span>Operations saved from the 138,930 seed</span></div>'
    chart+='<div class="row head"><span>ID</span><span>Reduction</span><span>Saved</span><span>Seed</span><span>Final</span></div>'
    for r in wins:
        chart+=f"""<div class="row"><span class="id">{r['id'][-4:]}</span><div class="track"><i style="width:{100*int(r['saved'])/int(wins[0]['saved']):.3f}%"></i></div><span><b>{r['saved']}</b></span><span>{r['seed']}</span><span>{r['final']}</span></div>"""
    Path('top25.html').write_text(chart+'</body></html>',encoding='utf8')
if __name__=='__main__':summary()
