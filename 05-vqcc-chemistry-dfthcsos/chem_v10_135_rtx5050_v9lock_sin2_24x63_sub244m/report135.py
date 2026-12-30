# SPDX-License-Identifier: Apache-2.0
"""Summarize only recorded local results. Resource estimates never promote failed tables."""
from pathlib import Path
import math,json,hashlib,sys
def read(p):return json.loads(Path(p).read_text())
def dump(p,d):Path(p).write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def digest(f):
    with open(f,'rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def worst(d):return max(d['e1_mHa'],d['e2_mHa'])
tags=['24_63_24','24_63_22','D24_k2','26_63_20']
champ=259119820.09587416
events=[json.loads(line) for line in Path('runs/events.jsonl').read_text().splitlines() if line.startswith('{')]
allrows=[read(p) for p in sorted(Path('receipts').glob('*.raw.json'))]
releases=[e for e in events if e['kind']=='release']
costs={z['name']:z for z in [read(p) for p in sorted(Path('receipts').glob('*.cost.json'))]}
aud=read('receipts/audit135.json')['tables']
checkpoints={}
for tag in tags:
    stages=[e for e in events if e.get('tag')==tag and e['kind'] in ('input','lock')]
    if not stages:continue
    for z in stages:z.setdefault('j',0)
    tree=Path('runs')/(tag+'.tree.json')
    best=read(tree)['best'] if tree.exists() else 'inherited'
    a=next((e['j'] for e in stages if e['e2']>20),None)
    checkpoints[tag]=dict(tree=best,first_observed_above_20=a,trajectory=stages)
stops=[]
for f in sorted(Path('receipts').glob('*.fit.json')):
    for r in read(f).get('events',[]):
        if 'solver' in r:stops.append(dict(trial=f.name[:-9],stage=r['stage'],**r['solver']))
for d in allrows:
    k=d['name']
    d['worst_mHa']=worst(d)
    d['ccx_pass']=costs[k]['pass_ccx'] if k in costs else None
    d['official_score']=None
    d['layout']=aud[k]['layout']
    if k in costs:
        d['arithmetic_only']=d['metrics']['lambda_eff']*d['resources']['Q']*(d['resources']['T_nl']+2*d['ccx_pass'])
    if k.endswith('_base'):
        d['projector_max']=read('receipts/'+k+'.fit.json')['projector_max']
eligible=[d for d in allrows if d['chemistry_pass']]
best=min(allrows,key=lambda d:(worst(d),d['e1_mHa'],d['metrics']['lambda_eff']))
front=[]
for d in sorted((d for d in allrows if d['ccx_pass'] is not None),key=lambda d:(d['ccx_pass'],worst(d))):
    if not front or d['worst_mHa']<front[-1]['worst_mHa']:front.append(d)
peaks=dict(rss_bytes=max(e['rss_peak'] for e in events),allocated_bytes=max(e.get('max_allocated',0) for e in events),reserved_bytes=max(e.get('max_reserved',0) for e in events),cpu_price_bytes=max((r['peak_rss'] for c in costs.values() for r in c['loaders']),default=None))
unusual=[r for r in stops if 'ABNORMAL' in r['stop']]
out=dict(benchmark=champ,eligible=[d['name'] for d in eligible],closest=best['name'],closest_excess_mHa=worst(best)-20,chemistry_checks=len(allrows),diagnostic_frontier=[d['name'] for d in front],priced=len(costs),peaks=peaks,releases=releases,checkpoints=checkpoints,solvers=stops,candidates=allrows,official_score=None,native_64shot=None,mutations=None,submission=None)
new=read('inputs/reference136.json')['1588']['20']['sign']['meta']['expected_one_way']
old={r['ccx'] for v in costs.values() for r in v['loaders'] if r['rank']==20}
assert old=={261} and new==258
out['mixed_sensitivity']=[]
for label,price in [('observed diagnostic L15',261),('external 136 fixture',new)]:
    ccx=8*301+3*200+4*price
    out['mixed_sensitivity'].append(dict(source=label,leader=301,L12=200,m20=price,lambda_eff=46.94,T_nl=5245,Q=390,assumed_ccx=ccx,arithmetic_only=46.94*390*(5245+2*ccx),max_eff_244=244e6/390/(5245+2*ccx)))
native=read('receipts/native135.json') if Path('receipts/native135.json').is_file() else None
if native:
    assert not native['chemistry_pass']
    assert native['native']['observed_mean_one_way_pass']==min(c['pass_ccx'] for c in costs.values())
    out.update(native_64shot=native['native'],native_diagnostic_only=native['name'],mutations=native['rejected'])
    peaks['native_bytes']=native['peak_rss']
dump('results.json',out)
assert not eligible,'Promote green tables before writing final report'
md=['# FeMoCo 135 | Adaptive seven-bit locking','',
f"**No chemistry pass in {len(allrows)} raw replays.** The closest table was [{best['name']}](exports/{best['name']}.npz). It missed the 20 mHa limit by {worst(best)-20:.9f} mHa on its larger error. The certified #134 reference remains 259,119,820.09587416.",'',
'No qualifying table reached record verification. There is no official score or submission archive. Circuit checks below are diagnostic only.','',
'## Base tables and repairs','',
'All values come from the SHA-pinned raw FCIDUMP and the original angle-word evaluator. A pass requires both errors at most 20 mHa, a valid gap domain, E_gap above 3.914898 Ha and Lambda above 49. The gap domain is recorded separately in each replay.','',
'|Table|e1 (mHa)|e2 (mHa)|E_gap (Ha)|Lambda|Effective lambda|Q|T_nl|',
'|---|---:|---:|---:|---:|---:|---:|---:|']
for tag in tags:
    for d in allrows:
        k=d['name']
        if not k.startswith(tag+'_') or ('_base' not in k and '_repair' not in k and '_presnap' not in k and '_bestbase' not in k):continue
        m=d['metrics']
        md.append(f"|[{k}](receipts/{k}.raw.json)|{d['e1_mHa']:.9f}|{d['e2_mHa']:.9f}|{m['E_gap']:.10f}|{m['Lambda']:.9f}|{m['lambda_eff']:.9f}|{d['resources']['Q']}|{d['resources']['T_nl']}|")
md+=['','## When two-body error crossed the limit','','The lock log samples the input, stage 1 and every tenth stage. The first crossing is the first recorded sample above the threshold. Only the completed angle tables go through the independent raw evaluator.','',
'|Seed|Selected tree|Initial e2|First stage over 20|Final lock e2|Max projector change|',
'|---|---|---:|---:|---:|---:|']
for k,v in checkpoints.items():
    tr=v['trajectory']
    err=next((d['projector_max'] for d in allrows if d['name']==k+'_base'),None)
    md.append(f"|{k}|{v['tree']}|{tr[0]['e2']:.6f}|{v['first_observed_above_20']}|{tr[-1]['e2']:.6f}|{err if err is not None else 'pending'}|")
md+=['','For 24/63/22, the original final snap increased e1 to 22.102279 mHa. The checkpoint named bestbase retains the improved fit at 20.153862 mHa. The subsequent unconstrained repair reduced e1 below the limit while leaving e2 above it. The initial errors above are measured after correction of the supplied seeds. The free trees competed with the physical spectral tree using the same local refinement and price. D24_k2 inherited its own tree. The projection used exact sign transport, including +32 endpoints, with no clipping of locked words. The frozen D24_k2 suffix covers 31,760 words over all 1,588 addresses. Its one-body refit uses fixed columns 55 through 74 in place of the unconstrained one-body solve.','',
'## Non-colliding followers','',
'Each L12 transition uses its preceding batch and three zero ANF masks (9, 11, 13). The pairs are disjoint. The L15 projection enumerates a shared residue independently per row and lane, with no cross-row XOR. Each pair or run is frozen during grid descent and coupled refitting. Free rotations were reordered only when they commute. When every disjoint parent failed, the mixed controls started from the lowest maximum error. The 24/63/22 control set also includes B10, B12 and B14 plus B4, B5, B7 and B8.','',
'|Table|e1 (mHa)|e2 (mHa)|Max error (mHa)|CCX/pass, diagnostic|',
'|---|---:|---:|---:|---:|']
for d in allrows:
    if not d['layout'] or 'D24_k2' in d['name'] and '_l12_' not in d['name'] and '_mix' not in d['name']:continue
    k=d['name']
    price=f"[{d['ccx_pass']}](receipts/{k}.cost.json)" if k in costs else 'unmeasured'
    md.append(f"|[{k}](receipts/{k}.raw.json)|{d['e1_mHa']:.6f}|{d['e2_mHa']:.6f}|{worst(d):.6f}|{price}|")
md+=['',f"**Diagnostic compilation.** {len(costs)} pure L15 tables have exact counts for the emitted schedules. Each uses 15 loaders. The #131 dense 3|8 schedule uses the zero sign parity, and #136 supplies the 4|7 schedule for reduced ranks. Each binary was decoded, reserialized and symbolically checked on all legal addresses, with at most 128 loader qubits, zero Z_POW and no conditional CCZ. These are counts for this search budget. Other compilation plans could be cheaper.",'',
'The nondominated controls by CCX and larger chemistry error are '+', '.join(d['name'] for d in front)+'. None qualifies for an official score. The arithmetic-only values in results.json use effective lambda multiplied by Q and by (T_nl + 2 times CCX/pass).','',
'## Evidence and limits','',
f"- The solver recorded {len(unusual)} abnormal line-search stops among {len(stops)} coupled fits. The [solver log](results.json) includes the termination and iteration count of every fit. Endpoints are measured results. They do not prove the best attainable chemistry. The distant controls used shorter refits, as described in [reproduction notes](REPRODUCE.md).",
f"- Peak working set for one numerical worker was {peaks['rss_bytes']:,} bytes. CUDA peaked at {peaks['allocated_bytes']/1048576:.2f} MiB allocated and {peaks['reserved_bytes']/1048576:.2f} MiB reserved under the 2,800 MiB cap. These counters omit driver memory. Device snapshots are in receipts.",
'- [Input provenance](receipts/inputs135.json), [word and rank audit](receipts/audit135.json), [full events](runs/events.jsonl), [raw metrics and trajectories](results.json), [chart](trajectory.html), [checksums](SHA256SUMS.txt). No uploads or external file edits.','']
md+=['## Sensitivity of the proposed 24/63/22 mix','',
'At effective lambda 46.94, Q of 390 and T_nl of 5,245, the largest integer count below 244M is 4,041 CCX per pass. Assume eight 301-CCX leaders and three 200-CCX L12 loaders. Four rank-20 L15 loaders priced at the 261 CCX seen in the 24/63/24 controls give 4,052 CCX and 244,374,803.40. Substituting 258 CCX from the [separate #136 fixture](inputs/reference136.json) gives 4,040 CCX and 243,935,445.00. The latter requires effective lambda below 46.95242219. Neither calculation is a measured score for the mix.','']
if native:
    n=native['native']
    row=next(d for d in allrows if d['name']==native['name'])
    md+=['## Native circuit control','',
        f"The lowest-count pure control, {native['name']}, used **{row['ccx_pass']:,} CCX/pass**. The [native Kickmix replay](receipts/native135.json) recovered all 75 words at {n['A']:,} addresses, with 64 shots per address per direction across four salts. It used {n['max_qubits']} loader qubits, zero Z_POW and zero conditional CCZ. Word, phase, selection and scratch errors were all zero. The separate symbolic tests rejected {native['rejected']} injected faults.",
        '',f"Its raw errors were {row['e1_mHa']:.6f} and {row['e2_mHa']:.6f} mHa. The arithmetic product is {row['arithmetic_only']:,.2f}. Both errors exceed 20 mHa, so this control is ineligible.",'']
Path('RESULTS.md').write_text('\n'.join(md),encoding='utf-8')
print(len(allrows),len(eligible),len(costs),best['name'],worst(best))



