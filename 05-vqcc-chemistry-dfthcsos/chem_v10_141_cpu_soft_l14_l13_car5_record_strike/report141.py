# SPDX-License-Identifier: Apache-2.0
import guard140 as gd
import json,sys,zipfile,hashlib
from pathlib import Path
w=gd.WORK_DIR
assert Path.cwd()==w
def read(n,default=None):
    p=w/(n+'.json')
    return json.loads(p.read_text(encoding='utf8')) if p.exists() else default
def out(lines):
    (w/'RESULTS.md').write_text('\n'.join(lines)+'\n',encoding='utf8',newline='\n')
def digest(p):
    return gd.sha256_file(p)
def verify_export(r):
    p=w/'tables'/(r['name']+'.npz')
    m=r['official']
    assert digest(p)==m['sha256']
    assert m['pass_all']==(max(m['error_1'],m['error_2'])<=.020 and m['gap_in_domain'] and 3.914898<m['E_gap']<=2*m['Lambda'] and m['Lambda']>49)
    for k in (1,2):assert abs(r['packed'][f'e{k}_mHa']-1000*m[f'error_{k}'])<1e-7
    return dict(**r,path=p.relative_to(w).as_posix())
def main():
    old=259119820.09587416
    baseline=read('baselines')
    f=read('family')
    score=read('official')['official']
    assert score['status']=='PASS'
    assert f['family']['submission_or_family_sha256']==score['submission_sha256']
    assert score['score']<old
    gap=old-score['score']
    win=f['chosen']['name']
    assert digest(w/'release/submission.npz')==f['chosen']['official']['sha256']
    with zipfile.ZipFile(w/'best.zip') as ar:
        assert len(ar.namelist())==19 and ar.testzip() is None
        for name in ar.namelist(): assert gd.sha256_bytes(ar.read(name))==digest(w/'release'/name)
    rows={n:[verify_export(r) for r in read(n,[])] for n in ('fixed','tight','waves','upgrades','direct','ladder')}
    allrows=sum(rows.values(),[])
    passed=[r for r in allrows if r['official']['pass_all']]
    attempts=[r for r in allrows if 'attempt' in r]
    hits=[r for r in attempts if r['official']['pass_all']]
    alt=read('alternate',{})
    fault=read('faults',{})
    race=read('race')
    costs=[a['cost'] for a in race]
    mutations=[sum(x['results'][i]['verify']['mutations_rejected'] for x in race) for i in [0,1]]
    assert len(race)==15
    for x in race:
        for record in x['results']:
            v=record['verify']
            assert v['shots_per_addr_per_dir']==64 and v['qubits']<=128 and v['verified'] and v['mutations_rejected']>=10
            assert not any(v[e] for e in ('z_pow','word_errors','phase_errors','selection_errors','scratch_errors'))
            assert digest(w/record['source']/('angle_k_%d.kmb'%x['k']))==v['sha256']
    assert all(x['winner']=='rebuild' for x in race)
    peaks=[r['official']['peak'] for r in allrows]+[r['peak'] for r in baseline['data'].values()]
    peaks+=[read('official')['peak'],f['peak']]+[r['peak'] for r in read('rebuild')]+[r['peak'] for x in race for r in x['results']]
    peaks+=[r['peak'] for r in fault.values() if isinstance(r,dict)]
    peaks.append(gd.peak_rss_bytes())
    priced={}
    for path in w.glob('price_*/result.json'):
        info=json.loads(path.read_text())
        name=info['name']
        fam=info['family']
        assert fam['verified'] and fam['n_loaders']==15 and fam['shots_per_addr_per_dir']==64
        assert fam['max_qubits']<=128 and not any(fam[z] for z in ('z_pow','word_errors','phase_errors','selection_errors','scratch_errors'))
        assert all(rec['mutations_rejected']>=8 and rec['sha256']==digest(path.parent/f"angle_k_{rec['k']}.kmb") for rec in info['records'])
        assert name in [r['name'] for r in hits]
        peaks.append(info['peak'])
        priced[name]=info
    peak=max(peaks)
    assert peak<=240000000
    artifacts=dict(zip_sha256=digest(w/'best.zip'),submission_npz_sha256=digest(w/'release/submission.npz'),submission_sha256=score['submission_sha256'])
    provenance={}
    for path in [*[(next(w.parent.glob('chem_v10_140_*'))/n) for n in ('chem_feasibility_140.py','v10_mega_compile_b95.py','guard140.py')],next(w.parent.glob('chem_v10_132_*'))/'snap132.py',gd.DIR_113_COLAB/'M.npy',gd.DIR_113_COLAB/'coupled.py',gd.DIR_134/'src/schedules.json',*(next(w.parent.glob('chem_astra_gpu98_*'))/(x+'.dll') for x in ('leader','planes89','hybrid77','planes'))]:
        provenance[str(path)]=digest(path)
    summary=dict(status='Windows CPU PASS',reference_score=old,improvement=gap,chosen=win,official=score,artifacts=artifacts,peak_rss_bytes=peak,
       device='Windows single-process CPU workers, OMP/OPENBLAS/MKL=1, CUDA disabled',wsl_certified=False,upload=False,
       provenance=provenance,baselines=baseline,compiled_family=f['family'],alternate_family=alt,individual=race,mutations=mutations,native_faults=fault,
       priced_ladders=priced,verified_pass_ccx=sum(costs),per_loader=costs,total_new_evaluations=len(allrows),unique_passing_exports=len({r['official']['sha256'] for r in passed}),accepted=[r['name'] for r in passed],soft_successes=[r['name'] for r in hits],attempt_count=len(attempts),runs=rows)
    gd.safe_dump_json('results.json',summary)
    m=score['metrics']
    L=['# FeMoCo76o113e · CPU experiment 141','',f"**Windows official PASS at {score['score']:,.8f}**, {gap:,.8f} points below the #134 reference of {old:,.8f}. The 250M and 244M targets remain unmet. No WSL certification or upload was performed.",'',
       f"Selected [{win}](tables/{win}.npz) · [best.zip](best.zip) · [official replay](official.json) · [full results](results.json) · [SHA-256](SHA256SUMS.txt)",'',
       f"The improvement comes from refitting W and H2_I on the unchanged #134 tree and words. A gap-constrained optimization alternated with copy rotations and a line search. The winning step kept 55.8105% of the proposed update to stay within the chemistry limits. Both fresh ladders passed one B14 lock. No second follower passed. None of the direct #134 upgrades passed. The 15 loaders cost **{sum(costs):,.0f} CCX per pass**. The official walk uses {score['toffoli_count']:,.0f} Toffolis, {score['num_qubits']} total qubits and effective λ {m['lambda_eff']:.12f}. The best score still exceeds 250M by {score['score']-250000000:,.2f}.",'',
       f"Raw e₁ = {1000*m['error_1']:.10f} mHa, e₂ = {1000*m['error_2']:.10f} mHa, gap = {m['E_gap']:.12f} Ha, Λ = {m['Lambda']:.12f}. The gap clears the strict floor by {m['E_gap']-3.914898:.10f} Ha. Peak worker RSS was {peak:,} bytes under the Windows working-set cap. This measures resident memory only.",'',
       '## Verification','',f"All 15 schedules were regenerated from #134 Apache-2.0 source and #98 native libraries. Every rebuilt KMB matched its pinned hash. The original schedules won all 15 races against the tested #140 settings. The #140 family costs {sum(x['results'][1]['ccx'] for x in race):,.1f} CCX in expectation. Each loader ran 64 shots per address in both directions. The rebuilt and #140 loaders rejected {mutations[0]} and {mutations[1]} symbolic mutations. The winning family also passed a single unmodified official 64-shot Windows run with {score['verified_shots']:,} shots. All checks had at most 128 loader qubits, zero Z_POW and zero word, phase, scratch and selection errors.",'']
    if alt and 'race140' in fault:
        L+=[f"Both full families passed separate four-salt × 16-shot recovery. Their measured mean costs were {f['family']['observed_mean_one_way_pass']:.6f} and {alt['observed_mean_one_way_pass']:.6f}. Additional one-shot native negative tests rejected {fault['release']['native_faults_rejected']} terminal faults on the winner and {fault['race140']['native_faults_rejected']} on the alternate. See [race](race.json), [family](family.json), [alternate](alternate.json) and [faults](faults.json).",'']
    L+=['| Batch | Rebuilt CCX | #140 expected CCX |','|---|---:|---:|']+[f"| B{x['k']} | {x['cost']:.0f} | {x['results'][1]['ccx']:.1f} |" for x in race]
    L+=['','## Chemistry','',f"The #98 endgame NPZ was absent at its original path. The file from #119 matched the #98 joint0_1 receipt hash exactly. All five controls passed independent raw FCIDUMP replay. The tables below use mHa. A dash means no circuit family was measured for those words here.",'',
       f"Across {len(allrows)} search replays, {len(passed)} passed, covering {len({x['official']['sha256'] for x in passed})} distinct NPZ hashes. The last tangent step retained the selected input unchanged. Of {len(attempts)} follower attempts including recovery, {len(hits)} passed. Each new lock was added only after a raw pass. Rejections left the parent unchanged. See [first wave](waves.json), [upgrades](upgrades.json), [direct control](direct.json), [ladder](ladder.json), [coefficient search](fixed.json) and [continuation](tight.json).",'',
       '| Passing table | e₁ | e₂ | λ effective | CCX/pass | Projected score |','|---|---:|---:|---:|---:|---:|']
    for label,v in baseline['data'].items():
        tail='3597 | 259,119,820.10' if label=='134' else '— | —'
        L.append(f"| Input {label} | {v['error_1']*1000:.7f} | {v['error_2']*1000:.7f} | {v['lambda_eff']:.10f} | {tail} |")
    for r in passed:
        v=r['official']
        tail=f"3597 | {v['lambda_eff']*405*13633:,.2f}" if '134' in r['name'] and 'attempt' not in r else '— | —'
        if r['name'] in priced:
            z=priced[r['name']]['score']
            tail=f"{z['ccx_one_way_pass']:,.1f} | {z['walk_score']:,.2f}"
        L.append(f"| [{r['name']}]({r['path']}) | {v['error_1']*1000:.7f} | {v['error_2']*1000:.7f} | {v['lambda_eff']:.10f} | {tail} |")
    L+=['','## Search scope','']
    L+=['The two new B14 ladders were priced with #140’s 3|8 engine on dense loaders at steering speed 3 with three plane seeds and no dt18 beam. B14 used the unified compiler. These are feasible circuit prices with a limited search. They do not measure an isolated carrier benefit against a matched zero-carrier family. The 11/127/37 B14 costs 194 CCX and the 15/95/29 B14 costs 228 CCX. Fourteen dense loaders on each table account for the remainder.','']
    for name,p in sorted(priced.items()):
        z=p['family']
        L.append(f"- [{name}](price_{name}/result.json) passed full bidirectional recovery with {z['shots_per_addr_per_dir']} shots per address, {z['max_qubits']} loader qubits, zero errors and {sum(rec['mutations_rejected'] for rec in p['records'])} symbolic rejections. Its measured mean was {z['observed_mean_one_way_pass']:.6f} CCX. The table uses the expected circuit cost for projections.")
    for key in ['98','134','123']:
        rr=[r for r in attempts if key in r['name']]
        if not rr:continue
        miss=[r for r in rr if not r['official']['pass_all']]
        L.append(f"- #{key} passed {len(rr)-len(miss)} of {len(rr)} evaluations on batches {', '.join(map(str,sorted(set(r['attempt'][0] for r in rr))))}.")
        if miss:
            near=min(miss,key=lambda r:max(r['official']['error_1'],r['official']['error_2']))
            L.append(f"  The closest rejection by maximum error was {near['name']} at {1000*near['official']['error_1']:.6f} / {1000*near['official']['error_2']:.6f} mHa.")
    L+=['',f"Refits used #140’s balanced lane DP, CPU covariance and one-body refit, #132 offset snap and the unmodified raw evaluator as the promotion gate. The packed M.npy check used chunked read-only mapping. For {sum(r['kind']=='span-screen' for r in attempts)} clear misses the component of M V outside the projected row span already exceeded 20.01 mHa for a normalized probe V. Those rows received direct raw replay without a redundant weight refit. This numerical lower bound applies to the fixed two-body words only.",'',
       'The original #134 m20 transitions have joint lane constraints. The mixed rank is 20 after subtracting both bank and shared low-address terms. The direct #140 control froze the endpoint shared with the adjacent lock. A separate set of upgrades retained each trained code and used a beam over sparse corrections with an exact final bank parity correction. Adjacent locked XOR transitions stayed identical. New m22 trials used one parity bit on the two strongest lanes. The carrier change propagated signs through the tree, including exact quarter turns. Merely toggling the high bit can change the chemistry. Commuting reorders and same-carrier row permutations preserved the initial physical solution. The experiment is a finite search and does not establish a global bound.', '',
       '## Reproduction','', 'Run from this directory in Windows Python 3.13 with the referenced read-only sibling workspaces in place. The scripts use the local copy of guard140.py and serial CPU workers. Start with core141.py, wave141.py and fixed141.py. Run rebuild141.py, compile141.py, tight141.py, then compile141.py with argument finalize. Run release141.py, upgrade141.py, direct141.py, ladder141.py, cost141.py and report141.py. The #140 race used the staged 3|8 engine and the 4|7 engine without extra zero-stall prefix depths. It used four plane seeds, six subspaces and no extra shears. The original deeper B0 attempt was stopped before emission. After an interrupted timing diagnostic the run continued at B3 with reduced steering speed. All winning schedules were independently regenerated.', '',
       f"ZIP SHA-256 `{artifacts['zip_sha256']}`  ",f"NPZ SHA-256 `{artifacts['submission_npz_sha256']}`  ",f"Official submission SHA-256 `{artifacts['submission_sha256']}`"]
    L+=['','The raw comparisons use strict E_gap > 3.914898 Ha, Λ > 49 and gap_in_domain, with e₁ and e₂ at most 20 mHa. The selected gap is 3.9149005 Ha. The #134 control measured 3.91491205 Ha. The final margins are small. Keep the serialized coefficients at full precision. The ZIP was checked for 19 unique members, valid CRCs and byte equality against the verified release.']
    out(L)
    paths=sorted(p for p in w.rglob('*') if p.is_file() and p.name!='SHA256SUMS.txt' and '_tmp' not in p.parts and '__pycache__' not in p.parts and p.suffix not in ('.log','.err'))
    with (w/'SHA256SUMS.txt').open('w',encoding='utf8',newline='\n') as file:
        for p in paths:file.write(digest(p)+'  '+p.relative_to(w).as_posix()+'\n')
    print(win,score['score'],gap,peak,len(passed),len(attempts),[r['name'] for r in hits],flush=True)
if __name__=='__main__':main()




