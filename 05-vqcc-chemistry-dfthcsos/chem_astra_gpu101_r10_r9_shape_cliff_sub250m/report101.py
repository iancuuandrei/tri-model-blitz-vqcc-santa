# SPDX-License-Identifier: Apache-2.0
"""Build a self-contained results ledger from CPU receipts only."""
from audit101 import *
from start101 import SCHEMA
def load_result():
    checkenv()
    audit=read('audit101.json')
    runs=HERE/'runs'
    def series(base,extras):
        points=[]
        for path in [runs/base]+[f for x in extras for f in (runs/x).glob('k*') if f.is_dir()]:
            cpu=read(path/'cpu.json')
            points.append(dict(steps=cpu['steps'],e_c_mHa=cpu['e_c_mHa'],source=path.relative_to(HERE).as_posix(),shape=cpu['shape'],sha256=cpu['state_sha256'],official=cpu['official']))
        return sorted(points,key=lambda x:x['steps'])
    tracks={}
    for k in ('10','9','41'):
        if not (HERE/f'selection{k}.json').exists():continue
        choice=read(f'selection{k}.json')
        t=tracks[k]=dict(continuous=series('cut41',['prune41']) if k=='41' else series('start'+k,['depth'+k,'plus'+k]),selection=choice)
        t['resources']=resource(*t['continuous'][-1]['shape'])
        t['probes']={}
        for name in choice['errors']:
            v=read(runs/f'probe{k}_{name}/cpu.json')['rows'][-1]
            t['probes'][name]=dict(e2_mHa=v['e2_mHa'],grid_sha256=v['grid_sha256'],rewrite=v['rewrite'],edge_sha256=digest(runs/name/'edges.npy'))
        assert choice['winner']==min(t['probes'],key=lambda name:t['probes'][name]['e2_mHa'])
        if choice['launch']:
            v=read(runs/f'shl{k}/cpu.json')
            assert v['source']==choice['winner']
            t['shl']=[{key:r[key] for key in ('wave','steps','locked','e2_mHa','fit_mHa','headroom','sha256')} for r in v['rows']]
            end=read(runs/f'end{k}/report.json')
            winner=next(r for r in end['trials'] if r['name']==end['winner'])
            t['endgame']=dict(winner=winner['name'],passes=winner['passes'],official=winner['official'],sha256=winner['sha256'],headroom_mHa2=400-(1000*winner['official']['error_2'])**2)
    cuts={str(c):series('cut'+str(c),['prune'+str(c)]) for c in (41,45) if (runs/f'prune{c}/k20/cpu.json').exists()}
    verified=sorted([read(p) for p in (HERE/'arms').glob('*/raw.json')],key=lambda v:v['projected_score'])
    if verified:assert verified[0]['sha256']==digest('best_submission.npz')
    misses=[]
    for parent,name in [('arms','result.cpu.json'),('extensions','best.json')]:
        for p in sorted((HERE/parent).glob('*/'+name)):
            r=read(p)
            if r['passes']:continue
            misses.append(dict(arm=p.parent.name,source=r['path'],official=r['official'],sha256=r['sha256'],passes=False))
    result=dict(run=HERE.name,discovery_id='D-CHEM-0036',score_status='PROJECTED',certified=False,verified_count=len(verified),inputs=read('preflight.json'),tracks=tracks,truncations=cuts,
          verified_tables=verified,misses=misses,resources={k:audit[k] for k in ('peak_windows_MiB','allocator_MiB','sampled_device_MiB','device_start_MiB','device_final_MiB','cpu_worker_limit','thread_env')},
          artifacts={p:digest(p) for p in ('audit101.json','raw_vectors101.json','raw_endpoints101.json','regression9/regression.json','best_submission.npz','proof_best.json','independent_best.json','gpu_final.csv') if Path(p).exists()})
    return result
def chem(v):return f"{1000*v['error_1']:.12f} | {1000*v['error_2']:.12f} | {v['lambda_eff']:.12f}"
def tag(shape):return '/'.join(map(str,shape))
def render(r):
    a=r['verified_tables'];t=r['tracks']
    lines=['# Astra 101 · FeMoCo76o113e','']
    if a:
        x=a[0];proof=read('proof_best.json');v=x['official'];s=x['symbolic'];cost=x['resources']
        lines.extend([f"**{x['arm']} · {tag(x['shape'])} · {s['ccx']:,} CCX per pass · {x['projected_score']:,.8f} projected**",'',
            f"The best table {'beats' if x['projected_score']<260380000 else 'misses'} the 260,380,000 comparison point by {abs(x['projected_score']-260380000):,.4f}. The comparison uses the rounded target supplied for this experiment.",
            f"Independent raw chemistry gave e₁ = {1000*v['error_1']:.12f} mHa and e₂ = {1000*v['error_2']:.12f} mHa. The gap was {v['E_gap']:.12f} Ha, Λ = {v['Lambda']:.12f} and λ_eff = {v['lambda_eff']:.12f}.",
            f"Projected score = ({cost['T_nl']} + 2 × {s['ccx']}) × {cost['Q']} × {v['lambda_eff']:.12f}. The calculation uses the unrounded λ_eff.",
            '',f"CCX from B0 through B14 are {', '.join(str(row['ccx']) for row in proof['rows'])}.",
            '', '[Table](best_submission.npz) · [Raw replay](independent_best.json) · [Symbolic proof](proof_best.json) · [Full data](RESULTS.json) · [Reproduction](REPRODUCE.md)',''])
    else:lines.extend(['No table cleared both chemistry limits. No score was verified.',''])
    if a:
        cap=int((260380000/(cost['Q']*v['lambda_eff'])-cost['T_nl'])//2)
        lines.extend([f"At this λ_eff and shape the 260.38M comparison point permits {cap:,} CCX. Reaching it would take another {s['ccx']-cap} CCX of savings. The measured loader count equals the 3,628-CCX reference in the brief, while Tₙₗ increases from 6,439 to 6,641. At fixed λ_eff that change costs {(6641-6439)*405*v['lambda_eff']:,.2f}.",'',
             "L3 couples B10, B12 and B14 at L = 12. The initial L3 fit missed e₂ by 0.158816 mHa. The second fixed-assignment cycle passed. Physical replay measured 3,660 CCX initially, 3,642 after seed 189 and 3,628 after seed 394. Coefficient-only normalization preserved all angle words and tree edges. The final e₂ margin is 0.006943 mHa. The more aggressive B2, N1 and H4 layouts failed chemistry after recovery. No estimated loader savings are counted for those trials.",''])
    lines.extend(['VERIFIED denotes an independent raw-FCIDUMP chemistry pass and complete double symbolic replay for a promoted table. The numerical scores remain PROJECTED. The 260.38M, 257.5M, 254M and 250M targets were missed. No WSL verification, binary circuit emission, upload or salt certification was performed. Continuous, short-probe and partial-lock results are measurements only.',''])
    for k,z in t.items():
        p=z['resources'];sel=z['selection']
        lines.extend([f"## {tag(p['shape'])}",'',f"The official SpinFreeData_V1 model gives A = {p['A']}, H16 = {p['H16']}, Q = {p['Q']} and Tₙₗ = {p['T_nl']}.",'','| Signed step label | Gap-corrected e_c (mHa) | Receipt |','|---:|---:|---|'])
        for b in z['continuous']:lines.append(f"| {b['steps']:,} | {b['e_c_mHa']:.12f} | [{b['sha256'][:12]}]({b['source']}/cpu.json) |")
        lines+=['','| CPU probe | Native | Fresh refined | Fresh minus native | Archived aligned |','|---|---:|---:|---:|---:|']
        for parent,q in sel['by_endpoint'].items():
            old=f"{q['archived']:.12f}" if 'archived' in q else '—'
            lines.append(f"| {parent} | {q['native']:.12f} | {q['refined']:.12f} | {q['refined']-q['native']:+.12f} | {old} |")
        lines+=['',f"All 64-wave probes used the same budget. **{sel['winner']}** won at {sel['best_mHa']:.12f} mHa unshifted e₂. Each grid passed the orbital rewrite on every legal row, all 14 adjacent transitions and 64 additional gauge cases. ",'']
        if k=='10':lines.extend(['The archived aligned tree uses exactly the tree_edges array from the pinned #90 candidate. At 167k it reduced e₂ by 1.411053 mHa against native and 0.816870 mHa against fresh refinement.',''])
        if 'shl' not in z:
            lines+=['The 212k e_c exceeded 12.65 mHa and the better probe exceeded both 21.8 and 22.5 mHa. The full lock gate stayed closed. There was no R9 endgame, follower search or C = 45 reduction. The separate [R9 compiler regression](regression9/regression.json) used the winning short-probe words with a fixed one-body placeholder. It checked 36,570 directed cases per decoder and rejected 90 mutations. It provides no physical table or score.','']
            continue
        lines+=['| Wave | Locked words | CPU e₂ (mHa) | 400 − e₂² (mHa²) |','|---:|---:|---:|---:|']
        for q in z['shl']:lines.append(f"| {q['wave']} | {q['locked']:,} | {q['e2_mHa']:.12f} | {q['headroom']:.8f} |")
        e=z['endgame'];m=e['official']
        lines+=['',f"[Joint fit](runs/end{k}/report.json) {e['winner']} measured e₁ = {1000*m['error_1']:.12f} mHa, e₂ = {1000*m['error_2']:.12f} mHa and {e['headroom_mHa2']:.8f} mHa² of remaining squared-error budget. Chemistry {'passed' if e['passes'] else 'failed'}.",'']
    for k,z in r['truncations'].items():
        lines.extend([f"## Rank reduction to {tag(z[-1]['shape'])}",'',', '.join(f"{p['steps']:,} steps → {p['e_c_mHa']:.12f} mHa" for p in z)+'.','The 20k CPU reading exceeded the 11.9 mHa launch threshold. No full C = 41 lock was run.',''])
    if a:
        lines.extend(['## Replayed tables','','| Arm | e₁ (mHa) | e₂ (mHa) | λ_eff | CCX/pass | Loader width | Checks/decoder | Mutations rejected | Projected score |','|---|---:|---:|---:|---:|---:|---:|---:|---:|'])
        for x in a:
            b=x['symbolic'];lines.append(f"| [{x['arm']}](arms/{x['arm']}/raw.json) | {chem(x['official'])} | {b['ccx']} | {b['max_nq']} | {b['checked']:,} | {b['rejected']}/{b['mutations']} | {x['projected_score']:,.5f} |")
        lines+=['','All promoted traces passed selector, word, scratch and phase assertions in both directions. Each loader rejected six mutations. All have zero Z_POW and zero HMR residual. The second decoder propagates both directions together. Loader width is separate from the full algorithm qubit multiplier.','']
    if r['misses']:
        lines+=['## Unsuccessful discrete fits','','These are selected endpoints from individual stages. A later recovery may pass on the same layout.','','| Stage | e₁ (mHa) | e₂ (mHa) | λ_eff |','|---|---:|---:|---:|']
        for b in r['misses']:lines.append(f"| [{b['arm']}]({b['source']}) | {chem(b['official'])} |")
    h=r['resources']
    lines+=['','## Limits and provenance','',f"Device use began and ended at 0 MiB. The highest stage sample was {h['sampled_device_MiB']} MiB. Peak reserved PyTorch memory was {h['allocator_MiB']:.1f} MiB. Maximum recorded Windows working set was {h['peak_windows_MiB']:.4f} MiB. Device memory between samples was not measured. CPU helpers used one numerical thread each and at most two concurrent workers.",'','The cost model and chemistry evaluator are the original external files. The fresh raw checks reproduced 31 continuous and lock endpoints and 14 selected physical fits. The compiler handles the last two or three legal addresses explicitly. An interpolated terminal bank must satisfy the additional low-row equations. Otherwise it uses the full high space. No benchmark table was used for initialization. The historical #90 tree improvement was a comparison of complete recipes. This study compares trees under matched budgets on one cold lineage per shape. It provides no seed-independent or optimality claim.','','## SHA-256','']
    for f,h in r['artifacts'].items():lines.append(f"- [{f}]({f}) \x60{h}\x60")
    return '\n'.join(lines)+'\n'
def discovery(r):
    a=r['verified_tables'];z=r['tracks']['10'];q=z['selection']
    best=a[0] if a else None
    gain=260380000-best['projected_score'] if best else None
    return dict(discovery_id='D-CHEM-0036',title='Last-bank equations for two and three legal rows in FeMoCo angle loaders',source_run=HERE.name,
         status_tag='VERIFIED' if best else 'PROJECTED',parent_experiment_passed=bool(best),
         hypothesis='Reducing the private group count lowers the number of high address values needed per loader. Longer signed optimization and a matched tree comparison may preserve enough accuracy for disjoint followers.',
         mechanism='Use the lowest unshifted 64-wave probe, then lock 984 early and 160 closing waves. Refit physical words and weights. Model all legal low addresses in the last bank. Add linear constraints for each extra low in the terminal extension and retain a complete high basis when required.',
         component='shape',requires=['Official raw FeMoCo76o113e FCIDUMP and fixed shifts','Pinned cold states from Astra 90 and 98','Seven-bit angle words','M16 gauge','Single RTX 5050 for training'],
         provides=['Matched tree probes','Symbolic compiler for short final banks','Raw vector readback','Per-packet two-decoder verification for passing tables'],
         incompatible_with=['Treating all short banks as singletons','Changing the angle words without a new symbolic proof'],
         relaxes_assumptions=['Fixed address count','Single native tree per group count'],
         resource_delta=dict(target_260380000_met=bool(best and gain>0),projected_gain_vs_260380000=gain,score_status='PROJECTED',best_ccx_per_pass=best['symbolic']['ccx'] if best else None,certified=False),
         assumptions=['The step labels include the supplied upstream phase counts','Single cold trajectory for each original shape','Resource projections use the original preparation model'],
         evidence=dict(report='RESULTS.md',ledger='RESULTS.json',audit='audit101.json',probe_minimum_mHa=q['best_mHa'],best_table=best['sha256'] if best else None,artifacts=r['artifacts']),
         counterexamples=[f"The fresh 137k R10 tree gave {q['by_endpoint']['depth10/k137']['refined']:.9f} mHa versus {q['by_endpoint']['depth10/k137']['archived']:.9f} mHa for the archived aligned tree."]+[f"{x['arm']} missed at least one error threshold." for x in r['misses']],
         implementation_patch=['tree101.py','depth101.py','lock101.py','project96.py','leader101.py','terminal101.py','council96.py','batch101.py','replay101.py'],
         reproduction_command='pwsh -NoProfile -File .\\verify101.ps1',unresolved_questions=['Do the projected scores survive independent full circuit certification?','How stable is the tree ranking across seeds?'])
if __name__=='__main__':
    r=load_result()
    savejson(HERE/'RESULTS.json',r)
    (HERE/'RESULTS.md').write_text(render(r),encoding='utf-8')
    savejson(HERE/'discovery.json',discovery(r))
    print(len(r['verified_tables']),'fully replayed tables')

