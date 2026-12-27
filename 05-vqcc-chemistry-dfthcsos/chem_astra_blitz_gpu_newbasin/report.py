# SPDX-License-Identifier: Apache-2.0
"""Assemble the measured records and create a source-only reproducibility bundle."""
import sys,json,hashlib,math,csv,zipfile,shutil
from pathlib import Path
from archive import bundle,sha
ROOT=Path.cwd()
def read(p):return json.loads(Path(p).read_text())
def write(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n')
def inspect(name):
    receipt=read(name+'.receipt.json')
    proof=read(name+'.proof.json')
    compiler=read(name+'.compile.json')
    assert sha(name+'.zip')==receipt['zip_sha256']
    with zipfile.ZipFile(name+'.zip') as z:
        assert len(z.infolist())==16 and z.testzip() is None
        for f,d in receipt['sha256'].items():
            assert sha(Path(name)/f)==hashlib.sha256(z.read('dfthcsos/'+f)).hexdigest()==d
    all_runs=[]
    for run in receipt['runs']:
        fn=name+'.'+(run['salt'] or 'default')+'.json'
        row=read(fn)
        assert sha(fn)==run['receipt_sha256']
        assert row['status']=='PASS' and row['submission_sha256']==receipt['canonical_sha256']
        assert row['resources']['angles_toffoli_per_pass']==compiler['ccx']==proof['ccx_per_pass']
        assert row['resources']['angles_qubits']==proof['width']<=128
        assert run['verify_sha256']==read('official-inputs.json')['verifiers/dfthcsos/verify.py']
        assert run['peak_rss_KiB']<=3*2**20
        all_runs.append(row)
    assert len({r['derived_seed'] for r in receipt['runs']})==3 and len(all_runs)==3
    assert all(r==all_runs[0] for r in all_runs)
    assert all(x['arbitrary_word_bits']==40 and x['addresses']==1666 and x['phase_coefficients_zero']
        and x['selection_restored'] and x['workspace_clean'] and x['word_controls']==x['z_pow']==0 for x in proof['loaders'])
    assert proof['negative_rejections']==240 and len(proof['loaders'])==15
    raw=all_runs[0]
    return dict(official=raw,three_salt_passes=len(all_runs),total_shots=receipt['total_shots'],zip_sha256=receipt['zip_sha256'],
                loader_width=proof['width'],ccx=compiler['ccx'],mixed_rank=compiler['rank'],peak_rss_KiB=max(r['peak_rss_KiB'] for r in receipt['runs']),
                negative_rejections=proof['negative_rejections'],symbolic_full_xor=len(proof['loaders']),word_controls=0,z_pow=0,
                hmr=sum(x['hmr'] for x in proof['loaders']),salts=[r['salt'] for r in receipt['runs']])
def select():
    if not Path('plain.zip').exists():
        old,new=inspect('best'),inspect('packed')
        assert new['official']['score']<old['official']['score']
        assert sha('best/submission.npz')==sha('packed/submission.npz')
        def keep(src,dst):
            p=Path(dst)
            p.mkdir(exist_ok=True)
            for f in read(src+'.receipt.json')['sha256']:
                shutil.copyfile(Path(src)/f,p/f)
            for f in list(ROOT.glob(src+'.*.json'))+[ROOT/(src+'.zip')]:
                shutil.copyfile(f,ROOT/(dst+f.name[len(src):]))
        keep('best','plain')
        inspect('plain')
        keep('packed','best')
    return inspect('best'),inspect('plain')
def frontier(data,fields):
    return [a['name'] for a in data if not any(all(b[k]<=a[k] for k in fields) and any(b[k]<a[k] for k in fields) for b in data)]
def main():
    best,plain=select()
    proof=read('best.proof.json')
    raw=best['official'];res=raw['resources']
    names=['a2','ar','b','br','br2','c','d','e']
    continuous=[read('metrics-'+s+'.json') for s in names]
    snapped=[read('metrics-'+s+'.json') for s in ['q6','q7','q8','q10']]
    trials=[read(s) for s in sorted(ROOT.glob('final-*.json'))]
    for r in trials:
        r['plain_loader_ccx_estimate']=r.pop('ccx_projection')
        r['plain_cost_estimate_before_gates']=r.pop('projected_score')
    data=read('final-par1-7.json')
    assert abs(raw['lambda_eff']-data['lambda_eff'])<1.e-7 and best['mixed_rank']==data['rank_sum']
    g0=-559.1324731485038
    floor=math.sqrt(-g0*3.914898)
    target=225000000
    def budget(Q,T,L):return math.ceil(.5*(target/(Q*L)-T))-1
    with open('grid.csv') as f:
        grid=list(csv.DictReader(f))
    valid=[r for r in grid if int(r['continuous_not_ruled_out'])]
    assert len(grid)==56304 and len(valid)==46512
    gridresult=dict(rows=len(grid),excluded_by_gram_rank=len(grid)-len(valid),necessary_rank=290,
        min_Q=min(int(r['Q']) for r in valid),max_Q=max(int(r['Q']) for r in valid),
        counts_surviving_rank_and_lower_bound_at_fixed_CCX={str(c):sum((int(r['T'])+2*c)*int(r['Q'])*floor<target for r in valid) for c in [2800,3200]},
        csv_sha256=sha('grid.csv'))
    replay=read('replay/comparison.json') if Path('replay/comparison.json').exists() else None
    if replay:
        assert replay['sha256']['best/submission.npz']==sha('replay/best/submission.npz')
    out=dict(benchmark='FeMoCo76o113e dfthcsos',task_scope='chemistry only',uploaded=False,
      target=target,hit_target=raw['score']<target,beat_supplied_243995920=raw['score']<243995920.04753435,
      sample_baseline=3355599588.3155365,speedup_vs_sample=3355599588.3155365/raw['score'],
      eligibility='Unconfirmed. Only the two official numerical inputs are required. No external trained table.',
      shape=[10,159,54],brot=8,J=5,addresses=1666,selected_training_run='par1-7',selected=best,
      direct_layout=plain,selected_npz_sha256=sha('best/submission.npz'),
      official_inputs=read('official-inputs.json'),replay=replay,
      mathematical_limits=dict(g0=g0,lambda_eff_strict_lower_bound=floor,old_shape_CCX_max_at_bound=budget(405,6422,floor),
       selected_shape_CCX_max_at_measured_lambda=budget(raw['num_qubits'],res['heuristic_toffoli'],raw['lambda_eff']),
       old_shape_lower_bound_at_3217=floor*405*(6422+2*3217)),
      resource_sweep=gridresult,continuous=continuous,quantized_nearest_onebody=snapped,quantized_polished=trials,
      continuous_frontier_e2_lambda=frontier(continuous,['error_2','lambda_eff']),
      quantized_frontier_e1_e2_lambda_rank=frontier(trials,['error_1','error_2','lambda_eff','rank_sum']))
    if Path('invariants.json').exists():
        inv=read('invariants.json')
        assert inv['checked_npz_sha256']==sha('best/submission.npz')
        assert abs(inv['packed_pair_metrics']['lambda_eff']-raw['lambda_eff'])<1e-8
        out['independent_checks']=inv
    if Path('recompile/comparison.json').exists():
        cr=read('recompile/comparison.json')
        assert cr['compiled_input_sha256']==sha('best/submission.npz')
        assert cr['zip_sha256']==best['zip_sha256'] and cr['compiled_kmb_matching']==15
        assert all(sha(s)==v for s,v in cr['sources'].items())
        out['recompilation']=cr
    write('RESULTS.json',out)
    with open('pareto.csv','w',newline='') as f:
        cols=['name','shape','brot','error_1','error_2','E_gap','Lambda','lambda_eff','pass_metrics','rank_sum','Q','T']
        writer=csv.DictWriter(f,['stage']+cols,extrasaction='ignore')
        writer.writeheader()
        for stage,rows in [('continuous',continuous),('quantized_initial_onebody',snapped),('quantized_polished',trials)]:
            for r in rows:writer.writerow(dict(stage=stage,**r))
    if Path('physics.md.in').exists():
        def table(rows,quant=False):
            lines=['| Run | R × B × C | bits | e1 mHa | e2 mHa | Λ | λ_eff | rank sum | numeric gates |',
                   '|:--|:--|--:|--:|--:|--:|--:|--:|:--|']
            for r in rows:
                lines.append('| {} | {} | {} | {:.5f} | {:.5f} | {:.5f} | {:.6f} | {} | {} |'.format(
                  r['name'],' × '.join(map(str,r['shape'])),r['brot'] or 'real',1000*r['error_1'],1000*r['error_2'],
                  r['Lambda'],r['lambda_eff'],r.get('rank_sum','—'),'pass' if r['pass_metrics'] else 'fail'))
            return '\n'.join(lines)
        updates=dict(CONT=table(continuous),SNAP=table(snapped),QAT=table(trials),SCORE=f"{raw['score']:,.6f}",
           SPEED=f"{out['speedup_vs_sample']:.5f}",RSS=str(best['peak_rss_KiB']),BUDGET=str(out['mathematical_limits']['selected_shape_CCX_max_at_measured_lambda']),
           CF=', '.join(out['continuous_frontier_e2_lambda']),QF=', '.join(out['quantized_frontier_e1_e2_lambda_rank']),
           REPLAY=('A second end-to-end native run is recorded in the attached evidence. Matching checkpoint and submission hashes covered '+str(sum(replay['sha256_matched'].values()))+' of '+str(len(replay['sha256_matched']))+' files. The generated submission NPZ '+('matched byte for byte.' if replay['sha256_matched']['best/submission.npz'] else 'differed from the original.')) if replay else 'The selected run completed. An independent native replay has not yet been verified.')
        doc=Path('physics.md.in').read_text(encoding='utf-8')
        if 'recompilation' in out:
            updates['REPLAY']+=' A clean extraction of the compiler sources regenerated all 15 KMBs from the selected NPZ and reproduced the exact bytes of best.zip.'
        for k,v in updates.items():doc=doc.replace('@@'+k+'@@',v)
        assert '@@' not in doc
        Path('PHYSICS_AND_PARETO.md').write_text(doc,encoding='utf-8')
    print('validated',best['official']['score'],best['zip_sha256'],flush=True)
    if not Path('PHYSICS_AND_PARETO.md').exists():return
    sources='LICENSE NOTICE NOTICE.astra README.md PHYSICS_AND_PARETO.md RESULTS.json raw.py dual.py fit.py runs.py regular.py second.py angles.py qat.py refine.py expand.py rescue.py squeeze.py rank.py cotrain.py one.cc onebody.py evaluate.py finalize.py generate.py rebuild.ps1 env.sh admit.sh compile_xor.py pack80.py prove.py validate.py archive.py grid.py'.split()
    docs=['grid.csv','pareto.csv','official-inputs.json','raw.log','a.log','dual.log','multi.log','reg.log','second.log','qat.log','refine.log','grow.log','rescue.log','trim.log','par.log','eval.log','finalize.log','chosen.log']
    if Path('invariants.json').exists():
        docs+=['invariants.json']
        sources+=['check_invariants.py']
    if replay:docs+=['replay/comparison.json','replay.log']
    if 'recompilation' in out:docs+=['recompile/comparison.json']
    for pat in ['best.*.json','plain.*.json','metrics-*.json','final-*.json']:docs+=sorted(x.name for x in ROOT.glob(pat))
    items=[(f,Path(f)) for f in sources]+[('evidence/'+f,Path(f)) for f in docs]
    assert len(set(m for m,p in items))==len(items)
    assert not any(m.endswith(('.npz','.npy','.zip','.kmb','.plan','.dll')) for m,p in items)
    bundle(Path('source.zip'),items)
    files=['source.zip','best.zip','RESULTS.json','PHYSICS_AND_PARETO.md','grid.csv','pareto.csv']
    Path('SHA256SUMS').write_text(''.join(f'{sha(f)}  {f}\n' for f in files))
    print('source',sha('source.zip'),len(items),'files')
if __name__=='__main__':main()
