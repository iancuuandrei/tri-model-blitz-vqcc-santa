# Astra 101. Adapted for variable shape and physical tail banks. See NOTICE.
# SPDX-License-Identifier: Apache-2.0
"""Fresh raw chemistry parse and independent double replay of the archived gate streams."""
from receipt92 import *
from orientation import pure
import shutil,gzip,hashlib
import columns93 as columns
import sym85,sym87
def replay(proof,p):
    q=np.load(p,allow_pickle=False)['angle_words'];pure(q)
    assert proof['A']==len(q) and proof['H16']==(len(q)+15)//16
    assert proof['source_sha256']==digest(p)
    assert proof['word_sha256']==hashlib.sha256(q.tobytes()).hexdigest()
    stats=[]
    for k,row in enumerate(proof['rows']):
        x,y=columns.ends(q,k)
        assert k==row['k'] and not row['fb'] and row['qhash']==proof['word_sha256']
        trace=(HERE/row['trace']).resolve()
        assert trace.is_relative_to(HERE) and digest(trace)==row['sha256']
        ops=json.loads(gzip.decompress(trace.read_bytes()))
        assert all(g[0] in ('X','CX','CCX','HMR','CZ','Z','NEG') for g in ops)
        a=sym85.verify_trace(ops,x,y)
        b=sym87.replay(ops,[sym87.packed(z) for z in x],[sym87.packed(z) for z in y])
        assert all(a[t]==row[t] for t in a) and row['secondary']==b
        assert b['checked']==a['checked']==2*len(q) and a['mutations']==a['killed']==6
        assert b['qubits']==a['nq']<=128 and a['ccx']==b['ccx']
        assert not any(b['errors'].values()) and b['z_pow']==0 and row['hmr_residual']==0
        stats.append(a)
    for k in ('ccx','checked','killed','mutations','hmr','gates'):assert proof[k]==sum(a[k] for a in stats)
    assert len(stats)==15 and proof['max_nq']==max(a['nq'] for a in stats)<=128
    assert proof['checked']==30*len(q) and proof['killed']==90 and proof['z_pow']==proof['hmr_residual']==0
    return dict(word_sha256=proof['word_sha256'],ccx=proof['ccx'],mutations=90,rejected=90,checked=30*len(q),
        max_nq=proof['max_nq'],z_pow=0,hmr_residual=0,decoders=['sym85.verify_trace','sym87.replay'])
def run(verify):
    checkenv()
    assert PINS==dict(FCIDUMP=digest(ref.PACKAGED_FCIDUMP),shifts=digest(ref.PACKAGED_FIXED_SHIFTS),checker=digest(dm.__file__),reference=digest(ref.__file__))
    inputs=ref.load_reference(ref.check_fcidump()),ref.load_fixed_shifts()
    # Reparse the selected outcomes, including every miss and original promoted table
    # before coefficient-only normalization. No failed endpoint is scored.
    endpoints=[]
    for group,pattern in [('arms','*/result.cpu.json'),('extensions','*/best.json'),('runs','end*/base.cpu.json')]:
        for f in sorted((HERE/group).glob(pattern)):
            sealed=json.loads(f.read_text())
            src=(HERE/sealed['path']).resolve()
            assert src.is_relative_to(HERE)
            actual=table(src,inputs)
            assert all(sealed[k]==actual[k] for k in ('official','passes','sha256','shape','resources'))
            endpoints.append({k:actual[k] for k in ('path','sha256','passes','official')})
    ep=HERE/'raw_endpoints101.json'
    if verify:assert json.loads(ep.read_text())['endpoints']==endpoints
    else:savejson(ep,dict(endpoints=endpoints,inputs=PINS,process=cpu_info()))
    print('Reparsed',len(endpoints),'selected fits',flush=True)
    results=[]
    for d in sorted([a for group in ('arms','development') for a in (HERE/group).glob('*/result.cpu.json')]):
        path=d.parent
        if '--only' in sys.argv and path.name!=sys.argv[sys.argv.index('--only')+1]:continue
        original=json.loads(d.read_text())
        if not original['passes']:continue
        proofpath=path/'proof.json'
        proof=json.loads(proofpath.read_text())
        p=path/'result.npz'
        more=path/'lambda/summary.json'
        if more.exists():
            alt=json.loads(more.read_text())
            assert alt['source']==original['sha256']
            if alt['best']['sha256']!=original['sha256']:
                p2=HERE/alt['best']['path']
                assert p2.parent==more.parent and all(np.array_equal(np.load(p)[k],np.load(p2)[k]) for k in ('angle_words','tree_edges'))
                p=p2;d=p.with_suffix('.cpu.json')
                original=json.loads(d.read_text())
                assert original['passes'] and original['sha256']==alt['best']['sha256']
                proof.update(origin_source_sha256=proof['source_sha256'],source_sha256=digest(p),
                    projected_score=(original['resources']['T_nl']+2*proof['ccx'])*original['resources']['Q']*original['official']['lambda_eff'])
                proofpath=more.parent/'proof.json'
                if not verify:savejson(proofpath,proof)
                else:assert proof==json.loads(proofpath.read_text())
        rec=table(p,inputs)
        assert original['sha256']==rec['sha256'] and original['official']==rec['official'] and rec['passes']
        rec['symbolic']=replay(proof,p)
        cost=rec['resources']
        assert cost['Q']==405 and cost['T_nl']==proof['T_nl'] and cost['A']==proof['A'] and cost['H16']==proof['H16'] and proof['shape']==rec['shape'] and cost['J']==5
        rec.update(status_tag='VERIFIED',reference_reparsed=True,metrics_equal_exactly=True,
            raw_FCIDUMP=str(ref.PACKAGED_FCIDUMP),initial_receipt_sha256=digest(d),proof_sha256=digest(proofpath),
            projected_score=(cost['T_nl']+2*proof['ccx'])*cost['Q']*rec['official']['lambda_eff'],
            score_status='PROJECTED',arm=path.name,cohort=path.parent.name,process=cpu_info())
        assert rec['projected_score']==proof['projected_score']
        print(path.name,rec['projected_score'],proof['ccx'],rec['official'],flush=True)
        if not verify:savejson(path/'raw.json',rec)
        results.append(rec)
    assert results
    best=min(results,key=lambda a:a['projected_score'])
    src=HERE/best['path']; target=HERE/'best_submission.npz'; trace=HERE/'proof_best.json'
    if not verify:
        shutil.copyfile(src,target)
        shutil.copyfile(src.parent/'proof.json',trace)
    assert digest(target)==best['sha256'] and digest(trace)==best['proof_sha256']
    readback=table(target,inputs)
    assert readback['passes'] and readback['official']==best['official']
    summary=dict(best,original_path=best['path'],path=target.name,process=cpu_info(),verified_on_export=True)
    if verify:
        prev=json.loads((HERE/'independent_best.json').read_text())
        assert all(prev[k]==v for k,v in summary.items() if k!='process')
        print('Raw chemistry, table, rank and symbolic traces match.')
    else:savejson(HERE/'independent_best.json',summary)
if __name__=='__main__':run('--verify' in sys.argv)


