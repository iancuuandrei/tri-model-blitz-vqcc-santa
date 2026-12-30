# Modified #123 for broad and strict chemistry replay with fresh parses.
# Modified by #106 from #105 for 7-bit table validation, mixed ranks and split reporting.
# SPDX-License-Identifier: Apache-2.0
# #111 strict gates and explicit zero carriers.
"""Single native CPU process. Reparse official FCIDUMP and replay every saved shape."""
from common import *
import gc
from dfthcsos.scoreinfra import costs_prepare as cp
def resources(shape,eff):
    r,b,c=shape
    g=cp.SpinFreeData_V1(N=N,R=r,B=b,C=c,chi=10,beta=7)
    a=N+r*b
    costs=[g.outer_state_prep_qubit_cost(),g.inner_state_prep_qubit_cost()]
    persistent=35+sum(int(z['persistent']) for z in costs)
    temp=max(128-35-(a-1).bit_length(),*(int(z['temporary']) for z in costs))
    Q=persistent+temp
    outer,inner,givens=int(g.outer_state_prep()),int(g.inner_state_prep()),int(g.givens_rotations())
    nl=outer+inner+givens
    def score(p):return eff*(nl+2*p)*Q
    projection={str(i):score(i) for i in [3217,3400,3450,3500,3603,3628,3638,3795,3944,4052,4070]}
    thresholds={}
    for limit in [212800000,218000000,222000000,225000000,230000000,236000000,238000000,240000000,243995920,244000000,259430000]:
        p=math.ceil(.5*(limit/eff/Q-nl))-1
        assert score(p)<limit<=score(p+1)
        thresholds[str(limit)]=dict(max_pass_ccx=p,projected_score=score(p),one_more=score(p+1))
    return dict(A=a,H8=(a+7)//8,H16=(a+15)//16,Q=Q,persistent=persistent,temporary=temp,T_nl=nl,
        outer=outer,inner=inner,givens=givens,chi=10,beta=7,J=5,width=128,scenarios=projection,thresholds=thresholds)

from table import audit,strict
def replay(file,pins,raw):
    # Every candidate is evaluated independently from read-only official inputs.
    digest=sha(file)
    z=ref.load_factorization(file)
    w=z['W']
    with np.load(file,allow_pickle=False) as archive:
        q,e=archive['angle_words'],archive['tree_edges']
        assert archive['brot']==7 and e.dtype==np.int64 and e.shape==(75,2)
    assert q.shape==(N+np.prod(w.shape[:2]),75)
    assert w.dtype==np.float64 and np.isfinite(w).all()
    u=dm.reconstruct_u_vectors(q[76:].astype(float)/64,e).reshape(z['U'].shape)
    u/=np.linalg.norm(u,axis=-1,keepdims=True)
    udiff=float(np.max(abs(z['U']-u)))
    assert udiff<1e-13
    rank=audit(q)
    assert rank['pure_columns']==75 and rank['same_lane_carriers'] and max(rank['M16']+rank['M8']+rank['active_after_carrier_cx'])<=30
    f,s,beta=fixed()
    assert all(np.array_equal(z[k],f[k]) for k in ('H1_I','Hsym_lower'))

    v=dm.evaluate_dfthc_angle_words(q,w,z['H2_I']-w.sum(1),s,beta,raw,
           brot=7,tree_edges=e,energy_upper=ref.UPPER_ENERGY)
    del raw
    m=dict(e1_mHa=1000*v['error_1'],e2_mHa=1000*v['error_2'],lambda_eff=v['lambda_eff'],E_gap=v['E_gap'],Lambda=v['Lambda'])
    ok=bool(v["gap_in_domain"] and max(m["e1_mHa"],m["e2_mHa"])<=19.96 and m["lambda_eff"]<=46.95 and m["E_gap"]>3.914898 and m["Lambda"]>49 and np.all(q>>6==(q>>5)&1))
    chemistry=bool(v['gap_in_domain'] and max(m['e1_mHa'],m['e2_mHa'])<=20 and m['lambda_eff']<47.0 and v['E_gap']>3.914898 and v['Lambda']>49)
    assert sha(file)==digest
    log('raw',name=file.name,passed=ok,**m)
    assert peak()<=850000000
    return dict(file=str(file.resolve()),sha256=digest,shape=list(w.shape),strict_pass=ok,chemistry_pass=chemistry,
        max_U_difference=udiff,official=v,metrics=m,ranks=rank,resources=resources(w.shape,v['lambda_eff']),peak=peak())
def main():
    assert 'torch' not in sys.modules and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    started=time.time()
    pins=dict(FCIDUMP=sha(ref.PACKAGED_FCIDUMP),shifts=sha(ref.PACKAGED_FIXED_SHIFTS),checker=sha(dm.__file__),parser=sha(ref.__file__),costs=sha(cp.__file__))
    assert pins==dict(FCIDUMP='e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd',shifts='7b7facf63fe35a9d9d3d00787ffdb700c863fa845fe4724d7f7c54778151cd87',checker='ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8',parser='a2d5a63191d655729e29f0fde1e85fe4630bf896a91a63bb894d8d7daf71ed39',costs='7f1e190c42fc5325f3e6689fbbef51f95b0cb12f1c828cda92b6c088e72206da')
    paths=sorted((ROOT/'checks').glob('*.npz'))
    checks=[]
    limit(680)
    raw=None
    parses=0
    import shutil
    known={d['name']:d for d in map(json.loads,Path('events.jsonl').read_text().splitlines()) if d['kind']=='endpoint'}
    prior={}
    if Path('raw_replay.json').exists():
        prev=json.loads(Path('raw_replay.json').read_text())
        if prev['inputs']==pins and prev['source']==sha(__file__):
            prior={r['sha256']:r for r in prev['checks']}
    for file in paths:
        assert file.stem in known and known[file.stem]['sha256']==sha(file)
        if sha(file) in prior:
            item=prior[sha(file)]
            if Path(item['file']).name==file.name and sha(item['file'])==sha(file):
                checks.append(item)
                continue
        if raw is None:
            raw=ref.load_reference(ref.check_fcidump())
            for value in raw.values():
                if isinstance(value,np.ndarray):value.flags.writeable=False
            parses+=1
        row=replay(file,pins,raw)
        if row['chemistry_pass']:
            dest=ROOT/'exports'/file.name
            shutil.copyfile(file,dest)
            assert sha(dest)==row['sha256']
            row['file']=str(dest)
        row.update(cpu_pid=os.getpid(),cpu_start=started,parse=parses,provenance='control' if file.stem.endswith('_import') else 'search',layout=known[file.stem].get('layout'))
        checks.append(row)
        gc.collect()
    save('raw_replay.json',dict(inputs=pins,checker='dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_angle_words',
              reference='One fresh raw official FCIDUMP parse in a CPU-only process. Immutable arrays shared between independent per-file evaluations.',pid=os.getpid(),start=started,
              seconds=time.time()-started,source=sha(__file__),peak_bytes=peak(),checks=checks))
    assert paths and len(paths)==len(known)
if __name__=='__main__':main()



