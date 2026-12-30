# SPDX-License-Identifier: Apache-2.0
"""Verify saved trials, audit output tables and rebuild REPORT.md + receipt.json.
Reproduction commands for the expensive stages are included in REPORT.md.
"""
from limits import cpu
cpu()
from fixtures import *
from shared_residue import validate,check,parity,fit,chart,plan,depths, optimize
from onebody_residue import anneal,decode,evaluate
from schur_fast import derivatives,schur_numpy
from itertools import product
import json,platform
SPDX='# SPDX-License-Identifier: Apache-2.0'
NAMES=('100','k212','60')
STAGES=(0,20,40,70,90)

def read(path):
    return json.loads(Path(path).read_text())

def unit():
    rng=np.random.default_rng(104)
    # All carrier charts, varied shapes, including a serial tree.
    count=0
    for b in (63,79,95,127):
        n=16
        u=rng.normal(size=(b,n))
        u/=np.linalg.norm(u,axis=1,keepdims=True)
        w=rng.normal(size=(b,5))
        e=np.array([(i-1 if b==63 else rng.integers(i),i) for i in range(1,n)])
        v,D=derivatives(u,e)
        s=schur_numpy(v,w,D,eps=1.e-10).clip(min=0)
        car=(np.arange(b)[:,None]>>np.arange(5))&1
        lev=plan(15,15,[1,2])
        result=optimize(u,e,s,car,lev,passes=1)
        assert result['after']<=result['before']
        x,a,mid=chart(u,result['edges'],car)
        assert np.min(np.abs((u*decode(x+mid,result['edges'])).sum(1)))>1.-1.e-11
        q,res,loss=fit(x,a,mid,lev)
        check(q,lev,car)
        # Exhaust all 4^5 residues on one row using explicit legal word lists.
        options=np.arange(-32,32)
        d=depths(lev,15)
        cost=np.zeros((5,4))
        for j in range(15):
            for r in range(4):
                ys=options[(options-r)%(1<<d[j])==0]
                cost[j%5,r]+=a[0,j]*np.min((ys-x[0,j])**2)
        brute=min(sum(cost[i,r] for i,r in enumerate(p)) for p in product(range(4),repeat=5))
        assert abs(loss[0]-brute)<1.e-11
        count+=1
    # Mutations must fail even when the carrier or the low bits alone survive.
    for bit in (1,2,64):
        bad=q.copy()
        bad[0,-1]^=bit
        try:check(bad,lev,car)
        except AssertionError:pass
        else:raise AssertionError('mutation survived')
    try:validate([[1,2],[0,1]])
    except ValueError:pass
    else:raise AssertionError('invalid ordering')
    # Native exact descent against an independently evaluated, fixed assignment.
    with np.load('one_100_7_70.npz') as z:
        q,e,car,lev=(z[k] for k in ('words','edges','carrier','levels'))
    H=np.diag(np.linspace(-.5,.4,76))
    before,ev,_=evaluate(q,e,H)
    y,_,accepted=anneal(q,e,car,lev,H,3,200,ev=ev)
    v=decode(y,e)
    after=np.linalg.norm((v.T*ev)@v-H)
    assert accepted>0 and after<before
    return dict(brute_force_rows=count,assignments_per_row=1024,mutations_rejected=3,
                fixed_assignment_before=before,fixed_assignment_after=after,accepted=accepted)

def audit():
    tests=unit()
    data=read('official.json')
    parity_report=read('parity.json')
    lm=read('torch.json')
    chains=read('chains.json')
    joint=read('joint.json')
    hashes={name:digest(path) for name,path in FILES.items()}
    for key in ('u','w','edges'):
        hashes['T212_'+key]=digest(K/f'runs/T212_refined/{key}.npy')
    for key in ('dfthc_math.py','costs_prepare.py','../verify.py'):
        hashes[key]=digest(OFFICIAL/key)
    assert hashes['dfthc_math.py']=='ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8'
    ref=read(CACHE/'receipt.json')
    for name,value in ref['arrays'].items():
        hashes[name]=digest(CACHE/(name+'.npy'))
        assert hashes[name]==value
    for test in ('synthetic','k212'):assert parity_report[test]['max_relative']<1.e-9
    assert parity_report['k212']['tested']==127*75
    assert lm['schur_k212_relative']<1.e-9 and lm['schur_synthetic_relative']<1.e-9
    assert len(lm['steps'])==2 and all(r['accepted'] and max(r['jvp_relative'],r['gradient_relative'])<1.e-6
                                      for r in lm['steps'])
    total=0
    for name in ('T212','100','60'):
        for label,info in chains[name]['checks'].items():
            f=f'chain_{name}_{label}.npz'
            assert digest(f)==info['sha256']
            with np.load(f) as z:
                e=validate(z['tree_edges'])
                q,lev,car=z['words'],z['levels'],z['carriers']
                check(q,lev,car)
                assert np.array_equal(car,car[::16][np.arange(len(q))//16])
                assert len(e)==75 and int(5*lev.sum())==int(70 if label=='mixed' else label)
                total+=int(5*lev.sum()*len(q))
    rows=[]
    for name in NAMES:
        for bits in (7,8):
            control=joint[f'{name}_{bits}']
            f=f'joint_{name}_{bits}_70.npz'
            assert digest(f)==control['sha256']
            with np.load(f) as z:
                validate(z['tree_edges'])
                check(z['angle_words'],z['levels'],z['carrier'],bits)
            for rel in STAGES:
                tag=f'{name}_{bits}_{rel}'
                r=data[tag]
                rec=read('one_'+tag+'.json')
                path='one_'+tag+'.npz'
                assert rec['sha256']==digest(path)
                with np.load(path) as z:
                    validate(z['edges'])
                    assert 5*z['levels'].sum()==rel
                    check(z['words'],z['levels'],z['carrier'],bits)
                assert abs(r['error_1']*1000-rec['e1_mHa'])<1.e-8 and r['lambda_eff']<46.95
                assert r['E_gap']>3.914898 and r['gap_in_domain']
                rows.append(dict(**r,e1_mHa=r['error_1']*1000,gate=r['error_1']<=.0195 and r['lambda_eff']<47.,
                      file=path,sha256=rec['sha256'],offset_norm=rec['offset_norm'],
                      fixed_offset_best_mHa=rec['fixed_offset_best_mHa'],seconds=rec['seconds']))
    maxima=[p['peak_bytes'] for p in rows]+[v['peak_bytes'] for v in joint.values() if isinstance(v,dict)]
    maxima.extend([lm['peak_bytes'],parity_report['k212']['peak_bytes'],peak()])
    maxima.extend(chains[n]['peak_bytes'] for n in ('T212','100','60'))
    assert max(maxima)<500000000
    return dict(license=SPDX,checker='dfthc_math.evaluate_dfthc_vectors',gate='isolated e1 <= 19.5 mHa and lambda_eff < 47',
          limits=dict(peak_bytes=max(maxima),hard_limit=data['hard_working_set_limit'],threads=1,device='cpu'),
          environment=dict(python=platform.python_version(),numpy=np.__version__,torch=lm['torch']),
          inputs=hashes,fcidump_source=ref['source'],sources={p.name:digest(p) for pattern in ('*.py','*.cpp','*.dll')
                for p in sorted(Path('.').glob(pattern))},schur=parity_report,stage_lm=lm,unit=tests,
          chains=chains,checked_relations=total,one_body=rows,unrefitted_joint_control=joint)

if __name__=='__main__':
    from report import write
    info=audit()
    Path('receipt.json').write_text(json.dumps(info,indent=2))
    write(info)
    print('Checked',info['checked_relations'],'chain bits,',len(info['one_body']),'one-body runs.')
    print('Peak bytes',info['limits']['peak_bytes'])
    for r in info['one_body']:
        if r['relations']==70:print(r['name'],r['bits'],r['e1_mHa'],r['gate'])
