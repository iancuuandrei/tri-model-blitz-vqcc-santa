# SPDX-License-Identifier: Apache-2.0
"""Load measurement receipts, independently check gate counts and build price curves."""
from emit127 import *
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1
from math import ceil
import platform
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def price(shape,j,lam):
    m=SpinFreeData_V1(*shape,76,10,7)
    o=m.outer_state_prep_qubit_cost();i=m.inner_state_prep_qubit_cost()
    q=o['persistent']+i['persistent']+7*j+max(o['temporary'],i['temporary'],117-7*j)
    fixed=m.outer_state_prep()+m.inner_state_prep()+m.givens_rotations()
    budget={str(t):ceil((t*1e6/(q*lam)-fixed)/2)-1 for t in (185,190,195,200)}
    return dict(shape=shape,J=j,Q=q,lambda_eff=lam,loaders=ceil(75/j),fixed=fixed,pass_limits=budget,uniform_limits={t:y//ceil(75/j) for t,y in budget.items()})
def project(m,ccx):
    p=m['loaders']*ccx
    return dict(status='PROJECTED',pass_CCX=p,score=m['Q']*m['lambda_eff']*(m['fixed']+2*p))
def collect():
    exact={p.stem:read(p) for p in Path('exact').glob('*.json')}
    chem={p.stem:read(p) for p in Path('chem').glob('*.json')}
    fits={p.stem:read(p) for p in Path('fits').glob('*.json')}
    assert len(chem)==117 and len(exact)==5 and len(fits)==15
    for name,x in chem.items():
        if x['steps']:assert sha(f'chem/{name}.npz')==x['artifact_sha']
    for name,v in exact.items():
        assert sha(v['source'])==v['source_sha']
        assert digest(np.load(f'exact/{name}_extension.npy').tobytes())==v['extension_sha']
    for name,f in fits.items():
        assert digest(np.load(f'fits/{name}.npy').tobytes())==f['hash']
    models={}
    for a,shape in [(1588,[24,63,24]),(1501,[15,95,29]),(1219,[9,127,45]),('1588c20',[24,63,20])]:
        for j in (2,3,4,5):
            lam=chem[f'{str(a)[:4]}_baseline']['original_W']['lambda_eff']
            models[f'{a}_{j}']=price(shape,j,lam)
    circuits={}
    for rec in sorted(Path('kmb').glob('*/receipt.json')):
        r=read(rec);n=r['name'];f=Path(r['path'])
        assert f.parent==rec.parent and sha(f)==r['sha256']
        expected=np.load(f.parent/'target.npy')
        assert expected.shape==(r['A'],r['J']) and digest(expected.tobytes())==r['uint8_sha']
        z,=c.load_circuits(f)
        assert z.num_qubits==r['Q']<=128 and c.circuit_costs([z])[0]==r['stats']
        ops=decode(z)
        assert sum(t[0]=='CCX' for t in ops)==r['ccx']==sum(r['categories'].values())
        assert proof(ops,expected)==r['hmr']
        for gate in ['CCX','CZ']:
            for idx,op in enumerate(ops):
                if op[0]!=gate:continue
                try:proof(ops[:idx]+ops[idx+1:],expected)
                except AssertionError as exc:
                    r['mutants']['delete_'+gate]=dict(index=idx,reason=str(exc))
                    break
            else:raise AssertionError((n,gate))
        assert all(x['two_way']==2*r['ccx'] for x in r['native']) and sum(x['shots'] for x in r['native'])==64
        assert len({x['seed'] for x in r['native']})==len(r['native'])
        assert r['errors']==r['z_pow']==0 and len(r['mutants'])>=5
        r['price_if_repeated']=project(models[str(r['A'])+'_'+str(r['J'])],r['ccx'])
        circuits[n]=r
    for a in [1588,1501]:
        prev=np.zeros((a,5),'u1')
        fit=np.load(f'fits/{a}_180.npy')
        for k in range(15):
            name=f'real_{a}_180_{k:02}'
            assert name in circuits
            prev^=np.load(f'kmb/{name}/target.npy')
            assert np.array_equal(prev,fit[:,k*5:k*5+5])
    expected_names={f'rm_{a}_{d:03}' for a in [1219,1588] for d in [55,120,150,165,175,180,220]}
    expected_names|={f'n_{a}_{j}_{r:02}' for a in [1588,1501] for j in [5,4,3] for r in [6,8,10,12,15,18]}
    expected_names|={f'n_1588_2_{r:02}' for r in [6,7,8,12]}
    expected_names|={f's_{kind}_{s}' for kind in ['prefix','edge','scattered','independent'] for s in [500,750,800,850,900]}
    missing=sorted(expected_names-set(circuits))
    if missing and '--partial' not in sys.argv:raise RuntimeError(missing)
    summary=dict(verified=len(circuits),total_shots=sum(v['shots_total'] for v in circuits.values()),mutations=sum(len(v['mutants']) for v in circuits.values()),native_mutations=sum(sum(k.startswith('native') for k in v['mutants']) for v in circuits.values()),max_Q=max(v['Q'] for v in circuits.values()),peak_simulation=max(v['peak'] for v in circuits.values()),peak_chemistry=max(v['rss'] for v in chem.values()),max_peak=max([peak()]+[v['rss'] for v in chem.values()]+[v['peak'] for v in circuits.values()]+[v['peak'] for v in exact.values()]+[v['peak'] for v in fits.values()]),OS_hard_cap=high.value,missing=missing)
    meta=dict(python=sys.version,numpy=np.__version__,platform=platform.system(),sha256={str(x):sha(x) for x in [D/'M.npy',D/'context.npz',OFF/'dfthcsos/scoreinfra/dfthc_math.py',Path(km.__file__),Path(c.__file__),OFF/'dfthcsos/scoreinfra/costs_prepare.py',*sorted(Path('.').glob('*.py'))]})
    answer=dict(summary=summary,verdict=dict(shared='REVISE compiler GO, chemistry KILL on tested fits',sparse='REVISE, GO only on concentrated supports or genuinely narrow rank',completion='KILL as a standalone solution, including J2'),verification='Unmodified native recover_words_from_circuits. 64 independent shots per address per direction, isolated zero-to-delta. Formal arbitrary-word and branch check. Costs are exact for the listed KMBs. All repeated-pass prices use frozen baseline normalization.',chemistry_method='Packed FP64 M.npy, exact conditional PSD block solves, finite alternating sweeps, least squares offset, preserved bit6 XOR bit5. Neither globally optimal fits nor official FCIDUMP replays.',metadata=meta,models=models,exact=exact,fits=fits,chemistry=chem,circuits=circuits)
    if Path('bounds.json').exists():
        answer['bounds']=read('bounds.json')
        summary['max_peak']=max(summary['max_peak'],max(x['peak'] for x in answer['bounds'].values()))
    print(summary,flush=True)
    save('results.json' if not missing else 'partial.json',answer)
    return answer
if __name__=='__main__':collect()
