# SPDX-License-Identifier: Apache-2.0
"""Official metric receipts. All cache files come from the packaged raw reader."""
from common import *
from table_prep77 import plant_sign_gauge_16
from synth import plant,high_label,packed
import gc
BASE='submission_base_11_127_42.npz'
STRICT='submission_11_127_42_f11_strict11.npz'
A=1473
G=high_label((A+15)//16,5)
GA=G[np.arange(A)//16]
def hasharr(q):return hashlib.sha256(q.tobytes()).hexdigest()
def prepare():
    pins={str(p):sha(p) for p in (ref.check_fcidump(),ref.PACKAGED_FIXED_SHIFTS,dm.__file__,ref.__file__,
        OFFICIAL/'scoreinfra/costs_prepare.py',BASE,STRICT,'tree_max_followers.npy')}
    assert pins[BASE]=='ac707f3362cba4b8c776768c94f826ea0cfb1e690c266dc840ebb53f0a3419f6'
    raw=ref.load_reference(ref.check_fcidump())
    s,b=shifts()
    np.save('cache/tei.npy',raw['tei'])
    np.savez('cache/meta.npz',**{k:v for k,v in raw.items() if k!='tei'})
    np.save('cache/base.npy',raw['h1_thc']-0.5*raw['electrons']*s+b*np.eye(N))
    m=np.empty((len(I),len(I)))
    for r,(i,j) in enumerate(zip(I,J)):m[r]=raw['tei'][i,j,I,J]*sc[r]*sc
    del raw
    gc.collect()
    h=pack(s);v=pack(np.eye(N))
    for r in range(len(I)):m[r]+=.5*(h[r]*v+v[r]*h)
    np.save('cache/M.npy',m)
    del m
    save('cache/prep.json',dict(inputs=pins,cache={str(p):sha(p) for p in Path('cache').glob('*.np*')},peak=check()))
def rawref():
    h=json.loads(Path('cache/prep.json').read_text())
    for p,d in {**h['inputs'],**h['cache']}.items():assert sha(p)==d,p
    v=dict(np.load('cache/meta.npz'))
    for k in ('electrons','ecore','orbitals'): v[k]=v[k].item()
    v['tei']=np.load('cache/tei.npy',mmap_mode='r')
    return v
def store_table(name,q,e,w,o):
    assert q.dtype==np.uint8 and np.max(q)<128
    np.savez(name,angle_words=q,tree_edges=e,U=decode(q[N:],e).reshape(*w.shape[:2],N),
             W=w,H2_I=o+w.sum(1),**ref.load_fixed_shifts())
def passed(v):
    return bool(v['gap_in_domain'] and 3.914898<v['E_gap']<=2*v['Lambda'] and v['Lambda']>49 and
                max(v['error_1'],v['error_2'])<=.020 and v['lambda_eff']<=46.94)
def evaluate(name,raw):
    f=Path(name)
    z=dict(np.load(name,allow_pickle=False))
    q,e=z['angle_words'],z['tree_edges']
    x=ref.load_factorization(name)
    w=x['W'];o=x['H2_I']-w.sum(1)
    assert max(abs((decode(q[N:],e)-x['U'].reshape(-1,N)).ravel()))<1e-13
    for k,val in ref.load_fixed_shifts().items():assert np.array_equal(x[k],val)
    v=dm.evaluate_dfthc_angle_words(q,w,o,*shifts(),raw,brot=7,tree_edges=e,energy_upper=ref.UPPER_ENERGY)
    result=dict(archive=str(f),sha256=sha(f),angle_sha256=hasharr(q),official=v,passed=passed(v),
        evaluator=dm.evaluate_dfthc_angle_words.__module__+'.evaluate_dfthc_angle_words',peak=rss(),pid=os.getpid())
    assert result['peak']<450_000_000 and 'torch' not in sys.modules
    save('receipts/'+f.stem+'.json',result)
    print(f.stem,v,result['peak'],flush=True)
    return result
def calibrate(raw):
    z=dict(np.load(BASE))
    q,e,w=z['angle_words'],z['tree_edges'],z['W']
    o=z['H2_I']-w.sum(1)
    masks=[packed(g) for g in G.T]
    x,u=plant_sign_gauge_16(q,e,masks);x=x.astype('u1')
    assert np.array_equal(plant(q,e,GA),x)
    assert np.array_equal(plant(x,e,GA*0),q)
    orig=decode(q,e)
    flips=(np.sum(orig*u,axis=1)<0)
    err=np.max(abs(orig-u*(1-2*flips[:,None])))
    assert err<1.e-13
    store_table('tables/gauge.npz',x,e,w,o)
    rng=np.random.default_rng(82)
    per=np.stack([rng.permutation(127) for _ in range(11)])
    idx=np.r_[rng.permutation(76),76+(np.arange(11)[:,None]*127+per).ravel()]
    a=plant(q[idx],e,GA)
    store_table('tables/perm.npz',a,e,w[np.arange(11)[:,None],per],o)
    b,d,p=[evaluate(k,raw)['official'] for k in [BASE,'tables/gauge.npz','tables/perm.npz']]
    for v in (d,p):
        for k in b: assert abs(float(b[k])-float(v[k]))<1e-9,(k,b[k],v[k])
    strict=evaluate(STRICT,raw)
    save('results/symmetry.json',dict(base=b,gauge=d,permutation=p,masks=masks,seed=6174,strict=strict,
        canonical_roundtrip=True,flips=int(flips.sum()),max_norm_component_error=err,peak=check()))
if __name__=='__main__':
    if sys.argv[1]=='prep':prepare()
    else:
        raw=rawref()
        if sys.argv[1]=='controls':calibrate(raw)
        else:
            for name in sys.argv[1:]:evaluate(name,raw)
        check()
