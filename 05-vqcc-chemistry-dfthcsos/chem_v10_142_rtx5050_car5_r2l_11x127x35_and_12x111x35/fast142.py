# SPDX-License-Identifier: Apache-2.0
"""Accelerate 1-body search by #139 native within-chart annealing before exact polishing."""
from repair142 import *
from onebody_residue import evaluate as ev1
import repair142
from snap132 import snap_h2i_manifold
_native=ct.CDLL(str(ROOT/'local139.dll'))
_polish=co.polish_one
def polish(h,q,edges,rounds=10,protected=None):
    if protected is None:return _polish(h,q,edges,rounds)
    if protected.all():
        rows=co.decode(q,edges)
        return q,rows,np.linalg.norm(co.matched(h,rows)[0])
    d=np.ascontiguousarray(-protected.astype('i4'))
    b=np.ascontiguousarray(edges,'i4')
    H=np.ascontiguousarray(h,'f8')
    center=parity(q).astype(int)*64
    best=q.copy()
    f,ev,_=ev1(q,edges,H)
    def step(a,tmp,n,pairs,seed):
        V=np.ascontiguousarray(ev,'f8')
        _native.anneal(*(ct.c_void_p(x.ctypes.data) for x in (a,b,d,V,H)),n,pairs,ct.c_double(tmp),ct.c_double(tmp*.008),ct.c_uint64(seed),7)
    for k,temp in enumerate((0.,1.4e-7,3e-8)):
        a=np.ascontiguousarray(center+((best.astype(int)-center+64)%128-64),'i4')
        if temp:step(a,temp,65,58,1160+k)
        step(a,0.,26,130,1100+k)
        trial=(a%128).astype('u1')
        assert np.array_equal(parity(trial),parity(q)) and np.array_equal(trial[:,protected],q[:,protected])
        val,v,_=ev1(trial,edges,H)
        if val<f:f,ev,best=val,v,trial
        if f<=.01935:break
    return _polish(h,best,edges,min(2,rounds),protected)
def short_snap(raw,q,e,u,w,o,locked,cycles):
    before=ev1(q[:76],e,raw.base-co.unpack(o.ravel()@co.tensor(u,w)))[0]
    if before<.01996:return q,o,[]
    alt,s=snap_h2i_manifold(co.decode(q[:76],e),u,w,o,raw.base,raw.g0,gap_target=3.91491205,max_iter=18)
    if s['end_e1_mHa']<before*1000 and s['E_gap']>3.914898:o=alt
    H=raw.base-co.unpack(o.ravel()@co.tensor(u,w))
    q[:76],_,_=polish(H,q[:76],e,protected=locked)
    return q,o,[s]
def activate():
    co.polish_one=polish
    repair142.monotone=short_snap
def report(src):
    return json.loads(Path('receipts/'+src.stem+'.wave.json').read_text())
def success(src):
    return report(src)['best']['passed']
def best14(track):
    options=[Path('exports/'+x.name.removesuffix('.wave.json')+'.npz') for x in Path('receipts').glob(f't{track}_b14_*.wave.json')]
    winners=[s for s in options if success(s)]
    assert winners,options
    return min(winners,key=lambda s: report(s)['best']['metrics']['e2_mHa']**2-.30*(274-report(s)['projection']['ccx'][14]))
def done(max_s=2800):
    return clock()-start>=max_s or Path('halt').exists()
def test(p,src,layout,j,spec,tag,seed=4100,allowrelax=True,pt=None):
    if Path('receipts/'+tag+'.wave.json').exists():
        out=Path('exports/'+tag+'.npz')
        rec=report(out)
        assert rec['source_sha']==sha(src)
    else:
        if pt is None:pt=scan(p,src,layout,j,[spec],seed)[0]
        q,info=pt
        new={**layout,j:spec}
        out,rec=repair(p,src,new,q,tag,info,cycles=2,iters=110)
    m=rec['best']['metrics']
    if allowrelax and not rec['best']['passed'] and 20<m['e2_mHa']<=22 and j>1 and not done():
        tag+='_prefix'
        if Path('receipts/'+tag+'.wave.json').exists():return Path('exports/'+tag+'.npz')
        new={**layout,j:spec}
        q=load(out)[0]
        return repair(p,out,new,q,tag,dict(src=out.stem,mode='relax'),relax=True,cycles=2,iters=140)[0]
    return out
def chain(p,src,prior,key,j,limit):
    layout=prior(src)
    for m in (16,20):
        if done(limit):break
        spec=('trellis',m,15)
        out=test(p,src,layout,j,spec,f'{key}_b{j}_m{m}')
        if success(out):return out
    return None
def even(p,src,prior,key,j,limit):
    layout=prior(src)
    if done(limit):return
    if j in (12,10):
        opts=scan(p,src,layout,j,[('coset',16,L) for L in (13,14,12)])
        # Every soft candidate is screened in physical space. Fit the best credible one.
        q,info=min(opts,key=lambda x:x[1]['metrics']['e2_mHa']**2+.018*x[1]['metrics']['e1_mHa']**2)
        if info['metrics']['e2_mHa']<26:
            spec=tuple(info['spec'])
            out=test(p,src,layout,j,spec,f'{key}_b{j}_L{spec[2]}',pt=(q,info))
            if success(out):return out
    return chain(p,src,prior,key,j,limit)

