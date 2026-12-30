# SPDX-License-Identifier: Apache-2.0
"""Single-thread, frozen-column contingency search for the remaining waves."""
import guard140
from common import *
import coupled as co,recover as re,math142 as alg
from table import audit,export
from shared_residue import parity
def check(q,old,layout):
    assert np.array_equal(parity(q),parity(old))
    mat=audit(q)['M16']
    for k,spec in layout.items():
        j=int(k)
        assert mat[j]<=spec[1] and len(alg.contract_general(q[:,j*5-5:j*5]^q[:,j*5:j*5+5])[4])<=spec[2]
def job(v):
    count=int(v[-2:]);bank=v.startswith('S')
    if bank:
        src=ROOT/'bank'/'layout'/('S11m18_'+str(count))/'projected.npz'
        layout={str(j):['trellis',18,15] for j in range(4,15)}
    else:
        src=ROOT/'exports'/('deepR37b9m22L15one.npz' if count==37 else 'R35b10m20L15.npz')
        j=8 if count==37 else 9
        layout=json.loads((ROOT/'receipts'/(src.stem+'.wave.json')).read_text())['layout']
    z=dict(np.load(src));old=z['angle_words'];e=z['tree_edges'];w=z['W'];o=z['H2_I']-w.sum(1)
    raw=re.rawmodel(e);raw.target=raw.M+raw.tilt*np.outer(raw.d,raw.d)
    if bank:
        q=old.copy()
    else:
        u=co.decode(old[76:],e);y=co.tensor(u,w);H=raw.base-co.unpack(o.ravel()@y)
        err,ev,U,vals,order=co.matched(H,co.decode(old[:76],e))
        g1,a1=co.chart_gradient(old[:76],e,2*vals[:,None]*(co.decode(old[:76],e)@err))
        E=y.T@y-raw.target
        gu=np.empty_like(u);mass=np.empty(len(u))
        for i in range(len(w)):
            sl=slice(127*i,127*(i+1))
            p=w[i]@y[count*i:count*(i+1)]
            mass[sl]=(p*p).sum(1)
            gu[sl]=2*(co.unpack(p@E)@u[sl,:,None])[:,:,0]
        g,amp=co.chart_gradient(old[76:],e,gu)
        g=np.vstack([g1,g])/co.STEP
        h=np.maximum(np.vstack([(vals[:,None]*a1)**2,mass[:,None]*amp**2]),1.e-24)
        del E
        car=parity(old)[:,:5]
        opts=[]
        for m in (22,20):
            for seed in [18210,52140]:
                x=alg.project_trellis_r2l(old,g,h,car,j,m,'prev_only',seed)
                assert np.array_equal(x[:,j*5:],old[:,j*5:]) and np.array_equal(x[:,:(j-1)*5],old[:,:(j-1)*5])
                check(x,old,{**layout,str(j):['trellis',m,15]})
                metrics=re.screen(raw,x,e,w,o)
                opts.append((metrics['e2_mHa']**2+.09*metrics['e1_mHa']**2,x,m,seed))
        _,q,m,seed=min(opts,key=lambda x:x[0])
        layout[str(j)]=['trellis',m,15]
    check(q,old,layout)
    locked=np.repeat(np.isin(np.arange(15),[b for k in layout for b in (int(k)-1,int(k))]),5)
    fixed=q[:,locked].copy()
    def invariant():
        assert np.array_equal(q[:,locked],fixed)
        check(q,old,layout)
    u=co.decode(q[76:],e)
    w=co.exact_refit(u,w,raw.target,7)
    key='cpu'+v
    best=(np.inf,np.inf);rows=[]
    for i,alpha in enumerate([12.,12.,24.,56.]):
        y=co.tensor(u,w);H=raw.base-co.unpack(o.ravel()@y)
        q[:76],rows1,_=co.polish_one(H,q[:76],e,rounds=8,protected=locked)
        invariant()
        o=co.absorb_one(raw,y,w,o,rows1,cut=.0196)
        w,o=co.gap_retract(raw,y,w,o)
        w,o,st=co.fit(raw,q,w,o,95 if bank else 240,alpha,2.e-7,.01978)
        invariant()
        m=re.screen(raw,q,e,w,o)
        merit=(max(20,m['e1_mHa'],m['e2_mHa']),m['e2_mHa'])
        print(key,i,m,guard140.peak_rss_bytes(),flush=True)
        rows.append(dict(metrics=m,iters=st))
        if merit<best:
            best=merit;path=export(key,q,e,w,o,'exports')
            save(ROOT/'receipts'/(key+'.wave.json'),dict(source=str(src),source_sha=sha(src),sha256=sha(path),tag=key,layout=layout,rank=audit(q)['M16'],best=dict(metrics=m,passed=best[0]==20),steps=rows,trial=dict(mode='cpu'),locked_sha=hashlib.sha256(fixed.tobytes()).hexdigest()))
        if best[0]==20 or m['e2_mHa']>24:break
if __name__=='__main__':job(sys.argv[1])
