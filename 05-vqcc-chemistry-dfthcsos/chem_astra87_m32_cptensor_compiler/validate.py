# SPDX-License-Identifier: Apache-2.0
"""Bind gate proofs to the complete evaluated arrays and independently check the fitter."""
from lab import *
import cp_solver as sol
import v8_cp_plugin as omega
import gzip
def numerics():
    rng=np.random.default_rng(1087)
    out=[]
    for s in (64,128):
        x=rng.integers(0,s,(7,4,5),dtype='u1')
        h=rng.uniform(1.e-6,1.,x.shape)
        d=rng.integers(0,s,(7,3,5),dtype='u1')
        target=sol.signed(x) if s==64 else x.astype(float)
        val,loss=omega.nearest_numpy(target,h,d,s=s)
        z=sol.common(x,h,d.transpose(1,0,2),s,np.zeros(5,'u1'))
        assert np.array_equal(val&(s-1),z)
        p=sol.prices(x[:,0],x[:,1],h[:,0],h[:,1],s)
        exact=omega._conditional(target[:,:2],h[:,:2],d[:,:1],0,s)
        assert np.allclose(p,exact,rtol=2.e-6,atol=1.e-6)
        for k in range(3):
            y=omega._conditional(target,h,d,k,s)
            test=np.take_along_axis(y,d[:,k,:,None],axis=-1).sum(dtype='f8')
            assert abs(test-loss)<1.e-6*loss
        # Compare an independent explicit enumeration at an interior node.
        i,j=3,2
        errs=[]
        for a in range(s):
            best=float('inf')
            for b in range(s):
                path=[b^int(d[i,0,j]),b,b^a,b^a^int(d[i,2,j])]
                diff=[(v+32)%64-32-target[i,r,j] if s==64 else (v-target[i,r,j]+64)%128-64 for r,v in enumerate(path)]
                score=sum(h[i,r,j]*e*e for r,e in enumerate(diff))
                best=min(best,score)
            errs.append(best)
        actual=omega._conditional(target,h,d,1,s)[i,j]
        assert np.allclose(errs,actual,rtol=1.e-6)
        out.append(dict(s=s,cost=loss,conditional_max_abs=float(np.max(abs(actual-errs)))))
    return out
def audits():
    stats=[]
    for path in sorted(Path('charts').glob('*.json')):
        c,n,M=map(int,path.stem.split('_'))
        q,e,w,o=inputs(BASE[c])
        cfg=read(path);a=cfg['chart']
        order=np.asarray(a['columns']);take=np.asarray(a['take'])
        assert np.array_equal(np.sort(take),np.arange(len(q)))
        groups=np.maximum((np.arange(len(q))-76)//127,-1)
        assert np.array_equal(groups,groups[take])
        e2=e[order];w2=w.reshape(-1,c)[take[76:]-76].reshape(w.shape)
        source=sol.replant(q[take][:,order],e2,sol.gauge(len(q),M))
        assert digest(source)==cfg['q'] and digest(e2)==cfg['edge'] and digest(w2)==cfg['W']
        head=5*(14-n)
        for kind in (sol.VARIANTS[:5] if M==32 else sol.VARIANTS[5:]):
            for budget in sol.BUDGETS:
                name=f'{c}_{n}_{kind}_{budget}'
                record=read('rows/'+name+'.json')
                q2=source.copy()
                q2[:,head:]=np.load('plans/'+name+'.npy')
                assert record['chart_sha256']==sha(path) and digest(q2)==record['table_sha256']
                assert digest(w2)==record['fitted_W'] and digest(o)==record['offset']
                proof=read('proofs/'+name+'.json')
                f=Path('plans/'+name+'.json.gz')
                assert sha(f)==record['plan_sha256']
                plans=json.loads(gzip.decompress(f.read_bytes()))
                assert len(proof['rows'])==len(plans)==n
                for k,plan in enumerate(plans):
                    row=proof['rows'][k]
                    assert row['checked']==2946 and row['qubits']<=128 and row['max_wire_bit_id']<699050
                    assert not any(row['errors'].values()) and row['z_pow']==0
                    if plan['kind']=='cp':
                        d=omega.decode_plan(plan,len(q))
                        j=head+k*5
                        assert np.array_equal(d,(q2[:,j:j+5]^q2[:,j+5:j+10])&(plan['s']-1))
                    stats.append(dict(name=name,k=k,cost=row['ccx'],h=row['hmr'],q=row['qubits'],id=row['max_wire_bit_id'],
                                      missing=row.get('paid_missing',0),delta=row['ccx']-budget))
    assert len(stats)==2*7*4*(1+2+4+8+14)
    return dict(loaders=len(stats),checks=2946*len(stats),max_q=max(r['q'] for r in stats),max_wire_bit_id=max(r['id'] for r in stats),
                max_budget_gap=max(abs(r['delta']) for r in stats),above=sum(r['delta']>0 for r in stats),
                paid_missing=sum(r['missing'] for r in stats),under=sum(r['delta']<0 for r in stats),HMR=sum(r['h'] for r in stats))
if __name__=='__main__':
    for name,pin in read('provenance.json')['inputs'].items():assert sha(name)==pin,name
    for path in Path('extras').glob('*.json'):
        record=read(path)
        if 'file' in record:assert sha(record['file'])==record['hash']
    tests=numerics()
    checks=audits()
    save('validation.json',dict(tests=tests,checks=checks,pid=os.getpid(),peak_bytes=rss()))
    print(tests,checks,rss())

