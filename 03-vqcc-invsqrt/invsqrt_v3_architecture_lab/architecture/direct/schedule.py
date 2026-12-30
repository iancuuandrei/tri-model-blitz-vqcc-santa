"""Adaptive column grouping, with measured span increments on the rank witness.
The objective is a lower-bound proxy, never a compiled product count.
"""
from columns import *
from recurrence import chosen
from codes import vec,insert
from itertools import accumulate
def candidates():
    x=np.arange(1,65537,dtype=np.int64)
    x[512:]=np.random.default_rng(42).integers(513,N+1,len(x)-512)
    k,n,q,d,g=inputx(x)
    D,R,C,m,mx=columns(g,d,'binary',True)
    pre=[(k,4),(q&127,7),(np.ones_like(k),1),(g,15)]
    end=pre[:-1]+[(D,19)]
    all0=pre+end+R+[(m,14)]
    base={}
    for v,n in all0:
        for i in range(n):insert(base,vec((v>>i)&1))
    result=[]
    costs=[]
    for v,n in C:
        bank=base.copy()
        for i in range(n):insert(bank,vec((v>>i)&1))
        costs.append(len(bank)-len(base))
    for lim in range(2,9):
        j=0;groups=[]
        for i in range(5,-2,-1):
            n=i+17-max(2*i,0)
            opt=[(0,0,[])]
            for pos in range(1,n+1):
                opt.append(min((t+(costs[j+pos-1] if pos<n else 0),cnt+1,path+[pos-a])
                                for a,(t,cnt,path) in enumerate(opt) if 0<pos-a<=lim))
            groups.append(opt[-1][2])
            j+=n-1
        val,r,carr,sl,mx=columns(g,d,'binary',True,width_group=groups)
        assert np.array_equal(val,D)
        total=rank(all0+carr)
        bound=2*total-rank(pre)-rank(end)
        forward_only=total+len(base)-rank(pre)-rank(end)
        result.append(dict(limit=lim,groups=groups,rank=total,both=bound,forward_only=forward_only,
                           both_floor=36*(987+chosen['sol']['charge']+bound)))
        print(lim,groups,bound,forward_only,flush=True)
    (HERE/'adaptive.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
def validate(trials):
    for i in range(0,N,65536):
        x=np.arange(i+1,min(i+65536,N)+1,dtype=np.int64)
        k,n,q,d,g=inputx(x)
        ref,t=solve(g,d,**KW)
        for t in trials:
            val=columns(g,d,width_group=t['groups'])
            assert np.array_equal(val,ref)
    (HERE/'adaptive_domain.json').write_text(json.dumps(dict(inputs=N,widths=[a['limit']for a in trials],mismatches=0),indent=2)+'\n')
if __name__=='__main__':validate([t for t in candidates()if t['limit'] in (3,4,5,6)])
