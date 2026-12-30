"""What if only the bottom k bits of M are available across the cut?
These are restricted lower bounds, never projections for an implementation.
"""
from cut import *

def scan():
    x=np.arange(1,65537,dtype=np.int64)
    x[512:]=np.random.default_rng(42).integers(513,N+1,len(x)-512)
    k,n,q,d,g=inputx(x)
    D,R,C,M,_=columns(g,d,'binary',True,GROUPS)
    _,features=recover(D,d,True)
    base=[(k,4),(q&127,7),(np.ones_like(k),1)]
    pre=base+[(g,15)]
    end=base+[(D,19)]
    rows=[]
    for b in (0,8,9,10,11,12,13,14):
        extra=[(M,b)]
        left=pre+R[:7]+C+extra
        right=end+R[6:]+extra
        L=rank(left)
        T=rank(right)
        S=rank(right+features)
        lower=2*(L+T-37)-rank(pre)-rank(end)
        rows.append(dict(low_slope_bits=b,left=L,right=T,right_features=S,
                         base_cut=lower,seven_cut=lower+S-T))
    assert [r['base_cut'] for r in rows]==[360,374,376,378,380,384,388,392]
    assert all(r['seven_cut']==r['base_cut']+4 for r in rows)
    print(rows)
    (ROOT/'slope_cut.json').write_text(json.dumps(rows,indent=2)+'\n')

if __name__=='__main__':scan()

