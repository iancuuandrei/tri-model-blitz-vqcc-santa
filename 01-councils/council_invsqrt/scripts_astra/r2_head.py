"""Price the same rounded modular head in both chairs' notation. Two free wires.
Generic per-bit lookup reversible direction controlled by the function of v only.
"""
from r2_bound import *
from r2_encoder import quadratic,check
import sys
sys.path.insert(0,r'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35')
from core import Tape,ONE,plus
from itertools import combinations
def frame(values,m):
    best=10**9;ans=None
    for pol in range(1<<m):
        terms=anf([int(values[i^pol]) for i in range(1<<m)])
        def go(terms,n,gates):
            nonlocal best,ans
            pairs=list(combinations(range(n),2))
            ts=[0]+[1<<b for b in range(n)]+[(1<<i)|(1<<j) for i,j in pairs]
            q=quadratic(sum(1<<i for i,t in enumerate(ts) if t in terms),n,pairs)
            high=[t for t in terms if t.bit_count()>2]
            cost=len(gates)+len(q[1])+sum(mc(t.bit_count(),34) for t in high)
            if cost<best:
                best=cost;ans=dict(pol=pol,gates=gates,quadratic=q,other=high,cost=cost)
            if len(gates)==2 or not high:return
            for i,j in pairs:
                mask=(1<<i)|(1<<j)
                if any((t&mask)==mask for t in high):
                    go([(t^mask)^(1<<n) if (t&mask)==mask else t for t in terms],n+1,gates+[(i,j)])
        go(terms,m,[])
    for i,x in enumerate(values):
        z=i^ans['pol']
        for k,(a,b) in enumerate(ans['gates']):z|=((z>>a)&(z>>b)&1)<<(k+m)
        assert x==check(ans['quadratic'],z)^sum((z&t)==t for t in ans['other'])%2
    return ans
def headbill(m,K,s,Q=34):
    F=s+m+3;w=m+4
    ds=[(1<<(m+1))+1+2*i for i in range(1<<m)]
    h=[(K+((d<<s)>>1))//(d<<s) for d in ds]
    assert max(h)<1<<(m+1)
    assert K%(1<<(F-2))==0 # at most two high bits require a constant add, affine
    fr=[frame([(H>>i)&1 for H in h],m) for i in range(m+1)]
    c=Tape(Q);c.tag('MODULAR')
    c.alloc(Q-24);v=list(range(m));r=list(range(m,m+w))
    d=[ONE]+v+[ONE]
    for i in [m+1]+list(range(m,-1,-1))+[0]:plus(c,d,r[i:])
    _,_,_,fwd,rev=c.summary()[0]
    # Signed trial identity holds modulo 2^F. The shared bit at s-1 returns unchanged.
    for j,D in enumerate(ds):
        T=1-(1<<(m+1))
        for i in range(m+1):T-=(2*((h[j]>>i)&1)-1)<<i
        assert T*D==-2*h[j]*D
    extra=sum(p['cost'] for p in fr)
    return dict(m=m,s=s,F=F,shapes=[i[4:] for i in c.rows],forward=fwd,reverse=rev,frame=sum(p['cost'] for p in fr),frames=fr,products=fwd+rev+4*extra)
if __name__=='__main__':
    out={}
    for m in (4,5,6):
        variants=[(0,1<<27,26-2*m),(2,9<<25,27-2*m)]
        if m==4:variants.append((3,27<<24,19))
        if m==5:variants.append((3,27<<24,18))
        if m==6:variants.append((4,81<<22,15))
        for L,K,s in variants:
            k='m'+str(m)+'L'+str(L)
            out[k]=headbill(m,K,s)
            print(k,[out[k][x] for x in ('forward','reverse','frame','products')],flush=True)
            Path('r2_head.json').write_text(json.dumps(out,indent=2)+'\n')
