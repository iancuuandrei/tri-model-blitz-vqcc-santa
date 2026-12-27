"""Explicit hardware counts; these are existence and liveness witnesses, not optimized builds.
Compute products for one truth column, use its phase, uncompute by HMR and gated Z.
For the HO width witness, swap the source and image on disjoint marker sheets.
"""
from pathlib import Path
from r2_encoder import modes
import json
from functools import lru_cache
def read(n):return json.loads(Path('r2_'+n+'.json').read_text())
N=3133452
def mc(n,Q):
    if n<=1:return 0
    if n==2:return 1
    if n*2-1<=Q:return 4*(n-2)
    assert n+2<=Q
    t=(n+1)//2
    return 2*(mc(t,Q)+mc(1+n-t,Q))
def term(n,Q):
    # After an HMR on the output wire, conditional CCZ or
    # compute the first n-2 controls into that wire, CCZ, undo.
    return mc(n,Q)+(0 if n<3 else mc(n-2,Q)+.5)
def anf(y):
    f=list(y)
    for j in range((len(f)-1).bit_length()):
        for i in range(len(f)):
            if (i>>j)&1:f[i]^=f[i^(1<<j)]
    return [i for i,t in enumerate(f) if t]
def costbit(data,n,Q):
    return sum(term(n+i.bit_count(),Q) for i in anf(data))
def head(m,s,K,Q):
    vals=[(1<<(m+1))+1+2*i for i in range(1<<m)]
    H=[(K+((d<<s)>>1))//(d<<s) for d in vals]
    rho=[(K>>s)-h*d for d,h in zip(vals,H)]
    assert K%(1<<s)==0
    # Load a Boolean column by XOR of its ANF. Choose polarity per column.
    # Descending MCX increment conditioned on that column.
    bits=m+3
    inc=sum(sum(mc(c,Q) for c in range(1,bits-i+1)) for i in range(bits))
    truth=0
    for j in range(bits):
        truth+=min(costbit([(rho[i^p]>>j)&1 for i in range(1<<m)],0,Q) for p in range(1<<m))
    return dict(increment=inc,truth=truth,products=2*(inc+truth))
def endpoint(m,s,K,Q,sh,L,R):
    # Inputs: four recovered k bits, S, v and Ylow bits. Keep both high and low.
    l=s+sh;N=1<<(m+1)
    def h(q):
        d=(1<<(m+1))+2*(q>>1)+1
        return (K+((d<<s)>>1))//(d<<s)-(q&1)
    hi=[h(i) for i in range(N)]
    B=3**L;f=R-2*L
    def ybit(j,rounding):
        if j<0:return 0
        bit=term(5,Q) if j<l else costbit([(a>>(j-l))&1 for a in hi],4,Q)
        if rounding:
            if j<=l:bit+=term(4+j,Q)
            else:bit+=costbit([int(((a+1)&((1<<(j-l))-1))==0) for a in hi],4+l,Q)
        return bit
    fine=coarse=lift=0
    for k in range(11):
        fine+=sum(ybit(j+1-k,k==0) for j in range(L,L+f))
        if k==0:
            # At k=0 qtop=0 on the entire legal interval.
            coarse+=2*sum(ybit(j+1,True) for j in range(L))
            continue
        j=R-L+1-k
        r=max(l-j,0)
        qt=[((a<<l)+(b<<(l-r)))>>j for a in hi for b in range(1<<r)]
        # qt uses r high bits of Ylow. The quotient shift never reaches any u bit.
        tr=[modes(q,L) for q in qt]
        for i in range(L):
            for target in (-1,1):
                coarse+=costbit([int(t[i]==target) for t in tr],4,Q)
                if L-i-k>=0:
                    assert L-i-k<l-r
                    coarse+=costbit([int(t[i]==0) for t in tr],5,Q)
        for j in range(3):lift+=costbit([((q+B//2)//B>>j)&1 for q in qt],4,Q)
    return dict(fine=fine,coarse=coarse,lift=lift,products=fine+coarse+lift)
def audit(name,cfg,suffix):
    tag=cfg['config']['tag'];m=int(tag[1]);L=cfg['config']['L'];Q=suffix['Q'];s=suffix['s'];sh=suffix['sh'];ks=suffix['ks']
    K=3**L<<(28-{2:3,3:4,4:6}[L])
    rule=cfg['config']['rule']
    D=ks+m+suffix['F']
    assert Q>=D+2 and D>=30
    headcost=head(m,s,K,Q)
    endcost=endpoint(m,s,K,Q,sh,L,cfg['rot'])
    ps=4-ks
    rps=0 if ps==1 else 2*read('rps')[f'm{m}sh{sh}'+rule]['products']
    if tag[0]=='d':
        front=read('cells_dd')[tag+'Q'+str(Q)]['front']['products']
    else:
        z=json.loads(Path('ledger.json').read_text())['f13']['proof']
        front=sum(z[x] for x in ('front','tripler','root3','root_low','div2','div_low'))
    marker_cost=2*N*mc(D,Q)
    T=front+marker_cost+headcost['products']+suffix['products']+rps+endcost['products']
    # Separate the paid, tested kernels from the literal fallback.
    conv=6 if L==2 else (15 if L==3 else 0)
    bare=front+suffix['products']+rps
    return dict(Q=Q,D=D,front=front,suffix=suffix['products'],rps=rps,head=headcost,end=endcost,marker=marker_cost,
        complete_T=T,complete_score=(T+cfg['cost'])*Q,rotation=cfg['cost'],conditional_encoder=conv,
        left_before_ho_head_routing={i:i/Q-(bare+conv+cfg['cost']) for i in (48000,52000,55000)})
if __name__=='__main__':
    data=read('amp');data.update(read('repair'))
    su=read('suffix_replay');su.update({k[:-3]:v for k,v in read('repair_replay').items() if k.endswith('Q34')})
    out={}
    for name in ['d4L2p2','d4L3p2','d5L2p2','d6L2p2b-1','a6L4p1b-1','a6L4p2b-2']:
        r=audit(name,data[name],su[name]);print(name,r,flush=True);out[name]=r
    out['CH']={m:head(m,26-2*m,1<<27,34) for m in (4,5,6,7)}
    print(out['CH'])
    Path('r2_bound.json').write_text(json.dumps(out,indent=2)+'\n')