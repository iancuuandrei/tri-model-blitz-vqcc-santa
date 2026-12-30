# SPDX-License-Identifier: Apache-2.0
"""A single weighted reciprocal for all moment projections and the true exit.
Only word registers here. Polynomial Euclid uses extra temporaries.
"""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'free_width_arch_08'/'chair'))
import jump2 as jt
from jump2 import *
from path35 import advance
from involution import emit as padded_emit
from align import store_row,read_row
R9=Path(__file__).resolve().parents[1]
def finish9(key,v,p):
    assert p['net_saving'] is None and not p['build']
    if '--fast' in sys.argv:return
    q=R9/'receipts'/(key+'.json')
    doc=dict(VERIFIED=v,PROJECTED=p)
    if '--replay' in sys.argv:assert read(q)==json.loads(json.dumps(doc))
    else:q.write_text(json.dumps(doc,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    print('VERIFIED',key,digest(q),flush=True)
def rem(z,p):
    return divide_one(z,p)[1] if len(z)>=len(p) else cut(z,len(p)-1)
def inv(P,B):
    # B is a unit. The input pair may have a nontrivial final scale.
    m=len(P)-1;N=P.shape[1];answer=blank(m,N)
    jobs=[(np.arange(N),P,B,homogeneous(N),blank(0,N))]
    while jobs:
        ix,a,b,u,v=jobs.pop()
        assert len(a)+len(u)==m+2
        if not len(b):
            assert len(a)==1 and a[0].all()
            answer[:,ix]=mul(v,I[a[0]])
            continue
        deg=degree(b)
        for k,sub in groups(deg):
            if k<0:raise ValueError('nonunit at positive degree')
            y=b[:k+1,sub];x=a[:,sub]
            q,r=divide_one(x,y)
            h=prod(q,u[:,sub])
            if len(v):h[:len(v)]^=v[:,sub]
            jobs.append((ix[sub],y,r,h,cut(u[:,sub],len(h)-1)))
    return answer
def psi(p,y,offset=None):
    """Terminal when offset None. Otherwise weight X^offset plus a CRT completion."""
    if offset is None:
        return inv(p,rem(prod(lift(p[1::2]),y),p))
    l=first(p)
    v=inv(p,y)
    z=rem(sh(v,offset),p)
    # P=X^l G. For l>0 add G(V mod X^l) to preserve all l degrees.
    for r in np.unique(l[l>0]):
        i=l==r
        z[:,i]^=prod(p[r:,i],v[:r,i])
    return z
def project(P,Z,e,old,back):
    # Only the packed row Z=psi(P,B,n), current residual e and four T words.
    m=len(Z);z=Z.copy()
    if len(e):z^=rem(sh(e[::-1],m),P)
    l=first(P)
    for r in np.unique(l[l>0]):
        i=l==r;G=P[r:,i]
        tail=ag.solve(z[:r,i],G,int(r))
        z[:,i]^=prod(G,tail)
        assert not z[:r,i].any()
    w=cut(z[::-1],4)
    if back:return ag.solve(old^w,P[::-1],4)
    return series(P[::-1],old,4)^w
def transfer9(z,lev,k,back,stats):
    n=2*k
    for m,sel in groups(lev):
        if not m:continue
        a,b,e=ag.decode(z[:n+1,sel],m)
        P=a[::-1];B=b[::-1];size=len(a[0])
        Z=psi(P,B,n)
        if not back:
            stats['uses']+=size
            stats['defective']+=pop(P[0]==0)
            stats['scaled_or_unscaled_partial']+=int(m<k)*size
            stats['pending_nonzero']+=pop(e.any(axis=0))
        v=z[n+1:n+5,sel]
        z[n+1:n+5,sel]=project(P,Z,e,v,back)
        # No history in this inverse. The recovered B is used as actual data.
        actual=psi(P,Z,n)
        eq(actual,B)
        z[:n+1,sel]=ag.encode(a,actual[::-1],e)
def emit9(z):
    # No public padding polynomial, only zero-extension of coefficient vectors.
    out=np.zeros_like(z)
    for m,sel in groups(degree_code(z[1:])):
        a,b,e=ag.decode(z[:,sel],m);assert not e.any()
        P=a[::-1]
        out[:m+1,sel]=P
        if m:out[36:36+m,sel]=psi(P,b[::-1])
    return out
def recover9(out):
    mvec=degree(out[:36])
    assert (mvec>=0).all()
    z=np.zeros_like(out)
    for m,sel in groups(mvec):
        P=out[:m+1,sel]
        assert not out[36+m:,sel].any()
        b=psi(P,out[36:36+m,sel])[::-1] if m else P[:0]
        z[:2*m+1,sel]=ag.encode(P[::-1],b,b[:0])
    return z,mvec
def check_z(z,lev,k):
    n=len(lev);no=np.zeros(n,bool);layout=list(range(71))
    x=store_row(z.T,lev,no,k,layout,layout)
    dec,degree_out=read_row(x,no,k,layout,layout,k)
    eq(dec,z.T);eq(degree_out,lev)
    return dec.T,degree_out
def support(t,old):
    for k,i in groups(degree(t[:36])):
        P=t[:k+1,i];K=t[36:36+k,i]
        if k:
            eq(rem(old[36:,i],P),K)
            assert not rem(old[:36,i],P).any()
            # D=F P, with F nonzero on every nonzero field point.
            eq(old[:36,i],prod(end.F[k],P))
        else:assert not old[36:,i].any()
def go(S,stats):
    z=np.vstack((homogeneous(S.shape[1]),S))
    lev=np.zeros(S.shape[1],np.int32)
    advance(z,lev,0,9,False,stats)
    for k in range(9,35,2):
        z,lev=check_z(z,lev,k)
        transfer9(z,lev,k,False,stats)
        jt.two(z[:2*k+5],lev,k,False,stats)
    out=emit9(z)
    base=padded_emit(z)
    support(out,base)
    y,deg=recover9(out)
    eq(y,z);eq(deg,lev)
    for k in range(33,8,-2):
        jt.two(y[:2*k+5],deg,k,True,stats)
        transfer9(y,deg,k,True,stats)
        y,deg=check_z(y,deg,k)
    advance(y,deg,0,9,True,stats)
    assert not deg.any() and (y[0]==1).all()
    eq(y[1:],S)
    return base,out,y[1:]
def synthetic():
    # Every possible X-adic defect, including the pure power, at every cut.
    count=0;bad=0;max_defect=0
    rng=np.random.default_rng(99809)
    for k in range(9,35,2):
        for m in {1,k//2,k}:
            n=2*k
            P=blank(m+1,m+1)
            for l in range(m+1):
                P[l,l]=1
                if l<m:P[m,l]=1
            B=blank(m,m+1);B[0]=rng.integers(1,4096,size=m+1)
            e=blank(n-2*m,m+1)
            if k>m:e[k-m:]=rng.integers(0,4096,size=(k-m,m+1))
            t=rng.integers(0,4096,size=(4,m+1),dtype=np.int32)
            Z=psi(P,B,n);eq(psi(P,Z,n),B)
            y=project(P,Z,e,t,False)
            eq(project(P,Z,e,y,True),t)
            v=blank(m,m+1);v[0]=I[B[0]]
            r=ag.solve(np.vstack((v[::-1],blank(m,m+1),e)),P[::-1],n)
            eq(series(P[::-1],np.vstack((r,t)),n+4)[n:],y)
            count+=len(t[0]);bad+=m;max_defect=max(max_defect,m)
    return dict(cases=count,positive_defect=bad,max_defect=max_defect)
def main():
    check7()
    fast='--fast' in sys.argv
    out={}
    for name in ('historical','directed','weighted'):
        src=data6()[COHORTS[name]]
        if fast:src=src[-32:]
        stats=collections.Counter();h=Hs('D_K','raw','emitted')
        for pos,b in pieces(src,4096):
            t,w,x=go(b[:70],stats)
            for field,value in zip(h.values(),(t,x,w)):field.update(canonical_bytes(value))
        hashes=hexes(h)
        if not fast:
            old=rec8('jump2')['VERIFIED']['cohorts'][name]
            assert hashes['D_K']==old['hashes']['D_K'] and hashes['raw']==old['hashes']['raw_S']
            for key,v in old['stats'].items():assert stats[key]==v,(key,stats[key],v)
        out[name]=dict(total=len(src),stats=dict(stats),hashes=hashes,failed=0)
        print('VERIFIED',name,len(src),stats['uses'],stats['defective'],hashes['D_K'],flush=True)
    tests=synthetic()
    print('VERIFIED',tests,flush=True)
    finish9('unified',dict(cohorts=out,defect_stress=tests,scope='Reversible word reference. Current 71-word boundary and direct primitive for both uses.'),
        dict(gate_T=None,HMR=None,peak_Q=None,full_T=None,new_score=None,net_saving=None,build=False,
             missing=['efficient weighted reciprocal','routing at every degree','joint physical implementation','HMR','classical controls','Chien']))
if __name__=='__main__':main()
