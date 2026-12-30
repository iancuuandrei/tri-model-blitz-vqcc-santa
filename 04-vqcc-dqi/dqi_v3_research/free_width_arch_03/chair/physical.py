# SPDX-License-Identifier: Apache-2.0
"""Gate-level deferred row update, m=18,t=4,k=9. Normalized transfer
coefficients supplied separately, including the identity on bypass.
Correct all signs by the adjugate without divisions or point branch bits."""
from common import *
from strips import matrix,unpack,group_head,lift_rows
from cyclic import twiddles,transform
from pivot import g,xorprod,add,payprod
from chart import pack,hold,axpy,ops,equal
from functools import cache
def first_block(src,k=9,t=4,m=18):
    d=m-k;N=len(src);assert d>=2*t-1 and k>=2*t
    data=np.zeros((4*t-1+2*t+2*k,N),np.uint16)
    out=np.empty_like(data);flag=np.zeros(N,np.uint16)
    singular=0;counts=collections.Counter()
    for pos,s in pieces(src,4096):
        for ids,_,D,_,Q,E in packets(s):
            J=pos+ids;n=len(Q)
            # Supplied transfer z^t I is a true identity for the delayed
            # strips, even when disabled data are arbitrary occupied words.
            data[t-1,J]=1;data[4*t-2,J]=1
            data[4*t-1:,J]=s[:2*t+2*k,ids]
            out[:,J]=data[:,J]
            if n!=m:
                counts['other_m']+=len(ids);continue
            u,lev=group_head(D[:d+1],Q[:d],E[:2*t])
            ok=lev==d+t;counts['partial']+=pop(~ok)
            if not ok.any():continue
            I0=J[ok];flag[I0]=1
            A,B,_=unpack(u[:,ok],d+t)
            W=matrix(A,B,t);a,b,c,e=W
            assert not e[:2].any()
            poles=transform(c,k)==0
            singular+=pop(poles)
            counts['active_zero_e0']+=pop(E[0,ok]==0)
            counts['at_least_one_zero_pivot']+=pop(poles.any(axis=0))
            K=np.vstack((a[1:],b[1:],c[1:],e[2:]))
            x=np.vstack((A,D[d+1:,ok]));y=np.vstack((B,Q[d:,ok]))
            data[:,I0]=np.vstack((K,x[d+1:d+1+t],y[d:d+t],x[-k:],y[-k:]))
            # Independent ordinary full row walk for expected values.
            full,j=group_head(D[:,ok],Q[:,ok],E[:2*t,ok])
            assert (j==m+t).all()
            w,r,_=unpack(full,m+t)
            eq(w[:d+1],A[:d+1]);eq(r[:d],B[:d])
            out[:,I0]=np.vstack((K,w[d+1:d+1+t],r[d:d+t],w[-k:],r[-k:]))
    return data,out,flag,dict(counts),singular
@cache
def gaussian(k,inverse):
    # Generate a reversible word-linear transform by elimination.
    a=twiddles(k,inverse).copy()
    seq=[]
    for i in range(k):
        j=next(j for j in range(i,k) if a[j,i])
        if i!=j:
            a[[i,j]]=a[[j,i]];seq.append(('swap',i,j,0))
        c=int(a[i,i])
        if c!=1:
            a[i]=mul(a[i],I[c]);seq.append(('scale',i,i,c))
        for j in range(k):
            if i==j or not a[j,i]:continue
            c=int(a[j,i]);a[j]^=mul(a[i],c);seq.append(('add',i,j,c))
    eq(a,np.eye(k,dtype=np.int32))
    return list(reversed(seq))
def transform_gates(sim,w,inv):
    for tag,i,j,c in gaussian(len(w),inv):
        if tag=='swap':sim.swap(w[i],w[j])
        elif tag=='scale':sim.apply_linear(w[i],ops(c))
        else:axpy(sim,w[i],w[j],c)
def point(sim,w,C,t,k,idx,x,y,back):
    # Matrix at z is z^-t W(z). All nonzero evaluation points have
    # determinant exactly 1. The adjugate applies to the two new words.
    v=twiddles(k,False)[idx]
    def gather(poly):
        pairs=[(reg,int(v[(p-t)%k])) for p,reg in enumerate(poly) if isinstance(reg,list)]
        coeff=[s for _,s in pairs];regs=[r for r,_ in pairs]
        a,release=hold(sim,regs,coeff)
        def affine():
            if poly[0] is not None and not isinstance(poly[0],list):
                for i in g.bits(int(v[-t])):sim.cx(C,a[i])
        affine()
        def end():affine();release()
        return a,end
    A,B,F,G=w
    if back:A,G=G,A
    X=sim.alloc(12);Y=sim.alloc(12)
    for poly,src,dst in ((A,x,X),(B,y,X),(F,x,Y),(G,y,Y)):
        ptr,r=gather(poly)
        xorprod(sim,ptr,src,dst);r()
    sim.swap(X,x);sim.swap(Y,y)
    mx=sim.hmr(X);my=sim.hmr(Y)
    for poly,src,ms in ((G,x,mx),(B,y,mx),(F,x,my),(A,y,my)):
        ptr,r=gather(poly)
        payprod(sim,ptr,src,ms);r()
    sim.settle(mx+my)
def correction(sim,w,C,T,U,X,Y,t):
    # Form one scalar of adj(W) [X;Y] mod z^t at a time. Send the high
    # part of W times this scalar to both the wrap and the overlap.
    a,b,c,d=w
    for part,((p,q),(left,right)) in enumerate((((d,b),(a,c)),((c,a),(b,d)))):
        for i in range(1 if part==0 else 0,t):
            z=sim.alloc(12);factors=[]
            for poly,src in ((p,X),(q,Y)):
                for j,u in enumerate(poly[:i+1]):
                    if u is None:continue
                    y=src[i-j]
                    if isinstance(u,list):xorprod(sim,u,y,z)
                    else:
                        for x,h in zip(y,z):sim.ccx(C,x,h)
                    factors.append((u,y))
            for poly,s1,s2 in ((left,T,X),(right,U,Y)):
                for j in range(t-i,t+1):
                    if poly[j] is None:continue
                    out=j+i-t
                    add(sim,s1[out],s2[len(s2)-t+out])
                    xorprod(sim,z,poly[j],s1[out])
                    add(sim,s1[out],s2[len(s2)-t+out])
            ms=sim.hmr(z)
            for u,y in factors:
                if isinstance(u,list):payprod(sim,u,y,ms)
                else:
                    for m,x in zip(ms,y):sim.pay_cz(m,C,x)
            sim.settle(ms)
def program(sim,w,C,k,t,back=False):
    a=[C]+w[:t];b=[None]+w[t:2*t];c=[None]+w[2*t:3*t]
    d=[None,None]+w[3*t:4*t-1]
    T,U,X,Y=np.split(np.arange((4*t-1),len(w)),[t,2*t,2*t+k])
    T,U,X,Y=([w[i] for i in ar] for ar in (T,U,X,Y))
    Mx=a,b,c,d
    t0=sim.t_count()
    if back:correction(sim,Mx,C,T,U,X,Y,t)
    tp=sim.t_count()
    for xy in X,Y:transform_gates(sim,xy,False)
    for i in range(k):point(sim,Mx,C,t,k,i,X[i],Y[i],back)
    for xy in X,Y:transform_gates(sim,xy,True)
    P=sim.t_count()-tp
    if not back:correction(sim,Mx,C,T,U,X,Y,t)
    sim.check_clean()
    return dict(points=P,correction=sim.t_count()-t0-P)
def verify(src,k=9,t=4):
    z,out,flag,counts,zeros=first_block(src,k,t)
    n=len(flag);c=12*len(z);base=840+12*(4*t-1)+1
    control=int.from_bytes(np.packbits(flag,bitorder='little').tobytes(),'little')
    sim=g.ExactGateSim(pack(z)+[control],n,24,base)
    regs=[list(range(12*i,12*(i+1))) for i in range(len(z))]
    prev=sim.v.copy()
    f=program(sim,regs,c,k,t)
    equal(sim,regs,out);assert sim.v[c]==control
    ops1=sim.ops.copy();mids=sim.next_mid
    phase=0
    for i in range(0,c+1,7):sim.z_ext(i,sim.one);phase^=sim.v[i]
    after=sim.ops.copy()
    r=program(sim,regs,c,k,t,True)
    assert r==f and sim.v==prev and sim.phase==phase
    assert sim.t_count()==2*sum(f.values()) and sim.peak==base+24
    assert mids==24*k+12*(2*t-1) and sim.hmr_checked_lanes==n*mids*2
    assert f['points']==168*k
    return dict(rows=n,active=pop(flag>0),disabled=pop(flag==0),singular_points=zeros,subcases=counts,
        T_each=sum(f.values()),components=f,peak_Q=sim.peak,base_data=840,control_words=4*t-1,flag_bits=1,scratch=24,
        HMR_both=mids*2,HMR_checks=sim.hmr_checked_lanes,value_errors=0,phase_errors=0,dirty_scratch=0,
        forward_ops=dict(ops1),reverse_ops=dict(sim.ops-after),input_sha=fingerprint(z),output_sha=fingerprint(out),flag_sha=sha(flag))
def main():
    src=source()
    table={}
    for name,x in [('designed',extras()),('historical',src[102400:]),('weighted',small(src[:102400]))]:
        y=verify(x);table[name]=y
        print('VERIFIED point/carry',name,y['active'],y['subcases'],y['T_each'],y['peak_Q'],y['components'],flush=True)
    if '--fast' in sys.argv:return
    done3('physical',dict(scope='Physical k=9 delayed action on compressed 18 to 22 branch, normalized coefficient matrix and flag supplied. No charged matrix preparation. All disabled rows have occupied ports.',
        source_hash=sha(src),weighted=102400,historical=14,cohorts=table,HMR_checks=sum(x['HMR_checks'] for x in table.values())),
        dict(full_T=None,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
