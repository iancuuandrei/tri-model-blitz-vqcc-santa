"""Exact SpinFree pricing. 'scan' counts full optimistic strict sublevel sets, no tables written.
'cell R B C beta J lambda_eff cost_per_pass [scratch]' returns the ordered ceiling vector.
'catalog beta J lambda_eff cost_per_pass target_millions' streams matching shapes as CSV to stdout.
A continuous lambda_eff or run-dependent loader cost is handled by the sublevel inequality.
"""
from raw import *
from dfthcsos.scoreinfra.costs_prepare import SpinFreeData_V1,QR
from math import ceil,log2
flo=math.sqrt(559.1324731485038*3.914898)
targets=(220,200,175,150)
def cell(R,B,C,b,J,lam=flo,cost=0,tmp=None,show=True):
    model=SpinFreeData_V1(R,B,C,76,10,b)
    op=model.outer_state_prep_qubit_cost(); ip=model.inner_state_prep_qubit_cost()
    to=model.outer_state_prep();ti=model.inner_state_prep();tr=model.givens_rotations()
    h=to+ti+tr; a=76+R*B; sa=(a-1).bit_length()
    allow=128-sa-b*J
    if tmp is None: tmp=allow
    assert min(R,B,C,b,J)>0 and 1<=b<=63 and 0<=tmp<=allow
    q=op['persistent']+ip['persistent']+J*b+max(op['temporary'],ip['temporary'],tmp)
    def score(p):return lam*(h+2*p)*q
    def lim(t):
        m=math.ceil((t*1e6/(q*lam)-h)/2)-1
        if score(m)>=t*1e6:m-=1
        if score(m+1)<t*1e6:m+=1
        return m
    k=model.find_qroam_size_to_minimize_global_temp_ancilla(ceil(log2(B))+11)
    if show:
        print((R,B,C,b,J),'A K scratch',a,ceil(75/J),allow,'kQ kT',k,min(k,B.bit_length()-1),
              'Q T',q,h,(to,ti,tr),'p t',op['persistent']+ip['persistent'],op['temporary'],ip['temporary'],
              'limits',*[lim(t) for t in targets],'score',score(cost),'at',lam,cost)
    return h,q,k,op['temporary'],ip['temporary']
def lg(x):
    return np.ceil(np.log2(x)).astype(np.int64)
def div(x,y):
    return (x+y-1)//y
def qr(x,m):
    # QR keeps smaller k on ties at x=2*m*4**k. All operands integral here.
    k=(lg(np.maximum(1,div(x,2*m)))+1)//2
    return k, div(x,1<<k)+((1<<k)-1)*m
def combos(B,L,R,b):
    # R, B, L (=RC) integer arrays, b a scalar or integer array
    X=L+76; x=lg(X); y=lg(B+1); d=lg(B)+11
    k1,qa=qr(X,x+10)
    to=8*x+qa+qr(X,1)[1]+2*(x+10)+1
    ot=2*x-2-k1+(1<<k1)*(x+10)
    k=qr(L*B,d)[0]
    while True:
        bad=lg(L*div(B,1<<k))+((1<<k)-1)*d>=75*b
        if not np.any(bad):break
        k=k-bad
    t=np.minimum(1<<k,1<<(y-1))
    ti=L*div(B+1,t)+t*d+qr(L,B+1)[1]+B+1+76+d+8*y
    it=np.maximum(0,y-2)+lg(L*div(B+1,1<<k))+((1<<k)-1)*d
    return to+ti+300*b-150, 2*x+36+d+y+lg(R)+np.maximum(ot,it), k,ot,it
def test():
    rng=np.random.default_rng(349)
    z=[(int(rng.integers(1,128)),int(rng.integers(1,901)),int(rng.integers(1,200)),int(rng.integers(1,64))) for _ in range(1100)]
    z+=[(r,B,c,b) for r,c in ((1,290),(8,48),(9,45),(13,32),(25,23)) for B in (1,2,4,7,8,15,16,31,32,33,63,64,65,111,127,128,129,143,255,256) for b in (3,4,5,6,7,8,9,10)]
    R,B,C,b=np.array(z).T
    h,q,k,ot,it=combos(B,R*C,R,b)
    for a,(r,m,c,t) in enumerate(z):
        ref=cell(r,m,c,t,1,tmp=0,show=False)
        assert tuple([h[a],q[a]+t,k[a],ot[a],it[a]])==ref,(z[a],ref,h[a],q[a]+t,k[a],ot[a],it[a])
    print('matched original',len(z))
def generate():
    # Q>=156. T>=L. T*Q>=(B+1)*L*d. R<=L. Necessary ranks by raw.py and wedge.py.
    cap=int(220e6/flo)
    top=cap//156
    lengths=np.arange(1,top+1,dtype=np.int64)
    allR=np.repeat(lengths,top//lengths)
    allL=np.concatenate([np.arange(r,top+1,r,dtype=np.int64) for r in range(1,top+1)])
    order=allL.argsort();allL=allL[order];allR=allR[order]
    start=allL.searchsorted(290); parts=[]; total=0
    for B in range(10,cap//(290*11)+1):
        end=allL.searchsorted(cap//((B+1)*((B-1).bit_length()+11)),side='right')
        if end<=start:break
        r=allR[start:end]; m=allL[start:end]
        good=r>=max(div(290,B),div(5644,B*(B-1)))
        r=r[good];m=m[good]
        parts.append((np.full_like(r,B),m,r));total+=len(r)
        if total>=45000:
            yield tuple(map(np.concatenate,zip(*parts))); parts=[]; total=0
    if parts:yield tuple(map(np.concatenate,zip(*parts)))
def scan(filt=None):
    if filt:
        beta,J,lam,cost,T=filt
        assert lam>=flo and cost>=0 and 0<T<=220 and 3<=beta<=63 and J>=1
        print('R,B,C,b,J,A,scratch_max,free_tmp,kQ,kT,H,Qmin,score_min')
    # Use minimum Q. Any ANGLE scratch above the free maximum adds one-for-one.
    counts=np.zeros((64,4),np.int64)
    mins=np.full((64,7),10**12,dtype=np.int64)
    shapes=0; mx=[0]*4; min_temp=1<<20; uncovered=0
    caps=np.array([ceil(t*1e6/flo)-1 for t in targets],dtype=np.int64)
    for B,L,R in generate():
        shapes+=len(R)
        sel=lg(76+R*B)
        # An admissible lower bound for all k and all later b: relax the inner
        # block cost by AM-GM, keep its inverse, and use monotonicity of Q.
        hh,qq,kk,_,_=combos(B,L,R,3)
        t=np.minimum(1<<kk,1<<(lg(B+1)-1))
        d=lg(B)+11
        lb=hh-750-L*div(B+1,t)-t*d+np.floor(2*np.sqrt(L*(B+1)*d)).astype(np.int64)
        p=lb-150+300*qq
        # root of (lb-150+300*b)*(qq+b) <= cap, rounded up conservatively
        last=np.ceil((np.sqrt(p*p+1200*(caps[0]-(lb-150)*qq))-p)/600).astype(np.int64)
        order=last.argsort()
        B,L,R,sel,last=(z[order] for z in (B,L,R,sel,last))
        B0,L0,R0,sel0=B,L,R,sel
        for b in ([beta] if filt else range(3,64)):
            lo=last.searchsorted(b)
            if lo==len(last):break
            B,L,R,sel=(z[lo:] for z in (B0,L0,R0,sel0))
            h,q,k,o,it=combos(B,L,R,b)
            left=128-sel
            min_temp=min(min_temp,int(np.maximum(o,it).min()))
            uncovered+=np.count_nonzero(np.maximum(o,it)<left-b)
            if filt:
                good=(left>=J*b)&((h+2*cost)*lam*(q+b*J)<T*1e6)
                for a in np.flatnonzero(good):
                    r,m,l=map(int,(R[a],B[a],L[a]))
                    print(r,m,l//r,b,J,76+r*m,left[a]-J*b,max(o[a],it[a]),k[a],min(k[a],m.bit_length()-1),
                          h[a],q[a]+b*J,lam*(h[a]+2*cost)*(q[a]+b*J),sep=',')
                continue
            # q and h monotone in J, and Q(b) monotone as k can only increase.
            # Continue until even zero inner prep and zero loader cannot qualify.
            if (np.min(q+b)*(300*b-150))>caps[0]:break
            ok=(h*(q+b)<=caps[0])
            if not np.any(ok):continue
            hv=h[ok];qv=q[ok];sv=left[ok]//b
            for j,cap in enumerate(caps):
                counts[b,j]+=np.clip((cap//hv-qv)//b,0,sv).sum()
            a=(h*(q+b)).argmin()
            if h[a]*(q[a]+b)<mins[b,0]:
                mins[b]=h[a]*(q[a]+b),R[a],B[a],L[a]//R[a],h[a],q[a]+b,k[a]
            mx=[max(val,int(v[ok].max())) for val,v in zip(mx,[R,B,L//R,L])]
    if not filt:
        print('caps',caps,'prefilter RBC',shapes,'max R B C RC',mx,'min scratch billed by prep at least',min_temp)
        for b in range(3,64):
            if counts[b,0]:print('b',b,'counts',*counts[b],'relaxed J1 min TQ R B C H Q kQ',*mins[b])
        print('total',counts.sum(0),'insufficient temp for full width at J1 tested',uncovered);peak()
if __name__=='__main__':
    args=sys.argv[1:]
    if args and args[0]=='cell':
        cell(*map(int,args[1:6]),*map(float,args[6:8]),*map(int,args[8:]))
    elif args and args[0]=='catalog':
        scan((*map(int,args[1:3]),*map(float,args[3:6])))
    else:
        test()
        if 'scan' in args:scan()
