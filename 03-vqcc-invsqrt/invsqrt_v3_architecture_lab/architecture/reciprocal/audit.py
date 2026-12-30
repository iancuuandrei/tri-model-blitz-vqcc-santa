"""Independent fixed-point replay and GF(2) dimension checks at physical interfaces."""
from implicit import *
from idle import folded_bit
import hashlib
def parity_alias(Y,mask,side):
    z=np.full_like(Y,mask&1)
    for i in range(6):
        w=Y>>(4*i)
        for j,(a,b) in enumerate([(1,2),(1,3)]if not side else [(0,3),(1,3)]):
            if mask>>(1+2*i+j)&1:z^=((w>>a)^(w>>b))&1
    return z
def stream(n,q,f=6,cuts=None):
    c=8*q+4
    rem=(n-c*c)<<f
    a=np.zeros_like(n)
    transcript=[]
    for i in range(18):
        minus=(rem<0).astype(np.int64)
        sigma=1-2*minus
        transcript.append(minus)
        w=1<<(17-i)
        # Exact trial increment rounded to units 2^-f.
        val=(c<<16)+6*a+3*sigma*w
        shift=13+i-f
        T=(val+(1<<(shift-1)))>>shift
        rem-=sigma*T
        a+=sigma*w
        if i==0:
            tie=1-minus
            rem-=tie
        if i==5:
            p=a>>12
            assert np.array_equal(a,p<<12)
            den=(q>>3)*64+32
            assert f in (5,6,7)
            Q=(abs(p)**3*(1<<(f-5))+2*den)//(4*den)
            rem+=tie-np.sign(p)*Q
        if cuts is not None:cuts.append((rem.copy(),T.copy()))
    transcript.append((rem<0).astype(np.int64))
    D=-(1-transcript[0])<<18
    for i in range(1,19):D+=transcript[i]<<(18-i)
    assert np.array_equal(D,-a-(rem>=0))
    return D,rem
def divider(q,D):
    # Positive first remainder has the full 18-bit magnitude available.
    # No sign-copy or signed 18-bit interpretation of D.
    d=2*q+1
    R=2*D
    P=-(D<0).astype(np.int64)<<18
    for i in range(8,-10,-1):
        m=(R<0).astype(np.int64)
        if i>=0:term=d<<(i+1)
        elif i==-1:term=2*((d>>1)+m)
        elif i==-2:
            term=2*((d>>2)+((d>>1)&1))
            save=m
        else:
            a=-i-1
            term=(d>>a)+np.where(m,(d>>(a-1))&1,(d>>(a-2))&1)
            if i==-3:R+=save^(q&1)
        R-=(1-2*m)*term
        R=M._wrap(R,min(19,11+i))
        P+=(R>=0).astype(np.int64)<<(i+9)
    return P
def calc(x,cfg,trace=None):
    k=np.maximum(0,(21-np.floor(np.log2(x)).astype(np.int64))//2)
    n=x<<(2*k)
    for i,special in enumerate(SMALL_N,1):
        k[x==i]=8
        n[x==i]=special
    q=np.sqrt(n).astype(np.int64)>>3
    assert np.all((8*q)**2<=n) and np.all(n<(8*q+8)**2)
    D,r=stream(n,q,cfg['params']['f'],trace)
    # The two scale codes are packed before the second division.
    C=D^np.maximum(k-7,0)
    P=divider(q,C)
    U=2*P
    Y,L=adjusted(q,U,k)
    return n,k,q,D,r,C,P,U,Y,L
def rank_probe(cfg):
    # Rank bounds for a specific row interface, no restriction on sharing ANDs.
    x=np.unique(np.r_[np.arange(1,257),np.arange(1<<20,(1<<20)+256),np.random.default_rng(11611).integers(1,N+1,32768)])
    trace=[]
    n,k,q,D,r,C,P,U,Y,L=calc(x,cfg,trace)
    def pack(v):
        return int.from_bytes(np.packbits(v&1,bitorder='little').tobytes(),'little')
    def word(v,lo,hi):return [pack(v>>i)for i in range(lo,hi)]
    def rank(cols):
        b={}
        for v in cols:
            while v and v.bit_length() in b:v^=b[v.bit_length()]
            if v:b[v.bit_length()]=v
        return len(b)
    fixed=[(1<<len(x))-1]+word(q,0,7)+word(k,0,4)+[pack(k==9)]
    start=fixed+word(n-(q*8+4)**2,0,15)
    finish=fixed+word(D,0,19)
    path=start+finish
    operands=[]
    rows=[]
    f=cfg['params']['f']
    for i,(r,T)in enumerate(trace):
        cnt=15+f-i
        path+=word(r,0,cnt)
        operands+=word(T,0,cnt)
        rows.append(dict(j=i,rank_residues=rank(path),rank_with_addends=rank(path+operands)))
    result=dict(sample=len(x),start=rank(start),finish=rank(finish),rows=rows)
    for name,p in [('residue_only',path),('with_full_addends',path+operands)]:
        result[name]=dict(rank=rank(p),twoway_at_least=2*rank(p)-rank(start)-rank(finish))
    return result
def run(which='trial1'):
    cfg=json.loads((here/(which+'.json')).read_bytes())
    f=cfg['params']['f']
    assert cfg['d_xor_codes']==[1,2]
    A=cfg['full'];theta=A['delta']
    margin=2**63;ratio=0
    dmin=0;dmax=0;pmin=0;pmax=0
    widths=[0]*18;bad=[0]*18;ext=0;hits=0
    digest=hashlib.sha256()
    for lo in range(1,N+1,65536):
        x=np.arange(lo,min(lo+65536,N+1),dtype=np.int64)
        trace=[]
        n,k,q,D,r,C,P,U,Y,L=calc(x,cfg,trace)
        assert np.array_equal(D,quad(n,q,**cfg['params']))
        z,_=M.div2(q,C)
        assert np.array_equal(P,M.quotient(z)[1])
        assert (Y>=1<<25).all() and (Y<1<<26).all(),(Y.min(),Y.max(),x[(Y<1<<25)|(Y>=1<<26)][:12])
        for j,(r0,T)in enumerate(trace):
            z=int(max(r0.max(),-(r0.min()+1))).bit_length()+1
            widths[j]=max(z,widths[j])
            delta=(1<<(14+f-j))
            bad[j]+=int(((r0>=delta)|(r0< -delta)).sum())
        dmin=min(dmin,int(D.min()));dmax=max(dmax,int(D.max()))
        pmin=min(pmin,int(P.min()));pmax=max(pmax,int(P.max()))
        ext+=int(np.sum((D>=1<<17)|(D<-(1<<17))))
        signal=parity_alias(Y,cfg['entrance'],0)&(k==9)
        assert np.array_equal(signal,parity_alias(Y,cfg['exit'],1)&(k==9))
        if lo==1:assert sum(int(z)<<i for i,z in enumerate(signal[3:15]))==cfg['k9_alias']
        w=observable(Y,k)^(((1^(Y>>5)^(Y>>6)^(Y>>13)^(Y>>14))&(k==9))<<11)^(signal<<11)
        # Direct 64-bit accumulation of the actual selected angles.
        phase=offset(x).astype(np.uint64)<<61
        for j in range(36):
            ang=(1<<(28+j))+(theta[j]if j<33 else 0)
            phase+=((w>>j)&1).astype(np.uint64)*np.uint64(ang%(1<<64))
        goal,tol=reference(x)
        err=np.abs((phase-goal).view(np.int64))
        m=tol-err
        if int(m.min())<margin:margin=int(m.min());worst=int(x[m.argmin()])
        ratio=max(ratio,float(np.max(err/tol)))
        hits+=int((m<=0).sum())
        digest.update(phase.tobytes())
    assert hits==0 and margin==A['margin'] and abs(ratio-A['max_ratio'])<1e-14
    ranks=rank_probe(cfg)
    out=dict(variant=which,rows=N,margin=margin,worst=worst,max_ratio=ratio,failed=hits,phase_digest=digest.hexdigest(),
             D=[dmin,dmax],P=[pmin,pmax],overflow18=ext,observed_widths=widths,exceed_nominal=bad,
             charge=A['rotation_charge']+.25,rank=ranks)
    print(which,{k:v for k,v in out.items()if k!='rank'},ranks['residue_only'],ranks['with_full_addends'],flush=True)
    (here/(which+'_audit.json')).write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':run(sys.argv[1] if len(sys.argv)>1 else 'trial1')

