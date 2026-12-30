# SPDX-License-Identifier: Apache-2.0
"""R36 Neon S2 proposal, tested independently. The selector changes
only two coefficients. No separate word of every polynomial is swapped."""
from narrow36 import block,tower,P,np,norm
from routes36 import divmod2
from archive36 import *
import coordinate36

from pairs36 import generator,swap,adj,qmul,inverse_step
def kval(x,k,t):
    a=divmod2(x,k)[0]
    return a[0]^P.mul(t,a[1]),a[1]
def deriv(x):
    z=np.zeros_like(x);z[:-1:2]=x[1::2]
    return z
def test_crt(d1,N,W,f,D,k,t):
    r=len(d1)-1
    # The affine points are tested together by exact coefficient identity.
    U=W&(-f.astype(np.int32))
    assert np.array_equal(U,np.where(f,W,0))
    left=qmul(D^qmul(d1,k),k)
    mW=qmul(W,k)^qmul(U,k)
    mW[:2]^=U
    right=np.zeros_like(left)
    for i,x in enumerate(mW):right[i:i+len(N)]^=P.mul(x,N)
    assert np.array_equal(left,right)
    z=kval(N,k,t);v=kval(deriv(N),k,t)
    base=np.array(z)
    base^=np.array(v)&(-f.astype(np.int32))
    assert np.array_equal(P.kmul(tuple(base),(W[0]^P.mul(t,W[1]),W[1])),kval(D,k,t))
    base^=np.array(v)&(-f.astype(np.int32))
    assert np.array_equal(base,z)
    # m is irreducible. All distinct affine probes and the degree-2
    # residue determine D at its degree bound. Test every public divisor.
    for i in range(r+1):assert int(P.SQ[i])^i^int(k)
def step(n,d,p,h,flag,k,t):
    f=flag&np.any(h,axis=0)
    W,R=p.copy(),h.copy();swap(W,R,f)
    assert not p[:,f].any()
    N=adj(qmul(n,k),d,R)
    D=adj(qmul(d,k),N,p)
    D=adj(D,n,np.where(f,h,0))
    test_crt(d,N,W,f,D,k,t)
    return N,D,f,W,R
def close(N,D,k,t):
    z=kval(N,k,t);w=kval(D,k,t)
    f=((z[0]|z[1])==0)&((w[0]|w[1])!=0)
    der=kval(deriv(N),k,t)
    x=tuple(np.array(z)^(np.array(der)&(-f.astype(np.int32))))
    pv=P.kmul(w,P.kinv0(x))
    assert np.array_equal(P.kmul(x,pv),w)
    pw=tower[np.array([P.knorm(x),pv[0],pv[1]])]
    W=np.array((pv[0]^P.mul(t,pv[1]),pv[1]))
    # Independently check the polynomial recovered from the point equations.
    y=D.copy()
    if f.any():
        r1,q1=divmod2(N[:,f],k);assert not np.any(r1)
        y[:,f]=adj(y[:,f].copy(),q1,W[:,f])
    y[:,~f]=adj(y[:,~f].copy(),N[:,~f],W[:,~f])
    rem,d=divmod2(y,k);assert not rem.any()
    test_crt(d,N,W,f,D,k,t)
    n,d,R,hw=inverse_step(d,N,k,t)
    # Coefficients of the later mask-controlled CZ are f*W.
    # Computing f*W with CCX and retiring it immediately is also correct.
    paid=W&(-f.astype(np.int32))
    assert np.array_equal(paid,np.where(f,W,0))
    local_flag=np.any(W,axis=0)&~np.any(R,axis=0)
    assert np.array_equal(local_flag,f)
    swap(W,R,f)
    return n,d,W,R,pw,hw,f,paid
def verify():
    tab=P.build_76_tables()
    fn=generator()
    tape=np.load(LAB/'free_width_arch_06/tmp/tape.npy',mmap_mode='r',allow_pickle=False)
    top=2048 if '--fast' in sys.argv else 102400
    forced=read(ROOT/'receipts/forced36.json')['VERIFIED']['witnesses']
    sample1=read(ROOT/'tmp/diagnose-e1dee6e5f471-engine-1.json')[0]['sample']['shifted']
    sample2=read(ROOT/'tmp/diagnose-008850d0c956-engine-4.json')[-1]['sample']['shifted']
    fixture=np.array([r['syndromes']for r in forced]+[sample1,sample2],dtype=np.int32)
    trans=np.array([coordinate36.phi(i,9)for i in range(4096)],dtype=np.int32)
    alloc=np.empty((32,3,top+808),np.uint16)
    n=0;bad=0;totals={};ops=Counter();probe=Counter()
    for label,inp in [('forced',fixture),('directed',tape[102414:,:70]),('past',tape[102400:102414,:70]),('weighted',tape[:top,:70])]:
        before=n
        for offset in range(0,len(inp),2048):
            S=inp[offset:offset+2048].T.astype(np.int32)
            if label=='weighted':S=trans[S]
            failed,D,N,heads,flags,(a,b,C,q0,q1),_=fn(S,first_test=1)
            idx=[i for i,w in enumerate(failed) if not w]
            a=a[:,idx];b=b[:,idx];hh=heads[:,:,idx]
            seed=(a.copy(),b.copy())
            end=n+len(idx)
            masks={};repaid={}
            for j in range(32,0,-2):
                k=tab['kap'][j//2];t=tab['t_of'][j//2]
                f=flags[j-1][idx]
                p,h=hh[j-1:j+1]
                probe['swap_enabled']+=int(f.sum())
                probe['oriented_nonzero']+=int(np.sum(f&np.any(h,axis=0)))
                aa,bb,eff,W,R=step(a,b,p,h,f,k,t)
                masks[j]=(eff,W,R)
                if label=='forced':
                    negative=adj(qmul(b,k),aa,W)
                    bad+=int(np.sum(np.any(negative!=bb,axis=0)))
                a,b=aa,bb
                ops[j-1]=2*24+2*24+4*24+99-2*42
            assert np.array_equal(b,N[:,idx])
            assert np.array_equal(adj(qmul(a,tab['kap'][0]),b,hh[0]),D[:,idx])
            # Start at the final polynomial representation. A zero divisor
            # in an ordinary head may delay its high coefficient until the tail.
            a,b,h0,_=inverse_step(N[:,idx],D[:,idx],tab['kap'][0],tab['t_of'][0])
            assert np.array_equal(h0,hh[0])
            heads=np.zeros((34,2,len(idx)),np.int32)
            heads[0]=h0
            for j in range(2,33,2):
                k=tab['kap'][j//2];t=tab['t_of'][j//2]
                a,b,c,w,u,v,got,sign=close(a,b,k,t)
                external,held_w,held_r=masks[j]
                assert np.array_equal(got,external)
                assert np.array_equal(np.where(got,0,w),held_r)
                repaid[j]=sign
                alloc[j-2,:,n:end]=u;alloc[j-1,:,n:end]=v
                heads[j-1]=c;heads[j]=w
            flag=C[idx]
            assert np.array_equal(a,seed[0])
            assert np.array_equal(b[:,~flag],seed[1][:,~flag])
            assert not b[0,flag].any()
            heads[33][:,flag]=b[1:,flag]
            delayed=np.any(heads[:33]!=hh,axis=1)
            probe["deferred_heads"]+=int(delayed.sum())
            for j in range(31,0,-2):
                zero=~np.any(heads[j+1],axis=0)
                swap(heads[j],heads[j+2],zero)
            for j in range(2,33,2):
                assert np.array_equal(heads[j-1]^repaid[j],masks[j][1])
            wrong=np.any(heads[:33]!=hh,axis=(0,1))
            enderr=np.any(heads[33]!=np.array([q0[idx],q1[idx]]),axis=0)&flag
            if (wrong|enderr).any():
                i=int(np.flatnonzero(wrong|enderr)[0])
                print('FAILED',label,int((wrong|enderr).sum()),i,flag[i],np.flatnonzero(delayed[:,i]),np.flatnonzero(np.any(heads[:33,:,i]!=hh[:,:,i],axis=1)))
            assert not (wrong|enderr).any()
            n=end
        totals[label]=n-before
        print('VERIFIED',label,totals[label],probe,'negative',bad,flush=True)
    assert n==top+806 and totals['weighted']==top
    assert probe['oriented_nonzero']==130 and bad>100
    plan=read(ROOT/'receipts/delayed.json')['VERIFIED']['best']['plan']
    checks=0;cores=[]
    for j in range(32):
        x,u,v=alloc[j,:,:n]
        record=block(x,[u&63,u>>6,v&63,v>>6],plan)
        assert not record['errors'] and record['T']==109 and record['peak']==48
        checks+=record['paid']+record['additional_sign_checks']
        cores.append([j+1,record['output'],record['zero']])
    assert sum(ops.values())==3312
    print('VERIFIED',n,checks,probe,ops[25],sum(ops.values()))
    return dict(rows=totals,inputs=n,consumed_heads=n*32,head_mask_bit_checks=n*32*24,isolated_inverse_signs=checks,
        byslot=ops,probe=probe,wrong_if_ordinary_head=bad,permanent_selector_input=1,
        extra_work_wires=24,extra_HMR_per_pair=48,extra_head_product_controls=48*16*n,
        extra_T_both=sum(ops.values()),baseline_block_change=159*16,
        held_control_peak=865+24+1,source=sha(Path(__file__)),
        all_head_masks_equal=True,clean_local_return=True,cores=cores,oriented_flags=16*n)
if __name__=='__main__':
    data=verify()
    save('folded36',data,scope='Folded affine projections tested by exact polynomial identity. S2 quotient cores on bits and measurement signs separately. The extra selector itself is not a free hardware resource. No test of a fully synthesized new flag or new KMB.',external_static=3312,encoded_storage_static=2544,hybrid_external=3297)
