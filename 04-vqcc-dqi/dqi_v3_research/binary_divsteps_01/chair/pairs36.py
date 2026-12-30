# SPDX-License-Identifier: Apache-2.0
"""Isolation of the conditional conjugation of two S2 transfer steps.
No use of the original heads for the inverse. The selector is a persistent
external wire here. It is not available for free in the full circuit."""
from narrow36 import block,tower,P,np,norm
from routes36 import divmod2
from archive36 import *
import coordinate36
def generator():
    # Read the complete heads, orientation bits and terminal seed from the
    # value-only reference. The candidate pair is checked independently.
    import inspect,transpose36
    s=inspect.getsource(transpose36.modified)
    token='    scope=dict(vars(P))'
    assert s.count(token)==1
    code="""    sub('    degD = 2', '    seed=(N_cur[:2].copy(),D_cur[:3].copy(),C_fl,P33_0,P33_1)\\\\n    degD = 2')
    sub('    return fail_reason, D_out, N_out, traces, dict(', '    return fail_reason, D_out, N_out, P, transpose,seed,dict(')
"""
    # 'code' adds one quoted newline inside a generated string.
    scope=dict(vars(transpose36))
    exec(compile(s.replace(token,code.replace('\\\\n','\\n')+token),'<S2 input extractor>','exec'),scope)
    return scope['modified']()
def swap(a,b,f):
    # Per bit: CX a,b ; CCX f,b,a ; CX a,b. The array operations perform
    # the same instruction in parallel for all 12 bits of each physical word.
    assert a.shape==b.shape and not np.shares_memory(a,b)
    b^=a
    a^=b&(-f.astype(np.int32))
    b^=a
def qmul(n,k):
    x=np.zeros((len(n)+2,n.shape[1]),np.int32)
    x[2:]^=n;x[1:-1]^=n;x[:-2]^=P.mul(n,k)
    return x
def adj(x,y,h):
    x[:len(y)]^=P.mul(y,h[0]);x[1:1+len(y)]^=P.mul(y,h[1])
    return x
def end_swap(n,d,f,k):
    # The last coefficient is not swapped. In the public basis
    # (1,x,...,x^(r+1),q*x^r) it encodes the entire high contribution.
    d[-2]^=d[-1];d[-3]^=P.mul(k,d[-1])
    swap(n,d[:-1],f)
    d[-2]^=d[-1];d[-3]^=P.mul(k,d[-1])
def inverse_step(n,d,k,t):
    # Current n=previous D, d=q*previous N+h*previous D.
    a=divmod2(n,k)[0];b=divmod2(d,k)[0]
    x=a[0]^P.mul(t,a[1]),a[1]
    y=b[0]^P.mul(t,b[1]),b[1]
    p=P.kmul(y,P.kinv0(x))
    den=P.knorm(x)
    assert all(np.array_equal(u,v)for u,v in zip(P.kmul(x,p),y))
    h=np.array((p[0]^P.mul(t,p[1]),p[1]))
    z,N=divmod2(adj(d.copy(),n,h),k)
    assert not np.any(z)
    return N,n,h,tower[np.array([den,p[0],p[1]])]
def step(n,d,p,h,f,k,t,damage=False):
    a=n.copy();b=d.copy();c=p.copy()
    assert not np.any(p[:,f])
    # Forward. Only the lowest word of the first head is borrowed.
    swap(a,b[:-1],f)
    swap(c[:1],b[-1:],f)
    out=adj(qmul(a,k),b,h)
    if not damage:swap(c[:1],b[-1:],f)
    out2=adj(qmul(b,k),out,c)
    end_swap(out,out2,f,k)
    if damage:return out,out2
    # Both orientations, including the term in the top coefficient.
    qn=qmul(n,k);qd=qmul(d,k)
    aa=adj(qn.copy(),d,h);bb=adj(qd.copy(),aa,p)
    aa[:,f]=qn[:,f]
    bb[:,f]=adj(qd[:,:].copy(),n,h)[:,f]
    assert np.array_equal(aa,out) and np.array_equal(bb,out2)
    assert np.array_equal(c,p)
    return out,out2
def close(out,out2,f,k,t):
    # Closing order is reversed. Only nout, dout, flag, and public
    # constants are used. Compare the individual 24 HMR coefficients of
    # each whole head before and after the return.
    u=out.copy();v=out2.copy()
    end_swap(u,v,f,k)
    b,a,c,pw=inverse_step(u,v,k,t)
    swap(c[:1],b[-1:],f)
    a,b,w,hw=inverse_step(b,a,k,t)
    swap(c[:1],b[-1:],f)
    swap(a,b[:-1],f)
    return a,b,c,w,pw,hw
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
            for j in range(32,0,-2):
                k=tab['kap'][j//2];t=tab['t_of'][j//2]
                f=flags[j-1][idx]
                p,h=hh[j-1:j+1]
                probe['swap_enabled']+=int(f.sum())
                probe['oriented_nonzero']+=int(np.sum(f&np.any(h,axis=0)))
                aa,bb=step(a,b,p,h,f,k,t)
                if label=='forced':
                    x,y=step(a,b,p,h,f,k,t,True)
                    bad+=int(np.sum(np.any(x!=aa,axis=0)|np.any(y!=bb,axis=0)))
                a,b=aa,bb
                ops[j-1]=2*12*(2*(34-j)+4)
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
                f=flags[j-1][idx]
                a,b,c,w,u,v=close(a,b,f,k,t)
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
    assert sum(ops.values())==14592
    print('VERIFIED',n,checks,probe,ops[25],sum(ops.values()))
    return dict(rows=totals,inputs=n,consumed_heads=n*32,head_mask_bit_checks=n*32*24,isolated_inverse_signs=checks,
        byslot=ops,probe=probe,wrong_if_high_ignored=bad,permanent_selector_input=1,
        extra_work_wires=0,extra_HMR=0,extra_T_both=sum(ops.values()),separate_tail_prerequisite='16 propagated heads, 8 more than in the physical reference. Their additional cost is excluded.',extra_CX_cswap=2*sum(ops.values()),
        all_head_masks_equal=True,clean_local_return=True,cores=cores,source=sha(Path(__file__)))
if __name__=='__main__':
    data=verify()
    save('pairs36',data,scope='Two S2 updates at a time. Given an external bit, all new gates are CX or CCX. Inherited products checked at the word interface, with separate physical internal inverse and head phase checks. No global flag producer or end-to-end net saving.')
