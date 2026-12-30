# SPDX-License-Identifier: Apache-2.0
"""Reverse the active blocks without a support-dependent barrel rotation.
Zero pairs become leading idle clocks. At the output both polynomials carry
the SAME power of X. The phase interface never looks at X=0.
"""
from carry35 import *
import rot35 as rot
import entry35 as orient

def reverse_only(s,words):
    # The syntax of the active blocks is identical whether the zeros are at
    # the beginning or at the end. Empty pairs generate no double flags.
    start=s.t_count()
    f=rot.tags(s,words,[])
    blocks=[words[2*i]+words[2*i+1] for i in range(35)]
    for i,k in enumerate(f):cswap(s,k,blocks[i],blocks[i+1])
    for i in range(17):
        s.swap(blocks[i],blocks[34-i])
        s.swap([f[i]],[f[33-i]])
    rot.tags(s,words,[],f)
    s.check_clean()
    return s.t_count()-start

def suppress(s,m,w):
    # At a double close the previous clock has put a NONZERO D0 in w[2m+1].
    # Therefore a zero input pair is precisely an idle leading clock.
    x,_=layout(m)
    zero(s,w[2*m+1]+w[2*m+2],w[x[0]][0])

def inject(s,m,w):
    # For an ordinary step or the start of a jump, Q0 is nonzero.
    # After a double step, Q0=0 but Q1+D2 is the old A0, nonzero.
    # On a suppressed leading idle step the entire output is zero.
    x,y=layout(m+1)
    if not m:
        zero(s,w[y[0]],w[x[0]][0]);return
    add(s,w[x[2]],w[y[1]])
    zero(s,w[y[0]]+w[y[1]],w[x[0]][0])
    add(s,w[x[2]],w[y[1]])

def unfold(s,x,y):
    # The empty input has A=1 and is also harmless here.
    t=s.alloc(1);zero(s,y[0],t)
    for u,v in zip(x[2:],y[1:]):
        for i,j in zip(u,v):s.ccx(t,i,j)
    zero(s,y[0],t);s.release(t)

def first_tick(s,words,back):
    # The input row is identically 1 on an active start and 0 on a pause.
    # (0,u,v,w) -> (0,w+1,u,v) needs no field multiplication.
    a,b,c,d=words[1:5]
    start=s.t_count();j=s.alloc(1)
    def before():
        zero(s,a,j);zero(s,a+b,j)
    def after():
        # A leading idle may precede a NONZERO next a. Include the old row.
        z=words[0][0]
        zero(s,a,j,z);zero(s,a+c,j,z)
    if back:
        after();s.cx(j,b[0])
        cswap(s,j,b,c);cswap(s,j,c,d)
        before()
    else:
        before()
        cswap(s,j,c,d);cswap(s,j,b,c)
        s.cx(j,b[0]);after()
    s.release(j)
    return dict(m=0,T=s.t_count()-start)

def awake_back(s,m,words,debts):
    if not m:return first_tick(s,words,True)
    k=s.t_count();ds=debts.pop(m)
    L=2*m+1
    x,y=layout(m);x=[words[i] for i in x];y=[words[i] for i in y]
    a,b=words[L:L+2];c,w=words[L+2:L+4] if m<34 else (None,None)
    j=s.alloc(1);Z=s.alloc(1)
    zero(s,x[0],Z)
    pay(s,ds['Z'],[Z])
    if w is not None:
        s.x(Z);zero(s,a,j,Z);zero(s,a+c,j,Z);s.x(Z)
        pay(s,ds['j'],[j]);pay(s,ds['j2'],[j])
        cswap(s,j,a,c);cswap(s,j,b,w)
    low(s,m,x,a,b,w,j,Z,True)
    closing_tail(s,m,x,y,a,b,w,j,Z,ds)
    if w is not None:
        cswap(s,j,b,c);cswap(s,j,a,b)
        zero(s,a,j);zero(s,a+b,j)
    zero(s,x[0],Z)
    s.release(j);s.release(Z)
    return dict(m=m,T=s.t_count()-k)

def circuit(t,rev,output):
    n=len(t);regs=[list(range(12*i,12*(i+1))) for i in range(70)]
    s=g.ExactGateSim(pack(t.T),n,49,840)
    before=s.v.copy()
    p=reverse_only(s,regs);equal(s,regs,rev.T)
    e=s.alloc(12);s.x(e[0]);w=[e]+regs
    debts={};steps=[]
    for i in range(35):
        suppress(s,i,w)
        steps.append(front(s,i,w,debts) if i else first_tick(s,w,False))
        inject(s,i,w)
    x,y=layout(35)
    x=[w[j] for j in x];y=[w[j] for j in y]
    unfold(s,x,y)
    equal(s,x[::-1]+y[::-1],output.T)
    assert s.live==852 and all(s.v[i]==0 for i in s.spare)
    pending=len(s.hmr_targets)
    a=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    unfold(s,x,y);back=[]
    for i in range(34,-1,-1):
        inject(s,i,w)
        back.append(awake_back(s,i,w,debts))
        suppress(s,i,w)
    s.x(e[0]);s.release(e);s.check_clean()
    equal(s,regs,rev.T)
    assert reverse_only(s,regs)==p
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    f=sum(k['T'] for k in steps);r=sum(k['T'] for k in back)
    idle=35*23+34*23+11;closing=34*12+22
    assert a==p+f+idle+closing and rec['return_T']==p+r+idle+closing
    rec.update(data_at_phase=852,pending_HMR_at_phase=pending,
               each_side=dict(permutation=p,idle=idle,unfold=closing),
               forward_body=f,return_body=r,input_sha=sha(t),reversed_sha=sha(rev),last_sha=sha(output))
    print('VERIFIED',n,rec['peak_Q'],a,rec['return_T'],rec['each_side'],rec['sign_lane_pairs'],flush=True)
    return rec
def form(t):
    r,m=rot.reverse_blocks(t)
    a,p,k,ok,j=normal(r)
    eq(k,m)
    # This shift is only in the independent test oracle.
    rev=np.zeros_like(r);out=blank(71,len(m))
    for k,i in groups(m):
        h=35-k
        rev[2*h:,i]=r[:2*k,i]
        out[h:36,i]=a[:k+1,i][::-1]
        out[36+h:,i]=p[:k,i][::-1]
    return rev,out,ok,j,m

def synthetic(fast):
    rng=np.random.default_rng(88273)
    batch=[]
    for m in range(36):
        n=1 if fast else 12
        for ell in (0,1,2):
            t=blank(70,n)
            t[:2*m]=rng.integers(1,4096,size=(2*m,n))
            if ell and m>=2:
                for k in range(m-2,-1,-2 if ell==2 else -36):
                    t[2*k]=0
                    t[2*k+2:2*k+4]=0
                    t[2*k+1]=1
            batch.append(t)
    t=np.hstack(batch);v,y,ok,j,m=form(t);assert ok.all()
    return circuit(*(a.T.astype(np.uint16) for a in (t,v,y)))

def main():
    check7();q='--fast' in sys.argv
    art=synthetic(q)
    counts={};tt=[];rr=[];zz=[]
    for name in ('historical','directed','weighted'):
        src=data6()[COHORTS[name]]
        if q and name=='weighted':src=src[-256:]
        hh=Hs('supported_tape','reversal_with_leading_zeros','padded_DP','true_DP')
        selected=0;events=0
        for pos,s in pieces(src,4096):
            t,m=paired(s[:70],Counter());rev,out,ok,j,k=form(t);eq(k,m)
            y=blank(71,len(k))
            for a,i in groups(k):
                h=35-a
                assert not out[:h,i].any() and not out[36:36+h,i].any()
                y[:a+1,i]=out[h:36,i];y[36:36+a,i]=out[36+h:,i]
            tt.append(t[:,ok].T.astype(np.uint16))
            rr.append(rev[:,ok].T.astype(np.uint16))
            zz.append(out[:,ok].T.astype(np.uint16))
            selected+=pop(ok);events+=int(j[ok].sum())
            for h,z in zip(hh.values(),(t[:,ok],rev[:,ok],out[:,ok],y[:,ok])):h.update(canonical_bytes(z))
        sums=hexes(hh)
        if not q:
            old=read(R9/'receipts'/'double35.json')['VERIFIED']['cohorts'][name]
            assert selected==old['supported']
            assert sums['supported_tape']==old['hashes']['supported_tape']
        counts[name]=dict(rows=len(src),linked=selected,excluded=len(src)-selected,doubles=events,hashes=sums)
    t=np.vstack(tt);r=np.vstack(rr);z=np.vstack(zz);del tt,rr,zz
    rec=circuit(t,r,z)
    for key in ('each_side','forward_T','return_T','peak_Q'):assert art[key]==rec[key]
    if not q:
        assert counts['weighted']['linked']==102400 and counts['historical']['linked']==14
        assert counts['weighted']['doubles']==731 and counts['directed']['excluded']==609
    finish9('idle35',dict(cohorts=counts,physical=rec,synthetic=art,
        scope='Original paired tape to X^h times D and P on the same wires. Probe phase and return. No rotation or supplied support.'),
        dict(missing=['extraction of paired tape','gaps of length three or greater upstream','derivative division on the nonzero support and scan','global gates and exact classical bits'],
            full_T=None,full_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
