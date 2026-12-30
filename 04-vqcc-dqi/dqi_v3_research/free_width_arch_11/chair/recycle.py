# SPDX-License-Identifier: Apache-2.0
"""Retire double and idle flags against the physical inverse order of the tape.
Adapted from free_width_arch_09/chair/{carry35,idle35,rot35}. Same ports.
"""
from fold import ROOT11,finish11
from idle35 import *
from rot35 import testword

def turn(s,words,ds,back):
    # The original tape pays its own local prefix tests on return. The
    # reversed tape pays all last flags after the 35th inverse clock.
    start=s.t_count();f=[]
    for i in range(35 if back else 34):
        if i<34:f.append(s.alloc(1))
        a,b=words[2*i:2*i+2];t=s.alloc(1)
        prev=f[i-1] if i else None
        testword(s,a,t,negative=prev)
        if i<34:
            s.cx(t,f[i]);testword(s,b,f[i],positive=t)
        if back:
            if i<34:
                pay(s,ds.pop(('f',i)),[f[i]])
                if i:pay(s,ds.pop(('j',i)),[f[i]])
            if i:
                m=ds.pop(('z',i))
                s.pay_z(m[0],prev);s.pay_z(m[0],t)
                if i<34:s.pay_z(m[0],f[i])
                s.settle(m)
            testword(s,a,t,negative=prev);s.release(t)
        else:ds['t',i]=s.hmr(t)
    blocks=[words[2*i]+words[2*i+1] for i in range(35)]
    for i,k in enumerate(f):cswap(s,k,blocks[i],blocks[i+1])
    for i in range(17):
        s.swap(blocks[i],blocks[34-i]);s.swap([f[i]],[f[33-i]])
    if not back:
        for i in range(33,-1,-1):ds['f',i]=s.hmr(f[i])
    else:
        for i in range(33,-1,-1):
            t=s.alloc(1);a,b=words[2*i:2*i+2]
            prev=f[i-1] if i else None
            testword(s,a,t,negative=prev)
            pay(s,ds.pop(('t',i)),[t])
            s.cx(t,f[i]);testword(s,b,f[i],positive=t)
            testword(s,a,t,negative=prev)
            s.release(t);s.release(f[i])
        assert not ds
    return s.t_count()-start

def inject_from_flag(s,m,w,Z):
    x,y=layout(m+1)
    add(s,w[x[2]],w[y[1]])
    zero(s,w[y[1]],w[x[0]][0],Z)
    add(s,w[x[2]],w[y[1]])

def front(s,m,words,debts):
    if not m:return tick(s,0,words,False)
    k=s.t_count()
    L=2*m+1
    x,y=layout(m);x=[words[i] for i in x];y=[words[i] for i in y]
    a,b=words[L:L+2]
    c,w=words[L+2:L+4] if m<34 else (None,None)
    debt={};debts[m]=debt
    Z=s.alloc(1);zero(s,x[0],Z)
    z=s.alloc(12)
    if w is not None:
        j=s.alloc(1)
        s.x(Z);zero(s,a,j,Z);s.x(Z)
        # a,b,c,w,z -> beta,gamma+1,0,0,alpha on a double jump.
        cswap(s,j,b,z);cswap(s,j,a,c);cswap(s,j,b,w)
        s.cx(j,b[0])
        debt['j']=s.hmr(j)
    h2=s.alloc(12)
    # Set the degree-two coefficient to 1 precisely on the completion tick.
    s.cx(Z,h2[0]);zero(s,a,h2[0],Z)
    if m>=2:
        tau=s.alloc(1)
        s.x(Z);zero(s,y[0],tau,Z);s.x(Z)
        s.cx(tau,b[0])
        # Only the coefficients of degree >=4 use the carried lift.
        for src,dst in [(x[0],h2),(x[1],y[0])]:
            for i,l in zip(src,dst):s.ccx(tau,i,l)
        debt['tau']=s.hmr(tau)
    h1=s.alloc(12)
    cswap(s,Z,a,h1);cswap(s,Z,b,h2)
    cost0=s.t_count()
    out=[h1,h2]+y
    # Degree 0 of (z+aX+bX²)F is zero except on a jump. Its destination
    # c is clean on that branch. It cancels exactly on the ordinary branch.
    if c is not None:out=[c]+out
    mat=table(m+3)
    for t in range(int(c is None),m+3):
        value,restore=hold(s,x,powrow(t,m+1))
        axpy(s,a,z,t);axpy(s,b,z,M.mul(t,t))
        ag.spread(s,z,value,out,mat[t][int(c is None):])
        axpy(s,b,z,M.mul(t,t));axpy(s,a,z,t)
        restore()
    count=s.t_count()-cost0
    assert count==42*(m+3-int(c is None))
    debt['a']=s.hmr(a,release=False);debt['b']=s.hmr(b,release=False)
    s.swap(a,h1);s.swap(b,h2);s.release(h1);s.release(h2)
    if c is not None:
        j=s.alloc(1);s.x(j);zero(s,z,j)
        cswap(s,j,a,w)
        debt['j2']=s.hmr(j)
    debt['z']=s.hmr(z)
    inject_from_flag(s,m,words,Z)
    debt['Z']=s.hmr(Z)
    assert s.live==852
    return dict(m=m,T=s.t_count()-k,polynomial_T=count)


def awake_back(s,m,words,debts):
    assert m
    k=s.t_count();ds=debts.pop(m)
    L=2*m+1
    x,y=layout(m);x=[words[i] for i in x];y=[words[i] for i in y]
    a,b=words[L:L+2];c,w=words[L+2:L+4] if m<34 else (None,None)
    j=s.alloc(1);Z=s.alloc(1)
    zero(s,x[0],Z)
    inject_from_flag(s,m,words,Z)
    pay(s,ds['Z'],[Z])
    if w is not None:
        s.x(Z);zero(s,a,j,Z);s.x(Z)
        pay(s,ds['j'],[j]);pay(s,ds['j2'],[j])
        cswap(s,j,a,c);cswap(s,j,b,w)
    low(s,m,x,a,b,w,j,Z,True)
    closing_tail(s,m,x,y,a,b,w,j,Z,ds)
    if w is not None:
        cswap(s,j,b,c);cswap(s,j,a,b)
        debts['j',m]=s.hmr(j)
    else:s.release(j)
    # The restored pair is empty exactly on Z and a=0.
    zero(s,a,x[0][0],Z)
    debts['z',m]=s.hmr(Z)
    return dict(m=m,T=s.t_count()-k)


def synth(s,regs,expected=None):
    ds={}
    opening=turn(s,regs,ds,False)
    if expected is not None:equal(s,regs,expected.T)
    e=s.alloc(12);assert e==list(range(840,852));s.x(e[0]);w=[e]+regs
    suppress(s,0,w);first_tick(s,w,False);inject(s,0,w)
    for i in range(1,35):
        suppress(s,i,w);front(s,i,w,ds)
    x,y=layout(35)
    x=[w[j] for j in x];y=[w[j] for j in y]
    unfold(s,x,y)
    assert s.live==852 and all(not s.v[k] for k in s.spare)
    return x[::-1]+y[::-1],(x,y,e,w,ds),opening

def undo(s,regs,stash,expected=None,step=awake_back):
    x,y,e,w,ds=stash
    unfold(s,x,y)
    for i in range(34,0,-1):step(s,i,w,ds)
    inject(s,0,w);first_tick(s,w,True);suppress(s,0,w)
    s.x(e[0]);s.release(e)
    if expected is not None:equal(s,regs,expected.T)
    return turn(s,regs,ds,True)

def circuit(t,rev,output,step=awake_back):
    n=len(t);regs=[list(range(12*i,12*(i+1))) for i in range(70)]
    s=g.ExactGateSim(pack(t.T),n,49,840)
    before=s.v.copy()
    rows,stash,p=synth(s,regs,rev)
    equal(s,rows,output.T)
    pending=len(s.hmr_targets)
    a=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    u=undo(s,regs,stash,rev,step)
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    rec.update(data_at_phase=852,pending_HMR_at_phase=pending,permutation_T=[p,u],
               input_sha=sha(t),reversed_sha=sha(rev),last_sha=sha(output))
    print('VERIFIED',n,rec['peak_Q'],a,rec['return_T'],rec['permutation_T'],rec['sign_lane_pairs'],flush=True)
    return rec
def synthetic(fast,step=awake_back):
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
    return circuit(*(a.T.astype(np.uint16) for a in (t,v,y)),step=step)

def main(step=awake_back,tag='recycle'):
    check7();q='--fast' in sys.argv
    art=synthetic(q,step)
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
    rec=circuit(t,r,z,step)
    for key in ('permutation_T','forward_T','return_T','peak_Q'):assert art[key]==rec[key]
    if not q:
        assert counts['weighted']['linked']==102400 and counts['historical']['linked']==14
        assert counts['weighted']['doubles']==731 and counts['directed']['excluded']==609
    if q:return
    base=read(R9/'receipts'/'idle35.json')['VERIFIED']
    assert json.loads(json.dumps(counts))==base['cohorts']
    for k in ('rows','input_sha','last_sha','reversed_sha','peak_Q'):
        for r,q in ((rec,'physical'),(art,'synthetic')):assert r[k]==base[q][k]
    diff=100899-rec['forward_T']-rec['return_T']
    assert diff>0
    finish11(tag,dict(cohorts=counts,physical=rec,synthetic=art,local_drop_T=diff,
        scope='Original paired tape to X^h times D and P on the same wires. Probe phase and return. No rotation or supplied support.'),
        dict(missing=['extraction of paired tape','gaps of length three or greater upstream','derivative division on the nonzero support and scan','global gates and exact classical bits'],
            full_T=None,full_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
