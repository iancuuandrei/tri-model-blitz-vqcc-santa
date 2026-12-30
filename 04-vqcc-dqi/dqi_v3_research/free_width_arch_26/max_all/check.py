# SPDX-License-Identifier: Apache-2.0
r"""A run-aligned 17-clock solver.  Local research on the public bounded-distance DQI port.
Licensed under Apache-2.0. Primitives and fixture readers retain the notices of R01--R25.
Run in max_all with the agreed CPU prefix and python -I -B ..\guard.py check.py.
"""
from pathlib import Path
from collections import Counter
import sys, hashlib, json
import numpy as np
here=Path(__file__).resolve().parent
lab=here.parents[1]
sys.path.insert(0,str(lab/'free_width_arch_11'/'chair'))
import fold as j
import carry17 as base
from carry17 import (zero,cadd,cswap,add,mask,make,scale,clear,xorprod,payprod,hold,table,powrow,ag,
                     gate_test,arrange,settle_mask)
N=17


def paid(s,ledger,key,fn,*args):
    v=s.t_count()
    ret=fn(*args)
    ledger[key]+=s.t_count()-v
    return ret


def toggle_zero(s,x,t,ctrl=None):
    if len(x)>1:
        zero(s,x,t,ctrl)
    elif len(x)==1:
        s.x(x[0])
        if ctrl is not None:s.ccx(ctrl,x[0],t)
        else:s.cx(x[0],t)
        s.x(x[0])
    elif ctrl is not None:s.cx(ctrl,t)
    else:s.x(t)


def update_count(s,d,t,inc):
    """d <- d-t on descent or d+t on ascent.  t is a previous continuation."""
    if t is None:return
    if not inc:s.cx(t,d[0])
    for h in (range(len(d)-1,0,-1) if inc else range(1,len(d))):
        for b in d[:h]:s.x(b)
        toggle_zero(s,d[:h],d[h],t)
        for b in d[:h]:s.x(b)
    if inc:s.cx(t,d[0])


def bits_of_length(s,z,h):
    # z_i=[input C starts with >=i+1 zeros], including z_stop.
    # For exact d zeros, 0 <= d < k, select the binary code of d.
    # All zero input has the empty code.
    for i in range(1,len(z)):
        for b,q in enumerate(h):
            if (i>>b)&1:
                s.cx(z[i-1],q)
                s.cx(z[i],q)


def cut(s,h,z):
    """Synthesize z_i=[h>i], i=0..k-2 with z[-1] reserved for stop.
    Recurse on ascending low-bit significance: adjacent coarser boundaries
    are already available. Derived from the R20 threshold tree.
    """
    n=len(z)
    for j in range(len(h)-1,-1,-1):
        m=1<<j
        for i in range(m,n,2*m):
            a=z[i-1]
            lo=z[i-m-1] if i>m else None
            hi=z[i+m-1] if i+m<n else None
            # S_i=[h>=i] = S_{i+m} + h_j (S_{i-m} + S_{i+m})
            if hi is not None:s.cx(hi,a)
            if lo is None and hi is None:
                s.cx(h[j],a)
            elif lo is None:
                s.x(hi);s.ccx(h[j],hi,a);s.x(hi)
            elif hi is None:s.ccx(h[j],lo,a)
            else:
                s.cx(hi,lo);s.ccx(h[j],lo,a);s.cx(hi,lo)
    for q in z[:-1]:s.cx(z[-1],q)


def compact(s,h,c,back):
    # Replace [0]*h + P with P + [0]*h. Each network layer can skip
    # every exchange of two vacated words, even at non-dyadic lengths.
    for l in (range(len(h)) if back else range(len(h)-1,-1,-1)):
        m=1<<l
        for i in (range(len(c)-m-1,-1,-1) if back else range(len(c)-m)):
            cswap(s,h[l],c[i],c[i+m])


def pascal(s,w):
    # Coefficients of f(1+X) in increasing order, over char. two.
    m=len(w)
    for j in range((m-1).bit_length()):
        off=1<<j
        for i in range(m):
            if i&off:add(s,w[i],w[i-off])


def glide(s,c,r,flag,back):
    """U=P+R. If continuing, V=P/X. If ending, V=R.
    P has a zero constant on continuation only. We extend its right
    shift by multiplication modulo (X+1)^m on the low m words.
    """
    if not r:return
    u=c[1:];m=len(u)
    if not back:
        for x,y in zip(r,u):add(s,x,y)
    pascal(s,r);pascal(s,u)
    # In this basis V <- V + flag*(X V + (1+X)U + U0).
    for i in (range(m) if back else range(m-1,-1,-1)):
        src=[r[i-1],u[i-1]] if i else [c[0]]
        for x in src:add(s,x,u[i])
        cadd(s,flag,u[i],r[i])
        for x in src:add(s,x,u[i])
    pascal(s,u);pascal(s,r)
    if back:
        for x,y in zip(r,u):add(s,x,y)


from pivot_scale import norm_on,norm_off,conjugate,small_norm_inv
from pivot import inv_into


def revisit(s,x,note,up):
    """First journey: measure the reciprocal, pay when visiting x again.
    Second journey: keep the six-bit norm of x alive across four scalings.
    """
    if not up:
        v=make(s,x,False)
        def end():
            note['inverse']=s.hmr(v)
        return v,end
    n=norm_on(s,x,12)
    w=small_norm_inv(s,n)
    v=conjugate(s,x,w)
    norm_off(s,v,w)
    settle_mask(s,note.pop('inverse'),v)
    def end():
        basis=base.g.quad_basis(12)
        s.apply_linear(v,basis['to_ops'])
        debt=s.hmr(v)
        r,drop=inv_into(s,n)
        s.apply_linear(x,basis['to_ops'])
        a,b=x[:6],x[6:]
        add(s,b,a);payprod(s,a,r,debt[:6]);payprod(s,b,r,debt[6:]);add(s,b,a)
        s.apply_linear(x,basis['from_ops'])
        s.settle(debt);drop();norm_off(s,x,n)
    return v,end


def prepare(s,w,up,note):
    a=w[:36:2];b=w[1:36:2]
    inv,drop=revisit(s,b[17],note,up)
    if not up:scale(s,b[17],inv,a[17],True)
    for x,y in zip(b[:17],a[:17]):xorprod(s,a[17],x,y)
    if up:scale(s,b[17],inv,a[17],False)
    drop()


def stage(s,step,rows,cont,prev,up,rev,price,note,drop_flag=None):
    a,c,prior=step
    m=len(c)-1
    dst=a[2:][::-1]
    src=c[1:][::-1]
    def product():
        # Finite product at m public points.  The degree-m residue is
        # corrected by the high XOR in head(), at zero extra T.
        if m==1:xorprod(s,a[1],src[0],dst[0])
        elif m>1:
            for z,w in enumerate(table(m)):
                x,drop=hold(s,src,powrow(z,m))
                y,finish=hold(s,[a[1],a[0]],[1,z])
                ag.spread(s,x,y,dst,w)
                finish();drop()
    def carry():
        if prev is None:return
        if up:cswap(s,prev,a[0],prior[0])
        s.cx(prev,a[0][0])
        if not up:cswap(s,prev,a[0],prior[0])
    if up:
        paid(s,price,'carry',carry)
        paid(s,price,'glide',glide,s,c,a[2:],cont,up)
        drop_flag()
        paid(s,price,'den_tail',product)
    inv,release=paid(s,price,'reciprocal',revisit,s,c[0],note,up)
    def head():
        if m:
            if up:scale(s,c[0],inv,a[1],False)
            else:scale(s,c[0],inv,a[0],True)
            def corr():
                if m<2:return
                for z,w in zip(dst,weights(m)):
                    if w:base.axpy(s,a[1],z,w)
            corr();xorprod(s,a[0],c[1],a[1]);corr()
            if up:scale(s,c[0],inv,a[0],False)
            else:scale(s,c[0],inv,a[1],True)
        else:scale(s,c[0],inv,a[0],not up)
    def rhs():
        for row in rows:
            h=row[m]
            if not up:scale(s,c[0],inv,h,not rev)
            for x,y in zip(src,row[:m]):
                if up!=rev:xorprod(s,x,y,h)
                else:xorprod(s,x,h,y)
            if up:scale(s,c[0],inv,h,not rev)
    if up:paid(s,price,'den_head',head)
    paid(s,price,'payload',rhs)
    if not up:paid(s,price,'den_head',head)
    paid(s,price,'reciprocal',release)
    if not up:
        paid(s,price,'den_tail',product)
        paid(s,price,'glide',glide,s,c,a[2:],cont,up)
        paid(s,price,'carry',carry)


from functools import cache
@cache
def weights(m):
    # Coefficients of X^m modulo product_{z=0}^{m-1}(X+z).
    w=[0]*m
    for z,col in enumerate(table(m)):
        top=powrow(z,m+1)[-1]
        for i,q in enumerate(col):w[i]^=base.M.mul(top,q)
    return w


def middle(s,steps,rows,rev,price):
    """Ascending solve and reversal, or their exact inverse.
    q is stored at the end of each run, b are the subsequent coefficients.
    At clock i the previously solved part of its run is already reversed.
    """
    a=[step[0][0] for step in steps]
    b=[step[0][1] for step in steps]
    p=[row[::-1] for row in rows]
    link={};settle={}
    def new(i):
        link[i]=s.alloc(1);zero(s,a[i],link[i])
        if i in settle:settle_mask(s,settle.pop(i),[link[i]])
    def spill(i):
        assert i not in settle
        settle[i]=s.hmr(link.pop(i))
    def gate(l,r):
        z=s.alloc(1);s.ccx(l,r,z)
        return l,r,z
    def clear_gates(chain):
        for x,y,z in reversed(chain):
            d=s.hmr(z);s.pay_cz(d[0],x,y);s.settle(d)
    def extend(l):
        # The first twelve flags stay, the four at the far end of
        # the tape are needed only at its boundary and on late clocks.
        run=link[l];chain=[]
        for i in range(l+1,N):
            cadd(s,run,a[i],a[l])
            if i<N-1:
                chain.append(gate(run,link[i]))
                run=chain[-1][-1]
        clear_gates(chain)
    def boundary(back):
        if not back:
            for i in range(N-1):new(i)
            extend(11)
            for i in range(10,-1,-1):cadd(s,link[i],a[i+1],a[i])
        else:
            for i in range(11):cadd(s,link[i],a[i+1],a[i])
            extend(11)
            for i in range(N-1):spill(i)
    def scalar(i):
        if 12<=i<16:extend(i)
        for k in range(12,16):
            if k!=i and k in link:spill(k)
        iv=make(s,a[i],False)
        for r in p:scale(s,a[i],iv,r[i],not rev)
        clear(s,a[i],iv,False)
        if i>=12:
            for k in range(12,16):
                if k not in link:new(k)
        if 12<=i<16:extend(i)
    def update(i,sw):
        if not i:return
        # All suffix conjunctions fit together for swaps. For a product
        # reserve twelve wires for a shared masked multiplier. Compress
        # the high half of the chain before continuing past index eight.
        def apply(k,z):
            if sw:
                for r in p:cswap(s,z,r[k],r[k+1])
            else:
                f,end=mask(s,z,b[k])
                for r in p:xorprod(s,f,r[k],r[i])
                end()
        active=link[i-1]
        if not sw or not rev:apply(i-1,active)
        trail=[];bridge=None
        for k in range(i-2,-1,-1):
            trail.append(gate(active,link[k]))
            active=trail[-1][-1]
            if not sw or not rev:apply(k,active)
            if not sw and i>=11 and k==8:
                bridge=trail[-1];clear_gates(trail[:-1]);trail=[]
        if sw and rev:
            for k,(_,_,v) in enumerate(reversed(trail)):apply(k,v)
            apply(i-1,link[i-1])
        clear_gates(trail)
        if bridge is not None:
            v=link[i-1];chain=[]
            for k in range(i-2,8,-1):
                chain.append(gate(v,link[k]));v=chain[-1][-1]
            clear_gates(chain+[(v,link[8],bridge[2])])
    paid(s,price,'middle_flags',boundary,False)
    for i in (reversed(range(N)) if rev else range(N)):
        if i>=12 and 12 not in link:
            for k in range(12,16):paid(s,price,'middle_flags',new,k)
        paid(s,price,'reverse' if rev else 'offdiag',update,i,rev)
        paid(s,price,'diagonal',scalar,i)
        paid(s,price,'offdiag' if rev else 'reverse',update,i,not rev)
    for k in range(12,16):
        if k not in link:paid(s,price,'middle_flags',new,k)
    paid(s,price,'middle_flags',boundary,True)
    return settle


def reg(s,n):return [s.alloc(1) for _ in range(n)]


def solve_gates(s,w,reverse):
    old=s.hmr_targets.copy(),s.hmr_paid.copy()
    price=Counter();begin=s.t_count()
    rows=[w[36:70:2],w[37:70:2]]
    steps=arrange(w)
    def bill(key,op,*args):
        return paid(s,price,key,op,s,*args)
    entry={}
    bill('prepare_both',prepare,w,False,entry)
    d=s.alloc(5);debts={};t=None
    def mark(n):
        r=s.alloc(1)
        if n>1:
            s.x(r)
            bill('counter',toggle_zero,d[:(n-1).bit_length()],r)
        return r
    for i,(a,c,prior) in enumerate(steps):
        k=len(c)
        bill('counter',update_count,d[:k.bit_length()],t,False)
        z=reg(s,k)
        for l in range(k):
            bill('prefix',zero,c[l],z[l],z[l-1] if l else None)
        if k>1:
            h=reg(s,(k-1).bit_length())
            bits_of_length(s,z,h)
            bill('align',compact,h,c,False)
            for x,y in zip(h,d):s.cx(x,y)
            bits_of_length(s,z,h)
            s.release(h)
        bill('stop',cswap,z[-1],c[0],a[0])
        note=debts[i]={'prefix':s.hmr(z)}
        cont=mark(k)
        stage(s,steps[i],rows,cont,t,False,reverse,price,note)
        if t is not None:note['prev']=s.hmr(t)
        t=cont
    s.release(t);s.release(d)
    links=middle(s,steps,rows,reverse,price)
    d=[]
    cont=s.alloc(1);stop=s.alloc(1)
    bill('prefix',zero,steps[-1][0][0],stop)
    for i in range(N-1,-1,-1):
        a,c,prior=steps[i];n=len(c);note=debts.pop(i)
        if i:
            t=s.alloc(1);stop_prev=s.alloc(1)
            bill('prefix',zero,prior[0],t)
            settle_mask(s,links.pop(i-1),[t])
            s.ccx(t,stop,stop_prev);price['counter']+=1
            s.cx(stop_prev,t)
            settle_mask(s,note.pop('prev'),[t])
        else:t=None
        def release_cont():
            if n>1:
                s.x(cont)
                bill('counter',toggle_zero,d[:(n-1).bit_length()],cont)
            s.release(cont)
        stage(s,steps[i],rows,cont,t,True,reverse,price,note,release_cont)
        bill('stop',cswap,stop,c[0],a[0])
        z=(reg(s,n-1) if n>1 else [])+[stop]
        if n>1:
            h=reg(s,(n-1).bit_length())
            if i:s.x(t)
            for x,y in zip(h,d):
                if i:
                    s.ccx(t,y,x);price['counter']+=1
                else:s.cx(y,x)
            if i:s.x(t)
            bill('align',compact,h,c,True)
            bill('counter',cut,h,z)
            bits_of_length(s,z,h)
            s.release(h)
            bits_of_length(s,z,d)
        settle_mask(s,note.pop('prefix'),z)
        assert not note
        for l in range(n-1,-1,-1):
            bill('prefix',zero,c[l],z[l],z[l-1] if l else None)
            s.release(z[l])
        if i and len(d)<n.bit_length():d.append(s.alloc(1))
        bill('counter',update_count,d[:n.bit_length()],t,True)
        if i:cont,stop=t,stop_prev
    s.release(d)
    assert not debts and not links and s.live==852
    bill('prepare_both',prepare,w,True,entry)
    assert not entry
    assert sum(price.values())==s.t_count()-begin
    assert old==(s.hmr_targets,s.hmr_paid)
    return dict(price)


def synthetic(code):
    """Bit t of code means a divisor of degree t is encountered.
    Build backwards from a scalar times X^s.  No simulated quotient
    states are used in forming the independent expected outputs.
    """
    g=np.random.default_rng(20261229+int(code[0]))
    def sample(size,nz=0):return g.integers(nz,4096,size=size,dtype=np.int32)
    count=len(code)
    b=np.zeros((18,count),np.int32)
    c=np.zeros_like(b)
    stop=np.full(count,17,np.int32)
    top=np.full(count,17,np.int32)
    gaps=Counter()
    for t in range(16,-1,-1):
        ids=np.nonzero((code>>t)&1)[0]
        stop[ids]=t
    b[stop,np.arange(count)]=sample(count,1)
    for t in range(17):
        ids=np.nonzero((code>>t)&1)[0]
        if not len(ids):continue
        targets=np.full(len(ids),17,np.int32)
        for u in range(16,t,-1):targets[((code[ids]>>u)&1)!=0]=u
        for u in np.unique(targets):
            w=ids[targets==u];k=int(u)-t;gaps[k]+=len(w)
            h=sample((k+1,len(w)));h[-1]=sample(len(w),1)
            h[:-1,w%7==0]=0
            h[0,w%7==1]=0
            if k>=2:h[1,w%7==2]=0
            v=b[:t+1,w].copy()
            y=j.prod(v,h);y[:t]^=c[:t,w]
            c[:t+1,w]=v
            b[:u+1,w]=y
            top[w]=u
    assert (top==17).all() and (b[17]!=0).all() and not c[-1].any()
    gamma=sample(count);gamma[code%11==0]=0
    a=j.mul(b,gamma)^c
    x=np.zeros((71,count),np.int32);x[:36:2]=a;x[1:36:2]=b;x[70]=sample(count)
    y=x.copy()
    for u in range(2):
        f=sample((17,count))
        f[np.arange(17)[:,None]<stop]=0
        alpha=j.series(b[::-1],f,17)[::-1]
        rhs=j.rem(j.prod(c[:17],alpha),b)
        x[36+u:70:2]=rhs;y[37-u:70:2]=f
        assert (j.degree(alpha)<17-stop).all()
        assert ((j.first(rhs)>=stop)|~rhs.any(axis=0)).all()
    return x.T.astype('<u2'),y.T.astype('<u2'),gaps,Counter(map(int,stop))



def digest(f):
    with f.open('rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()


def reference():
    """Make only solver-port fixtures. Check the unique Bezout solution with
    modular multiplication; reversed K has a choice of representatives.
    The circuit itself never receives a matrix, rank or degree schedule.
    """
    src=lab/'free_width_arch_25'/'tmp'/'boundary.bin'
    sha=digest(src)
    assert sha=='b45a22ea93eafcd702e65305745a305cfcddbd32ed75efe1ff650df44fc915b4'
    z=np.memmap(src,dtype='<u2',mode='r',shape=(103732,106))
    rows,p=j.dw.data()
    data=np.empty((len(z)+678,71),dtype='<u2')
    goals=np.empty_like(data)
    details={};begin=0
    for name,length in (('reversed_history',14),('reversed_directed',664),
                        ('reversed_missed',6),('reversed_synthetic',648),
                        ('reversed_weighted',102400),('original_history',14),('original_directed',664)):
        gaps,stops=Counter(),Counter()
        changed=0
        for pos in range(begin,begin+length,2048):
            part=slice(pos,min(pos+2048,begin+length))
            if pos<len(z):
                d=z[part,:36].T.astype(np.int32)
                f=z[part,36:71].T.astype(np.int32)
                k=z[part,71:].T.astype(np.int32)
            else:
                sl=slice(pos-len(z),part.stop-len(z))
                d=rows[sl,:36].T.astype(np.int32)
                f=p[sl].T.astype(np.int32)
                k=rows[sl,71:].T.astype(np.int32)
            root=j.ref.sqrt_table
            coeff=root[d];b=coeff[1::2]
            payload=root[f].copy()
            payload[:34:2]=j.rem(payload[::2],b)
            payload[-1]=j.mul(payload[-1],j.I[b[-1]])
            out=j.dw.encode(d,f,Counter())
            assert np.array_equal(payload[-1],out[-1])
            delta=k^j.dw.apply(d,out)
            changed+=int(delta.any(0).sum())
            if pos>=len(z):
                assert not delta.any()
            else:
                for h,idx in j.groups(j.first(d)):
                    if h==35:continue
                    assert not j.rem(delta[:,idx],d[h:,idx]).any()
            for u in range(2):
                alpha=j.series(b[::-1],out[1-u:34:2],17)[::-1]
                want=j.rem(j.prod(coeff[::2],alpha),b)
                assert np.array_equal(want,payload[u:34:2])
            for ids,r,qs in j.sectors(coeff[::2],b):
                s=len(r[-1])-1
                assert not payload[:2*s,ids].any() and not out[:2*s,ids].any()
                stops[s]+=len(ids)
                for q in qs:gaps[len(q)-1]+=len(ids)
            data[part]=np.vstack((coeff,payload)).T
            goals[part]=np.vstack((coeff,out)).T
        details[name]=dict(rows=length,changed_representatives=changed,gap_events=dict(sorted(gaps.items())),stops=dict(sorted(stops.items())))
        print('reference at port',name,length,flush=True)
        begin+=length
    assert begin==len(data)
    return data,goals,dict(boundary_sha256=sha,cohorts=details)


def histories():
    # Exactly 2^17 subsets of possible remainder degrees. Each occurs once.
    count=1<<17
    x=np.empty((count,71),'<u2');y=np.empty_like(x)
    gaps=Counter();stops=Counter()
    for pos in range(0,count,2048):
        sl=slice(pos,pos+2048)
        x[sl],y[sl],gg,ss=synthetic(np.arange(sl.start,sl.stop,dtype=np.int32))
        gaps.update(gg);stops.update(ss)
    assert set(gaps)==set(range(1,18)) and set(stops)==set(range(18))
    assert stops[17]==1 and all(stops[i]==1<<(16-i) for i in range(17))
    assert sum(k*v for k,v in gaps.items())+sum(k*v for k,v in stops.items())==17*count
    return x,y,dict(patterns=count,gap_events=dict(sorted(gaps.items())),stops=dict(sorted(stops.items())))


def put(name,obj):
    content=json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)+'\n'
    path=here/name
    path.write_text(content,encoding='utf-8')
    return digest(path)



def bases():
    """Exhaust linear basis columns of each isolated controlled transition.
    Use word 70 only to provide the fixed branch of this separate unit test.
    All live tests of solve_gates use an independent, untouched word T.
    """
    w=[list(range(12*i,12*(i+1))) for i in range(71)]
    tests=[]
    def check(x,y,apply,amount):
        sim=base.g.ExactGateSim(base.pack(x),x.shape[1],37,852)
        before=sim.v.copy()
        apply(sim,False);base.equal(sim,w,y)
        assert sim.t_count()==amount
        apply(sim,True);assert sim.v==before and sim.t_count()==2*amount
        sim.check_clean()
        assert sim.next_mid==0 and sim.peak==852
    for k in range(2,18):
        m=k-1
        # Branch 0 has arbitrary P,R. Branch 1 promises P[-1]=0.
        off=(k+m)*12
        z=np.zeros((71,off+2*m*12),np.uint16)
        u=1<<np.arange(12)
        for t in range(k+m):
            z[t,12*t:12*(t+1)]=u
            if t==m:continue
            i=t-int(t>m);z[t,off+12*i:off+12*(i+1)]=u
        z[70,off:]=1
        y=z.copy();y[1:k]^=z[k:k+m];y[k:k+m,off:]=z[:m,off:]
        check(z,y,lambda s,r:glide(s,w[:k],w[k:k+m],w[70][0],r),m*12)
        # Test all shifts, including the identity, on the full allowed subspace.
        d=k*(k+1)//2*12
        x=np.zeros((71,d),np.uint16);goal=np.zeros_like(x);at=0
        for h in range(k):
            for i in range(h,k):
                x[70,at:at+12]=goal[70,at:at+12]=h
                x[i,at:at+12]=goal[i-h,at:at+12]=u
                at+=12
        assert at==d
        bits=(k-1).bit_length()
        expected=12*sum(k-(1<<t) for t in range(bits))
        check(x,goal,lambda s,r:compact(s,w[70][:bits],w[:k],r),expected)
        tests.append(dict(words=k,glide_basis=z.shape[1],align_basis=d,
                          glide_T=12*m,align_T=expected))
    return dict(by_size=tests,glide_total_T=2*sum(v['glide_T'] for v in tests),
                align_total_T=2*sum(v['align_T'] for v in tests),errors=0)

def main():
    ver={'linear_basis':bases()};signature=None
    for key,load in [('reference',reference),('synthetic',histories)]:
        x,y,meta=load()
        print('gate test',key,len(x),flush=True)
        result=gate_test(x,y,solve_gates)
        del x,y
        assert result['peak_Q']<=889
        assert result['sign_lane_pairs']==result['rows']*(result['HMR_forward']+result['HMR_return'])
        assert not any(result[s] for s in ['failed_values','failed_phases','unclean_scratch'])
        sig={k:result[k] for k in ('forward_T','return_T','forward_ledger','return_ledger','peak_Q',
                                  'HMR_forward','HMR_return','forward_ops','return_ops')}
        if signature is None:signature=sig
        else:assert sig==signature
        ver[key]=dict(**meta,physical=result)
    total=signature['forward_T']+signature['return_T']
    signs=sum(ver[k]['physical']['sign_lane_pairs'] for k in ('reference','synthetic'))
    for tag in ('forward_ledger','return_ledger'):
        for op in ('align','glide'):
            assert signature[tag][op]==ver['linear_basis'][op+'_total_T']
    result=dict(peak_Q=signature['peak_Q'],forward_T=signature['forward_T'],return_T=signature['return_T'],
                total_T=total,target_exclusive_T=157980,below_target=(total<157980),
                further_drop_required_T=max(0,total-157979),sign_lane_pairs=signs,
                weighted=102400,directed_each_orientation=664,all_degree_patterns=1<<17)
    paths=['free_width_arch_01/chair/pivot.py','free_width_arch_02/chair/unit.py',
           'free_width_arch_02/chair/pair.py','free_width_arch_03/chair/pivot_scale.py',
           'free_width_arch_09/chair/dual35.py','free_width_arch_10/chair/split17.py',
           'free_width_arch_10/chair/dual_solver17.py','free_width_arch_10/chair/carry17.py',
           'free_width_arch_10/max_shift/check.py','free_width_arch_11/chair/fold.py',
           'free_width_arch_25/chair/opposite.py','free_width_arch_20/chair/thresholds.py','free_width_arch_25/chair/triple.py','free_width_arch_25/chair/patterns.py']
    ver.update(summary=result,dependencies_sha256={k:digest(lab/k) for k in paths})
    limits=dict(build=False,net_saving=None,new_score=None,
        scope='Isolated reversible 71-word solver. No end-to-end costs. One coefficient sample per synthetic degree pattern.',
        official_run=False,upload=False)
    sha=put('receipt.json',dict(VERIFIED=ver,PROJECTED=limits))
    put('handoff.json',dict(**limits,entry='check.py:solve_gates(s,w,reverse)',
         script_sha256=digest(Path(__file__)),receipt_sha256=sha,verified=result,
         domain='deg B=17, deg A<=17, gcd(B,A)=X^s up to scale, X^s divides U,V. All jumps 1..17.',
         order='Ascending A,B and U,V interleaved. Read forward outputs in dual_solver17.order(w). Reverse on the same wires.',
         next='Reuse the unipotent transition and the end-marker schedule. Reduce segmented inner products before integrating.'))
    print('verified',result,flush=True)


if __name__=='__main__':main()

