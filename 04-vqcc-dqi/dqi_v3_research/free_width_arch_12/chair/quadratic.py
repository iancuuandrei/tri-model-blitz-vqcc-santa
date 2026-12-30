# SPDX-License-Identifier: Apache-2.0
"""A complete fixed-place gate core. Fold and heavy equations from the R11
max_place word calculation. Stop lifting and gate implementation are new.
The excluded event is a nonzero C divisible by Q at a live pivot.
"""
from digit import *
from marker import mark
from dual_solver17 import gate_test

@cache
def factor_map(tag,n,up,rev):
    mat=mp.change(tag,n,up,rev)
    # Reduce by invertible row operations, then synthesize their inverses.
    a=mat.copy();ops=[]
    for i in range(n):
        k=i+int(np.flatnonzero(a[i:,i])[0])
        if i!=k:
            a[[i,k]]=a[[k,i]];ops.append(('swap',i,k,0))
        v=int(a[i,i]);assert v
        if v!=1:
            a[i]=mul(a[i],I[v])
            ops.append(('scale',i,i,v))
        for k in range(n):
            if k!=i and a[k,i]:
                v=int(a[k,i]);a[k]^=mul(a[i],v)
                ops.append(('add',i,k,v))
    eq(a,mp.eye(n))
    return ops[::-1]

def linear(s,tag,w,up,rev):
    for op,i,k,v in factor_map(tag,len(w),up,rev):
        if op=='swap':s.swap(w[i],w[k])
        elif op=='scale':s.apply_linear(w[i],linear_ops(v))
        else:axpy(s,w[i],w[k],v)

def fanproduct(s,x,y,t,dest,trans):
    if trans:
        a,end=hold(s,dest,t)
        xorprod(s,x,a,y);end()
    else:ag.spread(s,x,y,dest,t)

def top(s,A,B,V,up,rev):
    if not up:
        linear(s,'pack',V,False,rev);linear(s,'top',V,False,rev)
    u=make(s,B[-1],False)
    def caps():
        scale(s,B[-1],u,A[-1],not up)
        scale(s,B[-1],u,V[-1],not rev)
    if not up:caps()
    for i,b in enumerate(B[:-1]):
        xorprod(s,A[-1],b,A[i])
        fanproduct(s,b,V[-1],tuple(map(int,mp.TOP[:,i])),V[:-1],up!=rev)
    if up:caps()
    clear(s,B[-1],u,False)
    if up:
        linear(s,'top',V,True,rev);linear(s,'pack',V,True,rev)

@cache
def plans(tag,n):
    a,b,p=mp.rank_plan(tag,n)
    return [(tuple(map(int,u)),tuple(map(int,v)),tuple(map(int,t))) for u,v,t in zip(a,b,p.T,strict=True)]

def common(s,B,C,V,trans):
    n=len(C)-1
    if not n:return
    for u,v,t in plans('tail',n):
        b,end=hold(s,C[1:],v)
        a,restore=hold(s,B[:2],u)
        ag.spread(s,b,a,B[2:],t);restore()
        if trans:
            q,finish=hold(s,V[2:2+n],t)
            ag.spread(s,b,q,V[:2],u)
        else:
            q,finish=hold(s,V[:2],u)
            ag.spread(s,b,q,V[2:2+n],t)
        finish();end()

def update(s,tag,q,src,dst,trans):
    for u,v,t in plans(tag,len(src)):
        x,close=hold(s,q,u)
        if trans:
            y,end=hold(s,dst,t)
            ag.spread(s,x,y,src,v)
        else:
            y,end=hold(s,src,v)
            ag.spread(s,x,y,dst,t)
        end();close()

@cache
def central_layout():
    r=[];v=[0];ops=[];taps=[]
    for m in range(2,18):
        z,x=r,v
        if m<=9:
            z=z+[2*m-3,2*m-2]
            ops.append(('join',z,None,m))
            if x:ops.append(('full',z[:len(x)+1],x,m))
        else:
            if z:ops.append(('trim',z,None,m))
            ops.append(('high',z[:len(x)-1],x[1:],m))
            ops.append((('tap',m-9),x,None,m))
            taps.extend(x[:2]);x=x[2:]
        r,v=x,z
    taps.extend(v)
    assert not r and len(v)==1 and sorted(taps)==list(range(17))
    return ops,taps

def middle(s,G,tape,rev):
    ops,taps=central_layout()
    for up in (False,True):
        if up:
            for i,j in enumerate(taps):s.swap(G[j],G[i+17])
        for tag,dst,src,m in (reversed(ops) if up else ops):
            z=[G[i] for i in dst]
            if src is None:linear(s,tag,z,up,rev)
            else:update(s,tag,tape[m],[G[i] for i in src],z,up!=rev)

def solve_gates(s,w,reverse,*,digit_service=service,marker=mark,edge=top,defer=None):
    old=s.hmr_targets.copy(),s.hmr_paid.copy();start=s.t_count();price=Counter()
    def task(name,fn,*args):
        t=s.t_count();fn(s,*args);price[name]+=s.t_count()-t
    A=w[:36:2];B=w[1:36:2];U=w[36:70:2];V=w[37:70:2];W=U+V
    def swap():
        for u,v in zip(U,V):s.swap(u,v)
    if reverse:swap()
    task('endpoint',edge,A,B,W,False,reverse)
    for z in (B,A[:-1]):linear(s,'grid',z,False,False)
    linear(s,'grid',W[:-1],False,reverse)
    steps={};G=[None]*33+[W[-1]];tape={}
    b,c,f=B,A[:-1],W[:-1]
    for m in range(17,0,-1):
        steps[m]=b,c,f
        if m>1:
            G[2*m-3:2*m-1]=f[:2];tape[m]=b[:2]
            b,c,f=c,b[2:],f[2:]
        else:G[0]=f[0]
    assert set(sum(G,[]))==set(sum(W,[]))
    flag=s.alloc(1)
    for up in (False,True):
        if up:task('fold',middle,G,tape,reverse)
        for m in (range(1,18) if up else range(17,0,-1)):
            b,c,f=steps[m]
            def enter():
                task('stop',marker,m,b[-1],b[0],c[0],c[1] if m>=2 else [],flag,up)
            if not up:enter()
            if m==1:
                a=s.t_count();u=make(s,c[0],False)
                scale(s,c[0],u,f[0],not reverse)
                clear(s,c[0],u,False);price['scalar']+=s.t_count()-a
            else:
                if up:task('tails',common,b,c,f,up!=reverse)
                task('digits',digit_service,c[:2],b[:2],f[:2],up,reverse)
                if not up:task('tails',common,b,c,f,up!=reverse)
            if up:enter()
            assert s.live==853
    s.release(flag)
    for z in (B,A[:-1]):linear(s,'grid',z,True,True)
    linear(s,'grid',W[:-1],True,reverse)
    task('endpoint',edge,A,B,W,True,reverse)
    if not reverse:swap()
    assert s.live==852
    if defer is None:assert old==(s.hmr_targets,s.hmr_paid)
    else:defer(s,old,reverse)
    assert sum(price.values())==s.t_count()-start
    return dict(price)

def word_core(d,p):
    x=ref.sqrt_table[d];a=x[::2];B=x[1::2]
    u=ref.sqrt_table[p];T=mul(u[-1],I[B[-1]])
    u[:34:2]^=mul(B[:-1],T);u[-1]=T
    V=np.vstack((u[:34:2],u[1:34:2]))
    f=mp.const('top',mp.const('pack',V,False,False),False,False)
    G=blank(34,len(T));G[-1]=mul(f[-1],I[B[-1]])
    f=f[:-1]^mp.lin(mp.TOP,mul(B[:17],G[-1]))
    f=mp.const('grid',f,False,False)
    b=mp.const('grid',B,False,False);c=mp.const('grid',rem(a,B),False,False)
    tape={};flag=np.zeros(len(T),bool)
    stats=Counter()
    for m in range(17,0,-1):
        fire=~mp.qdigit(c).any(axis=0)
        assert not c[:,fire].any() and not (flag&fire).any()
        c[0,fire]^=b[-1,fire];flag^=fire
        if m==1:
            G[0]=mul(f[0],I[c[0]]);break
        inv=mp.reciprocal(c[:2]);q=mp.ext(inv,b[:2]);v=mp.ext(inv,f[:2])
        low=b[2:].copy();f=f[2:].copy()
        mp.tails(q,v,c,low,f,False,False,stats)
        G[2*m-3:2*m-1]=v;tape[m]=q,False,True
        b,c=c,low
    eq(flag,first(d)>=2)
    G,_=mp.turn(G,tape,False,stats)
    f=mul(G[:1],I[c[0]])
    for m in range(1,18):
        if m>1:
            q=tape[m][0];c,r=b,c
            v=G[2*m-3:2*m-1]
            mp.tails(q,v,c,r,f,False,True,stats)
            b=np.vstack((mp.ext(c[:2],q),r))
            f=np.vstack((mp.ext(mp.reciprocal(c[:2]),v,True),f))
        from marker import param
        event=flag&((c[0]^b[-1]^mul(2,b[0]^mul(param(m),b[-1])))==0)
        c[0,event]^=b[-1,event];flag^=event
    assert not flag.any()
    eq(mp.const('grid',b,True,True),B);eq(mp.const('grid',c,True,True),rem(a,B))
    f=mp.const('grid',f,True,False)
    h=mul(G[-1]^np.bitwise_xor.reduce(mul(B[:17],mp.lin(mp.TOP_TRANS,f)),axis=0),I[B[17]])
    y=mp.const('pack',mp.const('top',np.vstack((f,h)),True,False),True,False)
    L=blank(35,len(T));L[-1]=T;L[:34:2]=y[:17];L[1:34:2]=y[17:]
    K=dw.apply(d,L);pr,lr=reverse_raw(d,K);eq(p,pr);eq(lr,L)
    return np.vstack((x,u)),np.vstack((x,L)),K

def fixture(quick,write=False):
    data,P=dw.data()
    start=0;report={};X=[];Y=[]
    if write:dest=np.memmap(ROOT12/'tmp'/'K12.bin',mode='w+',dtype='<u2',shape=(103078,35))
    for name,length in (('historical',14),('directed',664),('weighted',102400)):
        take=512 if quick and name=='weighted' else length
        stat=Counter();hh=Hs('D_K','canonical')
        for pos in range(start,start+take,2048):
            sl=slice(pos,min(pos+2048,start+take))
            d=data[sl,:36].T.astype(np.int32);p=P[sl].T.astype(np.int32)
            x,y,K=word_core(d,p)
            x=x.T.astype(np.uint16);y=y.T.astype(np.uint16);X.append(x);Y.append(y)
            old=data[sl,71:].T.astype(np.int32)
            for h,i in groups(first(d)):eq(rem(K[:,i]^old[:,i],d[h:,i]),blank(35-h,len(d[0,i])))
            stat['changed_K']+=pop((K!=old).any(axis=0));stat['rows']+=len(x)
            for key,rep in [('D_K',K),('canonical',old)]:hh[key].update(canonical_bytes(np.vstack((d,rep))))
            if write:dest[sl]=K.T
        start+=length;hs=hexes(hh)
        report[name]=dict(counts=dict(stat),hashes=hs,failed=0)
        if not quick:assert hs['canonical']==read(R9/'receipts'/'dual35.json')['VERIFIED']['cohorts'][name]['hashes']['all_D_K']
        print('VERIFIED words',name,dict(stat),flush=True)
    if write:dest.flush();del dest
    return np.vstack(X),np.vstack(Y),report

def main():
    check7();quick='--fast' in sys.argv
    x,y,v=fixture(quick,not quick)
    ans=gate_test(x,y,solve_gates)
    if quick:return
    ref=read(R11/'receipts'/'local_weave.json')['VERIFIED']['physical']
    diff=sum(ref[k]-ans[k] for k in ('forward_T','return_T'))
    print('VERIFIED core',ans['forward_T']+ans['return_T'],diff,flush=True)
    finish12('quadratic',dict(cohorts=v,physical=ans,local_drop_vs_woven_T=diff,
       fixture_sha256=digest(ROOT12/'tmp'/'K12.bin'),
       scope='Combined 34-word solve with transposed return and one flag. All 103078 reference inputs. Excludes nonzero pivots divisible by Q.'),
       dict(build=False,new_score=None,net_saving=None,full_Q=None,full_T=None,
              missing=['role exchange for a nonzero multiple of Q','input preparation and full integration']))
if __name__=='__main__':main()
