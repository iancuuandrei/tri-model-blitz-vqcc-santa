# SPDX-License-Identifier: Apache-2.0
"""Asymmetric scratch schedules and partial prefix reconstruction."""
from emit import *
from streamroute import stream
from operator import xor
from functools import reduce
nets=json.loads(Path('net3.json').read_text())
def retrieve(c,ls):
    for q in ls:c.free.remove(q)
def network(c,em,d,name,t,env,phase=None):
    spec=nets[name]
    args=[1]+[env[k] if k in env else d[-1-int(k[1:])] for k in spec['inputs']]
    def aff(mask):return reduce(xor,(v for j,v in enumerate(args) if mask>>j&1),0)
    if 'tree' in spec:
        assert phase is None
        def node(a,en):
            if type(a)==int:
                if en==1:em.cx(aff(a),t)
                else:em.ccx(en,aff(a),t)
                return
            j,l,h=a
            x=args[j]
            if en==1:
                node(l,x^1);node(h,x)
            else:
                p=c.take(1)[0]
                em.ccx(en,x,p)
                node(l,p^en);node(h,p)
                em.cz(en,x,c.hmr(em,p))
                c.drop([p])
        node(spec['tree'],1)
        return
    tmp=[]
    for a,b in spec['prep']:
        p=c.take(1)[0]
        u,v=aff(a),aff(b)
        em.ccx(u,v,p)
        tmp.append((u,v,p))
        args.append(p)
    if phase is None:em.cx(aff(spec['linear']),t)
    else:em.z(aff(spec['linear']),phase)
    for a,b in spec['ops']:
        if phase is None:em.ccx(aff(a),aff(b),t)
        else:em.cz(aff(a),aff(b),phase)
    for u,v,p in reversed(tmp):em.cz(u,v,c.hmr(em,p))
    c.drop([p for u,v,p in tmp])
def remove_prefix(c,D,kind,available,z):
    env={kind+str(i):u for i,u in enumerate(available)}
    for j in range(z):
        f,r=c.layer()
        t=D[-j-1]
        network(c,f,D,kind+str(j),t,env,c.hmr(f,t))
        network(c,r,D,kind+str(j),t,env)
        c.drop([t])
def root_prefix(c,D,q,z):
    env={'r'+str(i):u for i,u in enumerate(q)}
    for j in reversed(range(z)):
        f,r=c.layer()
        t=D[-j-1]
        retrieve(c,[t])
        network(c,f,D,'r'+str(j),t,env)
        network(c,r,D,'r'+str(j),t,env,c.hmr(r,t))
def start(c,mode,z,narrow=False):
    c.mark='reflect'
    x=c.x
    frac=c.take(6)
    for t in x[:10]:c.xor(1,t)
    n,m=x[21],x[20]
    t=x[9]^x[8]^1
    u=x[9]^x[7]^1
    v=x[9]^x[6]^1
    c.xor(1,frac[0])
    if mode in (18,25):
        # S=1+2t+2tu+2tuv. The gates create (2q-1) mod 64 and
        # its borrow for q=S, S>>1, 0 in the three high-pair classes.
        a,b,w=c.take(3)
        c.tmp_and(t,u,a);c.tmp_and(a,v,b);c.tmp_and(n,m^1 if mode==18 else 0,w)
        c.tmp_and(w,t,frac[5]);c.xor(n,frac[5])
        c.tmp_and(w,a^b,frac[1])
        c.tmp_and(n^1,t^a,frac[2])
        c.mirror(lambda op:op.ccx(n^1^w,b,frac[2]))
        c.tmp_and(n^1,a,frac[3])
        for i in range(1,5):c.xor(frac[5],frac[i])
        for l,h,d in [(n,m^1 if mode==18 else 0,w),(a,v,b),(t,u,a)]:
            f,r=c.layer()
            f.cz(l,h,c.hmr(f,d));r.ccx(l,h,d)
        c.drop([a,b,w])
    else:
        assert mode in (3,5)
        c.tmp_and(n^1,t,frac[2]);c.tmp_and(frac[2],u,frac[3])
        if mode==5:c.xor(frac[3],frac[2])
        for i in range(1,6):c.xor(n,frac[i])
    if narrow:
        D=[1]+c.take(1 if c.Q==35 else 2)
        for q,a in zip(x[10:12],D[1:]):c.xor(q,a)
        c.add(bitvec(-1536**2,22),x,frac[5]^1)
        return D,frac+x
    D=[1]+c.take(12)
    for s,p in zip(x[10:],D[1:]):c.xor(s,p);c.xor(p,s)
    record(c,'correction',D=D[1:],frac=frac,complement=x[:10],empty=x[10:])
    c.drop(x[11:])
    c.add([0]*11,x[:11],frac[5]^1)
    retrieve(c,x[11:])
    for j in range(10,22):
        a=D[j-9];b=(-1536**2>>j)&1
        if j<21:
            c.tmp_and(a^b,x[j]^b,x[j+1])
            c.xor(b,x[j+1])
        c.xor(a^b,x[j])
    # Using sum[j-1], D[j-1] and the constant addend gives carry[j].
    for j in range(21,21-z,-1):
        p=D[j-9];a=D[j-10];b=(-1536**2>>(j-1))&1
        high=x[j]^((-1536**2>>j)&1)
        old=x[j-1]^a^b
        f,r=c.layer()
        m=c.hmr(f,p)
        f.z(high,m);f.repair(a,b,old,m)
        r.cx(high,p);r.maj(a,b,old,p)
        c.drop([p])
    return D,frac+x
def runroot(c,D,work,h,g,z):
    c.mark='root'
    q=[1]
    record(c,'root input',D=D[1:13-z],R=work)
    low=1
    for j in range(h):
        s=work.pop()
        b=s^1
        if j<h-1:
            off=22-2*j
            subshift(c,work,[1,s,b]+q,off,b)
            op=[1,b,s]+q # sign has been complemented on exit
            for k in (-off,-off-1):
                if 0<=k<len(op):low^=op[k]
        c.xor(1,s)
        q.insert(0,s)
        record(c,f'root {j+1}',D=D[1:13-z],R=work,q=q[:-1])
    c.mark='handover'
    if len(work)>g:
        assert len(work)==g+1
        c.xor(low,work[0])
        c.drop([work.pop(0)])
    root_prefix(c,D,q[-2::-1],z)
    return q
def divider(c,q,D,a,h,g,l,lo,z):
    c.mark='divide'
    R=lo+q[:-1]+c.take(1)
    c.xor(1,R[-1])
    sh=h+g+a-22
    record(c,'division input',D=D[1:],R=R)
    subshift(c,R,D,sh+1,1)
    subshift(c,R,D,sh,1)
    Y=[]
    c.extra=[]
    bills=[]
    for j in range(l):
        s=R.pop()
        c.xor(1,s)
        Y.insert(0,s)
        record(c,f'divide {j+1}',D=D[1:],R=R,Y=Y)
        if j+1<l:subshift(c,R,D,sh-j-1,s)
        if j<z:
            f,r=c.layer()
            c.drop(c.extra)
            network(c,r,D,'y'+str(j),s,{'next':R[-1]^1})
            retrieve(c,c.extra)
            bills.append((s,r))
            c.extra.append(s)
    c.extra=[]
    return Y,R,bills
def make(Q,spec,rootfree=2,undo=2,endfree=1,ref=False):
    a,f,h,g,l,mode,shift,dd,rm,dm=spec
    assert a==9 and f==6 and l==25 and dd==rm==dm==0 and shift==-1
    c=Compact(Q)
    record(c,'input',x=c.x)
    K=norm(c)
    D,work=start(c,mode,rootfree)
    q=runroot(c,D,work,h,g,rootfree)
    Y,R,bills=divider(c,q,D,a,h,g,l,work,undo)
    c.mark='endpoint recode'
    remove_prefix(c,D,'s',Y[::-1],endfree)
    Y+=c.take(1)
    c.xor(1,Y[-1])
    record(c,'readout input',D=D[1:13-endfree],Y=Y,R=R,K=K)
    stream(c,Y,K,ref)
    # Repay each omitted sign as soon as its original selector is available.
    # This layer sits on the undo side of the endpoint recoding.
    startid=next(j for j,v in enumerate(c.layers) if v[0]=='endpoint recode')
    entry=Emit()
    for s,r in bills:r.z(s,c.hmr(entry,s))
    c.layers.insert(startid,('recycle',Emit(),entry))
    c.layout=dict(Q=Q,rootfree=rootfree,undo=undo,endfree=endfree)
    return c
def select():
    variants={}
    best=None
    for f in sorted(Path('.').glob('n9_6_*_33.json')):
        fit=json.loads(f.read_text())
        if fit['margin']<=0:continue
        spec=fit['spec']
        if spec[5] not in(3,5,18) or spec[6]!=-1 or sum(spec[2:4])<27:continue
        for Q in range(46,51):
            vals=[]
            for z in range(0,4):
                endfree=max(1,4-(Q-17-sum(spec[2:4])))
                try:c=make(Q,spec,z,2,endfree)
                except AssertionError as e:
                    if not str(e).startswith('('):raise
                    continue
                val=price(c,fit)
                val['layout']=c.layout
                vals.append(val)
                if not best or val['expected_score']<best[0]:best=val['expected_score'],c,fit
            if vals:
                variants[f.stem+'_'+str(Q)]=vals
                winner=min(vals,key=lambda v:v['toffoli'])
                print(f.stem,Q,winner['layout'],winner['toffoli'],round(winner['expected_score'],3),flush=True)
    Path('fused_price.json').write_text(json.dumps(variants,indent=2))
    _,c,fit=best
    export(c,fit)
def export(c,fit):
    save(c,fit,'invsqrt')
    Path('config.json').write_text(json.dumps(dict(**c.layout,spec=fit['spec']),indent=2))
    make(**c.layout,spec=fit['spec'],ref=True).dump('route_control.kmx',fit['angles'])
if __name__=='__main__':select()
