"""Calibrate small scale selector truth tables and validate the integer recurrence."""
from calibrate import *
def masks(y,side):
    cols=[4095]
    for g0 in range(6):
        w=y>>(4*g0)
        for a,b in ([(1,2),(1,3)] if side==0 else [(0,3),(1,3)]):
            cols.append(sum((int(f)&1)<<i for i,f in enumerate((w>>a)^(w>>b))))
    d={0:0}
    for i,val in enumerate(cols):
        for v,c in list(d.items()):
            nv=v^val;nc=c|(1<<i)
            if nv not in d or d[nv].bit_count()>nc.bit_count():d[nv]=nc
    return d
def words9(y,k):
    return observable(y,k)^(((1^(y>>5)^(y>>6)^(y>>13)^(y>>14))&(k==9))<<11)
def finish(cfg,low=1,fn=quad,name='solution',force=None):
    W,D0=make_full(cfg,low,fn)
    cache=np.load(here/'ref.npz');t=cache['t'];g=cache['g']
    X=np.arange(1,N+1,dtype=np.int64)
    e=errs(X,W,g)
    base=tune(W[63:],e[63:],t[63:])
    if 'witness' in base:base['witness']=[int(i)+63 for i in base['witness']]
    if 'worst_x' in base:base['worst_x']+=63
    out=dict(params=cfg,low=low,large_only=base)
    dest=here/(name+'.json')
    def save():
        dest.write_text(json.dumps(out,indent=2)+'\n')
        return out
    if base.get('lp_failed'):
        print(name,'stopped before small inputs',round(base['upper_ticks_sample']),flush=True)
        return save()
    x=X[:63]
    n,q,k=data(x)
    ix8=np.flatnonzero(k==8);ix9=np.flatnonzero(k==9)
    assert list(x[ix9])==list(range(4,16))
    def slack(z):return t[:63]-np.abs(errs(x,z,g[:63])+apply(z,base['delta']))
    v8=[];v9=[]
    for mask in range(1,8):
        y=raw(n,q,k,D0^mask,low)
        w=words9(y,k)
        s=slack(w); alt=slack(w^(1<<11))
        v8.append((int(s[ix8].min()),mask,w[ix8].copy()))
        y12=y[ix9]
        A=masks(y12,0);B=masks(y12,1)
        for change in A.keys()&B.keys():
            cw=(change>>np.arange(12))&1
            r=np.where(cw,alt[ix9],s[ix9])
            v9.append((int(r.min()),mask,change,A[change],B[change],w[ix9]^(cw<<11)))
    candidates=[]
    for m,a,w8 in v8:
        for n,b,c,p,u,w9 in v9:
            if a==b:continue
            if force and [a,b]!=force:continue
            quality=min(m,n)
            candidates.append((-min(quality,2**30),int(a!=1)+int(b!=2),p.bit_count()+u.bit_count(),-quality,a,b,c,p,u,w8,w9))
    candidates.sort(key=lambda z:z[:9])
    tried=set()
    for row in candidates:
        _,_,_,_,a,b,c,p,u,w8,w9=row
        if (a,b)in tried:continue
        tried.add((a,b))
        W[ix8]=w8;W[ix9]=w9
        e[:63]=errs(x,W[:63],g[:63])
        full=tune(W,e,t)
        if 'full' not in out or full.get('margin',full.get('upper_ticks_sample'))>out['full'].get('margin',out['full'].get('upper_ticks_sample')):
            out.update(dict(full=full,d_xor_codes=[a,b],k9_alias=c,entrance=p,exit=u))
        if not full.get('lp_failed') or len(tried)>3:break
    print(name,'large',base.get('margin'),'full',out['full'].get('margin',out['full'].get('upper_ticks_sample')),out['d_xor_codes'],out.get('k9_alias'),flush=True)
    return save()
if __name__=='__main__':
    todo=[dict(mode='direct'),dict(mode='finite',f=6,inject=5,binq=4,boost=1),dict(mode='finite',f=6,inject=6,binq=3,boost=1),dict(mode='finite',f=5,inject=5,binq=3,boost=1),dict(mode='finite',f=6,inject=6,binq=4,boost=1,anchor=6),dict(mode='finite',f=7,inject=5,binq=4,boost=1)]
    for j,cfg in enumerate(todo):
        finish(cfg,name='trial'+str(j))

