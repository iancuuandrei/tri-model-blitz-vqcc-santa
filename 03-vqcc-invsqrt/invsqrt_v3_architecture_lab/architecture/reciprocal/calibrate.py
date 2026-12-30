"""Calibrate D overwrites on scale codes, and solve 33 continuous angles."""
from implicit import *
def raw(n,q,k,D,low=1):
    z,_=M.div2(q,D)
    _,P=M.quotient(z)
    U=P*2
    if low==1:y,_=adjusted(q,U,k)
    else:y,_=main(q,U+low//2)
    return y
def errs(x,w,g):
    return ((w.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)-g).view(np.int64)
def make_full(cfg,low=1,fn=quad):
    W=np.empty(N,np.int64)
    D0=np.empty(63,np.int64)
    for i in range(0,N,65536):
        sl=slice(i,min(i+65536,N))
        x=np.arange(i+1,sl.stop+1,dtype=np.int64)
        n,q,k=data(x)
        D=fn(n,q,**cfg)
        if not i:D0[:]=D[:63]
        y=raw(n,q,k,D,low)
        W[sl]=observable(y,k)
    return W,D0
def choices(D0,low=1,fn='normal',limit=24):
    out=[]
    x=np.arange(1,64);g,t=reference(x)
    n,q,k=data(x)
    for r in [8,9]:
        idx=np.flatnonzero(k==r)
        rows=[]
        for mask in range(8):
            y=raw(n,q,k,D0^mask,low)
            w=observable(y,k)
            if r==9 and fn=='no_alias':
                w^=((1^(y>>5)^(y>>6)^(y>>13)^(y>>14))&(k==9))<<11
            E=errs(x,w,g)+apply(w,fit()['delta'])+fit()['bias']
            rows.append((float((abs(E[idx])/t[idx]).max()),int((abs(E[idx])>=t[idx]).sum()),mask,w[idx]))
        out.append((idx,sorted(rows,key=lambda a:(a[1],a[0]))))
    return out
def go(cfg,low=1,fn=quad,label='case',choose=True):
    W,D0=make_full(cfg,low,fn)
    cache=np.load(here/'ref.npz')
    t=cache['t'];g=cache['g']
    x=np.arange(1,len(W)+1,dtype=np.int64)
    e=errs(x,W,g)
    base=tune(W[63:],e[63:],t[63:])
    if 'witness' in base:base['witness']=[int(i)+63 for i in base['witness']]
    if 'worst_x' in base:base['worst_x']+=63
    print(label,'x>=64','margin',base.get('margin',base.get('upper_ticks_sample')),flush=True)
    rep=dict(params=cfg,low=low,large_only=base,attempts=[])
    if not choose or base.get('lp_failed'):return rep
    best=-1e30
    for alias in ['no_alias','normal']:
        (i8,w8),(i9,w9)=choices(D0,low,alias)
        full=[]
        for v8,n8,a,z8 in w8:
            for v9,n9,b,z9 in w9:
                if a*b==0 or a==b:continue
                full.append((n8+n9,max(v8,v9),a,b,z8,z9))
        for _,_,a,b,z8,z9 in sorted(full,key=lambda u:(u[0],u[1]))[:10]:
            W[i8]=z8; W[i9]=z9
            e[:63]=errs(x[:63],W[:63],g[:63])
            r=tune(W,e,t)
            val=r.get('margin',r.get('upper_ticks_sample'))
            rep['attempts'].append(dict(alias=alias,masks=[a,b],value=val))
            if val>best:
                best=val
                rep['best']=dict(alias=alias,masks=[a,b],fit=r)
            if val>0:break
        print(label,alias,best,rep['best']['masks'],flush=True)
        if best>0:break
    return rep
if __name__=='__main__':
    data0={}
    for i,cfg in enumerate([dict(mode='direct'),dict(mode='finite',adaptive=True,inject=6,cell=6,binq=3),dict(mode='finite',f=6,inject=6,cell=6,binq=4),dict(mode='finite',f=6,inject=6,cell=6,binq=4,adaptive=True),dict(mode='finite',f=7,inject=6,cell=6,binq=4),dict(mode='ideal')]):
        r=go(cfg,label=str(i))
        data0[str(i)]=r
        (here/'calibration.json').write_text(json.dumps(data0,indent=2)+'\n')

