"""Integer affine corrections fitted to the exact all-input intervals, no external solver."""
import sys,json
import numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parent
def features(g,hi):
    T=np.arange(-4096,4096,dtype='i8')
    M=np.where(T<0,~T,T)
    B=np.zeros_like(M)
    free={}
    def add(name,x,e):
        if e>=0:B[:]+=x<<e
        elif e>=-6:free[name]=x
    for i in range(12):add(f'{i}',(M>>i)&1,i+g-3)
    for i in range(12):
        for j in range(i+1,12):
            add(f'{i}.{j}',-(((M>>i)^(M>>j))&1),i+j+g-15)
    free['raw0']=T&1
    return T,M,B*3,free
def solve(spec,h,sl,g,hi,margin):
    T,M,B,free=features(g,hi)
    lo=h.copy();up=h.copy()
    for d in (1,2,3):
        lo-=(sl[3-d]>=margin)&(lo==h-d+1)
        up+=(sl[3+d]>=margin)&(up==h+d-1)
    # Force the correction to vanish immediately below zero to avoid sign crossing.
    care=sl[3]<10**15
    if lo[4095]<=0<=up[4095]:lo[4095]=up[4095]=0
    m=1<<g
    low=m*lo-B; upper=m*(up+1)-1-B
    low[~care]=-100000;upper[~care]=100000
    bounds=[];x=[]
    for name in free:
        if name=='raw0':
            bounds.append((-m,m));x.append(-m//2);continue
        pos=list(map(int,name.split('.')))
        val=3*2.**(sum(pos)+g-(3 if len(pos)==1 else 15))
        bounds.append((int(val),int(val)+1));x.append(round(val))
    F=np.array(list(free.values())).astype('i4')
    n=1<<hi
    def score(B):
        lower=(low-B).reshape(n,-1).max(axis=1)
        upper2=(upper-B).reshape(n,-1).min(axis=1)
        bad=np.maximum(0,lower-upper2)
        return int((bad*bad).sum()),lower,upper2
    best=10**9
    rng=np.random.default_rng(42)
    for turn in range(7):
        a=np.array(x)
        if turn:
            for j in rng.choice(len(a)-1,size=turn,replace=False):
                a[j]=sum(bounds[j])-a[j]
        r=a@F
        for step in range(16):
            val,ll,uu=score(r)
            if val<best:
                best=val
                best_a=a.copy()
                best_r=r.copy()
            if val==0:
                vals=(ll+uu)//2
                t=(T+4096)>>(13-hi)
                newh=(B+r+vals[t])>>g
                assert np.all((newh[care]>=lo[care])&(newh[care]<=up[care]))
                newmargin=int(sl[(newh-h+3)[care],np.flatnonzero(care)].min())
                out=dict(spec=spec,g=g,hi=hi,coef={k:int(v) for k,v in zip(free,a) if v},vals=vals.tolist(),min_margin=newmargin)
                name=ROOT/f'rounded_g{g}_h{hi}_r{spec["n"]}_m{margin}.json'
                name.write_text(json.dumps(out,indent=2))
                print('solution',name.name,newmargin,'h(-1)',int(newh[4095]),flush=True)
                return out
            cand=[]
            for j,(u,v) in enumerate(bounds):
                for di in (-1,1):
                    if u<=a[j]+di<=v:cand.append((score(r+di*F[j])[0],j,di))
            nv,j,di=min(cand)
            if nv>=val:break
            r+=di*F[j];a[j]+=di
    if g<=2:
        r=best_r
        vals=[]
        def place(i,j,tag):
            lft=(low[i:j]-r[i:j]).max()
            rgt=(upper[i:j]-r[i:j]).min()
            if lft<=rgt:
                vals.append((tag,int((lft+rgt)//2)))
            else:
                assert i+1<j
                place(i,(i+j)//2,tag+'0')
                place((i+j)//2,j,tag+'1')
        v=8192//n
        for i in range(n):place(i*v,(i+1)*v,format(i,f'0{hi}b'))
        base=[];exc=[]
        for j in range(n):
            ls=[(key,v) for key,v in vals if int(key[:hi],2)==j]
            x=min(set(v for _,v in ls),key=lambda q:(sum((1+(q^p).bit_count()) for _,p in ls if p!=q),abs(q)))
            base.append(x)
            for key,y in ls:
                if y!=x:exc.append((key,y-x))
        idx=(T+4096)>>(13-hi)
        p=np.array(base)[idx]
        for tag,diff in exc:p[((T+4096)>>(13-len(tag)))==int(tag,2)]+=diff
        newh=(B+r+p)>>g
        assert np.all((newh[care]>=lo[care])&(newh[care]<=up[care]))
        newmargin=int(sl[(newh-h+3)[care],np.flatnonzero(care)].min())
        out=dict(spec=spec,g=g,hi=hi,coef={k:int(v) for k,v in zip(free,best_a) if v},vals=base,exc=exc,min_margin=newmargin)
        name=ROOT/f'split_g{g}_h{hi}_r{spec["n"]}_m{margin}.json'
        name.write_text(json.dumps(out,indent=2))
        print('split',name.name,newmargin,'h(-1)',int(newh[4095]),'extra',len(exc),flush=True)
    print('miss',g,hi,margin,best,flush=True)
if __name__=='__main__':
    spec=json.loads(Path(sys.argv[1]).read_text())
    z=np.load(ROOT/f'oracle_{spec["n"]}_{spec["h"]}_{spec["off"]}_{spec["parity"]}.npz')
    for margin in (1,30000000):
        for g,hi in [(2,6),(2,7),(3,6),(3,7),(4,6),(4,7),(4,8),(5,8)]:
            if solve(spec,z['h'],z['slack'],g,hi,margin):break
