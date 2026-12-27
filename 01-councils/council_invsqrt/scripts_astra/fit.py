from root3 import *
import warnings,ctypes
warnings.filterwarnings('ignore',message='Unrecognized options detected')
def rss():
    import psutil
    return psutil.Process().memory_info().peak_wset
def scatter(w,dd):
    out=np.zeros(len(w),dd.dtype)
    for j in range(0,len(dd),10):
        row=dd[j:j+10]
        table=((np.arange(1<<len(row))[:,None]>>np.arange(len(row)))&1).astype(dd.dtype)@row
        out+=table[(w>>j)&(len(table)-1)]
    return out
def minidx(sl,m):
    return np.argpartition(sl,min(m,len(sl)-1))[:m]
def solve(word,e,tol,J=36,fixed=(),bound=2e10):
    from scipy.optimize import linprog
    n=len(word)
    ix=np.arange(128,dtype=int)
    cols=np.array([i for i in range(J) if i not in fixed])
    def test(dd,mp=20):
        best=(2**64,None); worst=(0,None)
        critical=[];bad=0;worst_sl=[];worst_rt=[]
        for start in range(0,n,BS):
            cut=slice(start,start+BS)
            zz=np.abs(e[cut]+scatter(word[cut],dd))
            ss=tol[cut]-zz
            rt=zz/tol[cut]
            bad+=int(np.sum(ss<0))
            if ss.min()<best[0]:best=(int(ss.min()),int(start+ss.argmin()+1))
            if rt.max()>worst[0]:worst=(float(rt.max()),int(start+rt.argmax()+1))
            if mp:
                idx=minidx(ss,mp);critical.append(idx+start)
                worst_sl.append(ss[idx]);worst_rt.append(rt[idx])
        out=dict(n=n,bad=bad,margin=best[0],margin_x=best[1],ratio=worst[0],worst_x=worst[1])
        if not mp:return out,None
        critical=np.concatenate(critical)
        return out,np.unique(critical[np.r_[minidx(np.concatenate(worst_sl),200),minidx(-np.concatenate(worst_rt),100)]])
    raw,edge=test(np.zeros(J,np.int64),80)
    ix=np.unique(np.r_[ix,edge])
    for step in range(35):
        A=((word[ix,None]>>cols)&1).astype(float)
        scale=2.**24
        opt=linprog(np.r_[np.zeros(len(cols)),-1],A_ub=np.c_[np.r_[A,-A],np.ones(2*len(ix))],
          b_ub=np.r_[tol[ix]-e[ix],tol[ix]+e[ix]]/scale,bounds=[(-bound/scale,bound/scale)]*len(cols)+[(None,None)],
          method='highs',options={'threads':1,'primal_feasibility_tolerance':1e-8,'dual_feasibility_tolerance':1e-8})
        if not opt.success:raise RuntimeError(str(opt))
        dd=np.zeros(J,np.int64);dd[cols]=np.rint(opt.x[:-1]*scale).astype(np.int64)
        up=float(-opt.fun*scale)
        out,edge=test(dd)
        if out['margin']>=up-25 or up<0:break
        ix2=np.unique(np.r_[ix,edge])
        if len(ix2)==len(ix):break
        ix=ix2
    return dict(raw=raw,adjust=dd.tolist(),fit=out,numerical_bound=up,iterations=step+1,peak_ws=rss())
def check(kw,func=run,J=36,verify=True):
    counts=Counter()
    w=np.empty(N,np.int64);err=w.copy();tol=w.copy()
    c=kw.get('c',3)
    nominal=np.array([(((1<<(28+(c-1).bit_length()+j))+c//2)//c)&MASK for j in range(J)],np.uint64)
    signs=[set() for _ in range(3)]
    m=kw.get('m',6);L=kw.get('L',25);sh=36-(9-m)-L-(c-1).bit_length()
    if kw.get('split') is not None:assert kw['e']>=3
    for x in chunks():
        k,d,z,p,U,y=func(x,counts=counts,**kw)
        goal,allow=ref(x)
        assert np.all((0<=y)&(y<1<<26))
        I=slice(int(x[0]-1),int(x[-1]))
        w[I]=y<<k
        assert np.all(w[I]<1<<J)
        err[I]=(scatter(w[I],nominal)-goal).view(np.int64)
        tol[I]=allow
        if verify:
            for j in [11,12,13,14,15]:
                D=d<<j
                H=((c<<L)+D//2)//D
                R=(c<<L)+U-H*D
                counts['rho'+str(j)]=max(counts['rho'+str(j)],float(np.max(np.abs(R)/D)))
                counts['bad'+str(j)]+=int(np.sum(abs(R)>=D))
                counts['prefix_mismatches'+str(j)]+=int(np.sum((y>>(sh+j))!=(H-(R<0))))
            for t in range(3):
                key=2*d+((y>>(21-t))&1)
                signs[t].update(np.unique(key*64+(y>>(22-t))).tolist())
    out=dict(kw={k:v for k,v in kw.items() if not callable(v)},counts=dict(counts),
             conflicts=[len(z)-len({h//64 for h in z}) for z in signs],nominal=nominal.tolist())
    print('stage',out['kw'],counts,out['conflicts'],rss(),flush=True)
    opt=solve(w,err,tol,J)
    angles=[(int(a)+b)&MASK for a,b in zip(nominal,opt['adjust'])]
    rr=sum(a%(1<<61)!=0 for a in angles);bt=sum((a%(1<<61)==0 and a%(1<<62)!=0) for a in angles)
    opt.update(arbitrary=rr,base_t=bt,charge=price(rr,opt['fit']['margin'],bt),angles=angles)
    out.update(opt);print('report',opt['raw'],opt['fit'],opt['charge'],rss(),flush=True)
    return out
if __name__=='__main__':
    for name,kw in [('cube6',dict(f=4,r2=1,cut=11,mode=3,bias=2)),('cube7',dict(m=7,f=4,r2=0,cut=11,mode=3,bias=2))]:
        result=check(kw);Path(name+'.json').write_text(json.dumps(result,indent=2)+'\n')