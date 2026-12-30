from quick import *
import warnings
warnings.filterwarnings('ignore',message='Unrecognized options detected')
import scipy.optimize
def one_lp(*a,**kw):
    kw['options'].update(threads=1,parallel=False)
    return scipy.optimize.linprog(*a,**kw)
model.linprog=one_lp
def correction(F,shift,h,parity,offset,mode='mid'):
    step=1<<shift
    B=np.arange(-(1<<(18-shift)),1<<(18-shift),dtype='i8')
    mid=B*step+step//2
    slot=(B^parity)&1
    sh=19-h
    p=((mid>>sh)<<sh)+(1<<(sh-1))
    u=-p/float(1<<25)
    cubic=(1<<27)*(-5/16*u**3+35/128*u**4)
    if mode=='mid':
        C=1.5*mid**2/float(1<<25)+cubic
    elif mode=='exact':
        C=(1<<27)*np.expm1(-0.5*np.log1p(-mid/float(1<<25)))-2*mid
    elif mode=='cr2':
        M=np.where(B<0,~B,B)
        z=M.copy()
        p10=np.zeros_like(z)
        for j in range(11):
            for i in range(j):
                d=((M>>i)^(M>>j))&1
                if i+j>=11:z-=d<<(i+j-11)
                elif i+j==10:p10+=d
        z-=(p10+1)>>1
        C=z+np.where(B<0,-1,1)*np.array([0,0,0,0,0,0,1,1,1,2,2,3,4,5,6,7])[M>>7]
        slot=(B^parity)&1
        return 2*((C+1-slot+offset)//2)+slot
    elif mode=='pair':
        from v3_model import table
        C=table(F,h,cut=20-shift)[mid+(1<<18)]
    else: raise ValueError(mode)
    return 2*np.floor((C+offset-slot+1)/2).astype('i8')+slot
def tune(F):
    k,q,D,P=load(F)
    tgt,tol=reference()
    jj=np.unique(np.r_[np.arange(4096),np.arange(4096,NX,249)])
    a,b,p,gt,tt=[x[jj] for x in (k,q,P,tgt,tol)]
    print('start',F,flush=True)
    jobs=[(s,h,pa,off,mo) for s,h,mo in ([(6,6,'mid'),(6,7,'mid'),(7,6,'mid'),(7,7,'mid'),(6,9,'exact'),(7,9,'exact'),(5,9,'exact')] if F else [(7,5,'cr2')]) for off in [0,-1,-2] for pa in [0,1]]
    seen=set()
    all=[]
    for s,h,pa,off,mo in jobs:
        z=correction(F,s,h,pa,off,mo)
        if z.tobytes() in seen:continue
        seen.add(z.tobytes())
        U=2*p+z[(p+(1<<18))>>s]^(a>=9).astype('i4')
        if U.max()>=1<<19:continue
        W=fastwords(a,b,U)
        r=fit(W,gt,tt,32)
        print(F,s,h,pa,off,mo,'max',U.max(),'margin',r['margin'],'cost',r['c_rot'],'idx',int(jj[r['worst']-1]+1),flush=True)
        all.append((r['margin'],s,h,pa,off,mo))
    for _,s,h,pa,off,mo in sorted(all,reverse=True)[:3]:
        z=correction(F,s,h,pa,off,mo)
        U=2*P+z[(P+(1<<18))>>s]^(k>=9).astype('i4')
        if U.max()>=1<<19:continue
        W=fastwords(k,q,U)
        for n in (32,33):
            r=fit(W,tgt,tol,n)
            print('full',F,s,h,pa,off,mo,n,r['margin'],r['c_rot'],r['worst'],flush=True)
            out=dict(**r,F=F,shift=s,h=h,parity=pa,off=off,mode=mo)
            (ROOT/f'tune_{F}_{s}_{h}_{pa}_{off}_{mo}_{n}.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    for F in map(int,sys.argv[1:]):tune(F)
