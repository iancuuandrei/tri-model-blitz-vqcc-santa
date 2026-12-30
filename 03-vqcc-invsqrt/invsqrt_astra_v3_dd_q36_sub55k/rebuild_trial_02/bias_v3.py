from tune_v3 import *
def fasttab(F,shift,h,parity,offset,mode,cap=260616):
    if mode=='pair':
        bit=1<<shift
        P=np.arange(-(1<<18),1<<18,bit,dtype='i8')
        z=[None]+[((P>>(19-j))&1)^(j>1) for j in range(1,17)]
        a=np.zeros_like(P);b=np.zeros_like(P)
        for i in range(1,9):
            for j in range(i+1,20-shift-i+1):
                t=a if j>8 else b
                t+=3*(1^z[i]^z[j])<<(16-i-j)
        sh=19-h;p=((P>>sh)<<sh)+(1<<(sh-1))
        u=-p/float(1<<25)
        cubic=(1<<27)*(-5/16*u**3+35/128*u**4)
        a=(a+8)>>4
        b=np.floor(b/16+cubic+0.5).astype('i8')
        mid=P+bit//2
        ideal=(1<<27)*np.expm1(-0.5*np.log1p(-mid/float(1<<25)))-2*mid
        bias=int(np.round(np.mean(ideal-a-b)))
        z=((a+b+bias+offset)&~1)|(((P>>shift)^parity)&1)
    else:z=correction(F,shift,h,parity,offset,mode)
    j=(cap+2**18)>>shift
    z[j]=min(z[j],(1<<19)-2-2*cap+(int(z[j])&1))
    return z.astype('i4')
def search(F):
    k,q,D,P=load(F)
    tgt,tol=reference()
    jj=np.unique(np.r_[np.arange(4096),np.arange(4096,NX,201)])
    a,b,p,gt,tt=[x[jj] for x in (k,q,P,tgt,tol)]
    print('start',F,flush=True)
    summ=[]
    for s,h,mo in [(6,6,'mid'),(6,7,'mid'),(6,6,'pair'),(6,5,'pair'),(7,7,'mid'),(5,9,'exact')]:
        for off in [1,2,3,4,0]:
            for pa in [0,1]:
                z=fasttab(F,s,h,pa,off,mo)
                U=2*p+z[(p+(1<<18))>>s]^(a>=9).astype('i4')
                if U.max()>=1<<19:continue
                W=fastwords(a,b,U)
                r=fit(W,gt,tt,32)
                print(F,s,h,pa,off,mo,'margin',r['margin'],'idx',int(jj[r['worst']-1]+1),flush=True)
                summ.append((r['margin'],s,h,pa,off,mo))
    for _,s,h,pa,off,mo in sorted(summ,reverse=True)[:6]:
        z=fasttab(F,s,h,pa,off,mo)
        U=2*P+z[(P+(1<<18))>>s]^(k>=9).astype('i4')
        if U.max()>=1<<19:continue
        W=fastwords(k,q,U)
        for n in (32,33):
            r=fit(W,tgt,tol,n)
            print('full',F,s,h,pa,off,mo,n,r['margin'],r['c_rot'],r['worst'],flush=True)
            out=dict(**r,F=F,shift=s,h=h,parity=pa,off=off,mode=mo)
            (ROOT/f'bias_{F}_{s}_{h}_{pa}_{off}_{mo}_{n}.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    for F in map(int,sys.argv[1:]):search(F)
