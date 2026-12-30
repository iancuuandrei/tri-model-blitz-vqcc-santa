from bias_v3 import *
def compute(F,s,h,pa,off,mo,nlist=(32,33),fold=0):
    k,q,D,P=load(F)
    if fold:
        f8=((k==8)|(k==9))
        # Recover unfolded samples using the same normalized x at a lower shift.
        ix=np.flatnonzero(f8)
        P[ix]=P[(ix+1)*16-1]^1
    z=fasttab(F,s,h,pa,off,mo)
    U=2*P+z[(P+(1<<18))>>s]^(k>=9).astype('i4')
    assert U.max()<1<<19 and U.min()>=-(1<<19)
    W=fastwords(k,q,U)
    del k,q,D,P
    tgt,tol=reference()
    for n in nlist:
        r=fit(W,tgt,tol,n)
        print('full',F,s,h,pa,off,mo,fold,n,r['margin'],r['c_rot'],r['worst'],flush=True)
        out=dict(**r,F=F,shift=s,h=h,parity=pa,off=off,mode=mo,latefold=fold)
        (ROOT/f'choice_{F}_{s}_{h}_{pa}_{off}_{mo}_{fold}_{n}.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    for s,h,pa,off,mo in [(6,6,0,2,'mid'),(6,7,0,2,'mid'),(6,6,1,2,'mid'),(6,6,0,3,'mid'),(6,7,1,3,'mid'),(5,9,0,2,'exact')]:
        compute(5,s,h,pa,off,mo)
