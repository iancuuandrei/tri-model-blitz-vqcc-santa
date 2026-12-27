from quick import *
from screen_v3 import adjust
from synth_v3 import classifiers,make_specs
check()
for F in (4,5,0):
    k,q,D,P=load(F)
    idx=np.unique(np.r_[np.arange(20),np.arange(0,NX,401)])
    a,b,c,d=[x[idx] for x in (k,q,D,P)]
    tgt,tol=[x[idx] for x in reference()]
    for h in ([5,6] if F else [5]):
        t=table(F,h)
        if F:t=adjust(t,13,-1 if h==5 else -2)
        U=2*d+t[d+(1<<18)]^(a>=9).astype('i4')
        W,Y=fastwords(a,b,U,True)
        ww,yy=words(a,b,U,True)
        err=(((-W).astype('u8')<<np.uint64(28))-tgt).view('i8')
        print('model',F,h,'diff',np.sum(W!=ww),np.sum(Y!=yy),'relative max/mean',np.max(abs(err)/tol),np.mean(abs(err)/tol))
        print(np.c_[idx[:20]+1,a[:20],b[:20],d[:20],U[:20],Y[:20],W[:20],err[:20],tol[:20]])
        print('highest errors',np.c_[idx,err,tol,(err/tol*1e3).astype(int)][np.argsort(abs(err)/tol)[-7:]])
        if h==5:
            out=ROOT/f'nets{F}';out.mkdir(exist_ok=True)
            classifiers(F,t,out)
            print([(nm,len(x)) for nm,names,x,y in make_specs(F,t)])
