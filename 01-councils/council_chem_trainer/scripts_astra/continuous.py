"""Identical reduced Hamiltonian, group incidence, starts, and process CPU budgets."""
from engine import *
def perf(u,w,tree):
    e=err(u,w);z,y,_=model(u,w); A=add(w@y)
    return dict(e=e,out=floor(u),risk=1000*step/np.sqrt(12)*np.sqrt(4*dot(dots(A,A),u**2@tree.depth[:,None])),
                nearest=err(tree.decode(step*np.rint(tree.encode(u)/step))[0],w))
def run(seed,kind,secs):
    u,w=start(seed);T=Tree(u,w); init=err(u,w)
    tic=time.process_time();wall=time.perf_counter(); count=acc=ns=0
    if kind=='adam':
        u,w,count,acc=adam(u,w,tic+secs)
    elif kind=='row':
        u,w,count,acc=solve(u,w,tic+secs,'row')
    else:
        hom=kind in ['hom','homflat']
        if hom:w=sweep(u,np.pad(w,((0,0),(0,0),(0,3))));ns+=1
        for k in range(10):
            if k==3 and hom:w=w[:,:,-C:].copy()
            if kind!='schur':w=sweep(u,w);ns+=1
            flat=(2.e-6*(.35**(k//3)),T.depth) if kind in ['homflat','flat'] else None
            u,w,n,m=solve(u,w,tic+secs*(k+1)/10,'schur',flat=flat,eps=1.e-4 if k<5 else 2.e-5)
            count+=n;acc+=m
    cpu=time.process_time()-tic; wall=time.perf_counter()-wall
    first=perf(u,w,T)
    return dict(seed=seed,kind=kind,cpu=cpu,wall=wall,evals=count,accepted=acc,sweeps=ns,start=init,**first),u,w
if __name__=='__main__':
    secs=float(sys.argv[1]); kinds=['adam','row','schur','vp','hom','homflat','flat']
    out=[]
    for i,seed in enumerate([42,8731,5507]):
        for kind in np.roll(kinds,2*i).tolist():
            rec,u,w=run(seed,kind,secs)
            print(rec,flush=True)
            out.append(rec)
            if kind in ('vp','flat','homflat'):
                np.savez(HERE/f'{kind}{seed}.npz',u=u,w=w)
            save('continuous.json',dict(cpu_per_arm=secs,results=out,peak=peak()))
