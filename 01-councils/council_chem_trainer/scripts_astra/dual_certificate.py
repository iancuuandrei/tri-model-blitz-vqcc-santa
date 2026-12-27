"""A lower bound for all offsets and all within-group copy rotations on a fixed historical fit.
Dual feasibility suffices. Store feasible witnesses, and re-evaluate them without an optimizer on --check."""
from ledger import *
m=3.914898
i,j=np.tril_indices(76);scale=np.sqrt(1.+(i!=j))
def pack(x):return x[i,j]*scale
def unpack(x):
    M=np.empty((76,76));M[i,j]=M[j,i]=x/scale;return M
def test(D,tau,Y,A,g0,B):
    r=np.linalg.eigvalsh(D)
    assert r.min()>=-2 and r.max()<=2/tau and 0<tau<=(-g0+B)/m
    v=Y@pack(D); dual=tau*(g0-m+np.vdot(D,A)-.5*np.vdot(v,v))
    return dict(tau=tau,dual=dual,lower=np.sqrt(m*(-g0+B+dual)),minD=r.min(),maxD=r.max())
def run(fname,A,g0,path,check):
    z=np.load(path,allow_pickle=False);W=z['W']
    v=decode(z['angle_words'].astype(int),z['tree_edges'])[0][76:].reshape(*W.shape[:2],76)
    Y=np.vstack([w.T@((u[:,i]*u[:,j])*scale) for w,u in zip(W,v)])
    B=np.maximum(0,-(W@W.transpose(0,2,1))).sum()
    if check:
        x=np.load(HERE/'dual_witness.npz',allow_pickle=False)
        return test(x[fname],float(x[fname+'_tau']),Y,A,g0,B)
    L=np.linalg.eigvalsh(Y@Y.T)[-1]*1.001
    last=pack(-1.5*np.eye(76));prior=None;res=[]
    # Only the best feasible value matters. Extrapolates are never used as witnesses.
    for tau in ([1.,4.,6.,8.,10.,12.,16.,64.,128.] if fname.startswith('48') else [1.,4.,8.,16.,64.,128.,142.]):
        x=last.copy()
        for k in range(750 if 4<=tau<=16 or tau==142 else 430):
            g=Y.T@(Y@x)
            ev,Q=np.linalg.eigh(unpack(x)+(A-unpack(g))/L)
            D=(Q*np.clip(ev,-2.+1.e-10,2./tau-1.e-10))@Q.T
            nxt=pack(D)
            x=nxt+(k/(k+3))*(nxt-last);last=nxt
        D=unpack(last)
        t=test(D,tau,Y,A,g0,B);res.append(t)
        if prior is None or t['lower']>prior[0]['lower']:prior=(t,D)
    return dict(core=B,samples=res,best=prior[0]),prior[1]
if __name__=='__main__':
    check='--check' in sys.argv
    M,A,g0=official_packed();del M
    out={};witness={}
    for name in ['48_release','48_32','43_45','37','43_48']:
        data=run(name,A,g0,samples[name],check)
        if check:
            ref=json.loads((HERE/'dual.json').read_text())['results'][name]['best']
            assert abs(data['lower']-ref['lower'])<1.e-9
            print(name,data,flush=True)
        else:
            rec,D=data;print(name,rec['best'],peak(),flush=True)
            out[name]=rec;witness[name]=D;witness[name+'_tau']=rec['best']['tau']
            save('dual.json',dict(results=out,peak=peak()))
            np.savez(HERE/'dual_witness.npz',**witness)
