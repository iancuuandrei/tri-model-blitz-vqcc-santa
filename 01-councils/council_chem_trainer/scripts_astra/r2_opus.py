"""Independent readback of Opus's private 76-orbital chemistry, with group-core/offset certificates."""
from core_bound import *
from dual_certificate import test,pack,unpack
op=S/'chem_opus56_femoco_physics_basin'
def bound(path,A,g0,key):
    z=np.load(path,allow_pickle=False);W=z['W']
    v=decode(z['angle_words'].astype(int),z['tree_edges'])[0][76:].reshape(*W.shape[:2],76)
    i,j=np.tril_indices(76);s=np.sqrt(1.+(i!=j))
    Y=np.vstack([w.T@((u[:,i]*u[:,j])*s) for w,u in zip(W,v)])
    B=core(W);b=z['H2_I']
    ext=core(np.concatenate([W,-b[:,None,:]],axis=1))
    L=np.linalg.eigvalsh(Y@Y.T)[-1]*1.001
    last=pack(-1.5*np.eye(76));best=None;tests=[]
    for tau in (4.,8.,12.,32.,142.):
        x=last.copy()
        for k in range(500):
            g=Y.T@(Y@x)
            ev,Q=np.linalg.eigh(unpack(x)+(A-unpack(g))/L)
            D=(Q*np.clip(ev,-2.+1.e-10,2./tau-1.e-10))@Q.T
            nxt=pack(D)
            x=nxt+(k/(k+3))*(nxt-last);last=nxt
        D=unpack(last)
        t=test(D,tau,Y,A,g0,B['total']);tests.append(t)
        if best is None or t['lower']>best[0]['lower']:best=(t,D)
    np.savez(HERE/('r2_dual_'+key+'.npz'),D=best[1],tau=best[0]['tau'])
    return dict(core=B,extended=ext,tests=tests,lower=best[0]['lower'])
if __name__=='__main__':
    M,A,g0=official_packed()
    out={};todo=[]
    for key in ['r11-soft','r15-cpu','g10','g11','r11-pass3']:
        path=op/'runs'/key/'submission.npz'
        if not path.exists():continue
        row=examine(path,M,A,g0)
        ref=json.loads((path.parent/'report.json').read_text())
        row['published_hash']='sha256' in ref
        if row['published_hash']:assert row['sha']==ref['sha256']
        metric=ref['official']
        diffs=[abs(row[k]*sc-metric[r]) for k,sc,r in [('e1',.001,'error_1'),('e2',.001,'error_2'),('gap',1,'E_gap'),('Lambda',1,'Lambda'),('leff',1,'lambda_eff')]]
        assert max(diffs)<1.e-8
        row.update(readback_abs=max(diffs),passes=ref['passes_chemistry'])
        out[key]=row;todo.append((key,path));print(key,row,peak(),flush=True)
    del M
    save('r2_opus.json',dict(data=out,peak=peak()))
    for key,path in todo:
        rec=bound(path,A,g0,key)
        row=out[key];row.update(rec)
        row['rot_ext']=np.sqrt(row['gap']*(-g0+row['spectrum']+rec['extended']['total']))
        assert rec['lower']<=row['leff']+1e-8 and row['rot_ext']<=row['leff']+1e-8
        print(key,rec['core']['total'],rec['extended']['total'],rec['lower'],row['rot_ext'],peak(),flush=True)
        save('r2_opus.json',dict(data=out,peak=peak()))
