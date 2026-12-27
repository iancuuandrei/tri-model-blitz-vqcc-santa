# SPDX-License-Identifier: Apache-2.0
"""Search sign choices of low-end ring bits. Each trial is made by CNOT, phase, un-CNOT."""
from rotation_lp import *
from itertools import combinations
def solve_slice(a,e,t):
    n=len(a)
    M=np.column_stack([np.vstack((a.T,-a.T)),np.ones(2*len(t))])
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=OptimizeWarning,message='Unrecognized options.*')
        r=linprog(np.r_[np.zeros(n),-1.0],A_ub=M,b_ub=np.r_[t-e,t+e]/SCALE,
                  bounds=(None,None),method='highs-ds',options=dict(threads=1,parallel=False))
    if not r.success: raise RuntimeError(r.message)
    return -r.fun*SCALE
def search(folder):
    z=np.load(folder/'features.npz')
    a,err,tol,u=z['a'],z['err'],z['tol'],z['units']
    d=json.loads((folder/'lp.json').read_text())
    base=d['fit']['margin']
    cuts=np.unique(z['cuts'])
    # Witness rows with both signs of residual near the attained optimum.
    residual=err+np.einsum('ij,i->j',a,np.array(d['fit']['delta'],np.int64),dtype=np.int64)
    slack=tol-np.abs(residual)
    active=cuts[slack[cuts]<base+80000000]
    print('margin',base,'cuts',len(cuts),'near',len(active),flush=True)
    byk=(np.maximum(0,(22-np.log2(np.arange(len(err))+1).astype(int)-1))//2)
    print('limiting scales',np.bincount(byk[slack<=base+10]).tolist(),flush=True)
    seed=np.unique(np.r_[active[:512],np.arange(64),np.argpartition(slack,360)[:360]])
    trials=[]
    for j in (14,11,8,4,0):
        label=f'gate{j}'
        if label not in z: continue
        q=z[label]
        x=np.unpackbits(q.view(np.uint8),axis=1,bitorder='little')[:,:B.MAX_X]
        assert np.any(np.all(x==a[j],axis=1))
        picks={i:np.unique(byk[x[i]==1]).tolist() for i in [22,23,24,25]}
        print('j',j,'flags',picks,flush=True)
        for mask in range(1,16):
            wires=[i+22 for i in range(4) if mask>>i&1]
            flip=np.bitwise_xor.reduce(x[wires][:,seed],axis=0)
            for inv in [0,1]:
                new=(a[j,seed] ^ flip ^ inv).astype(np.int8)
                aa=a[:,seed].copy()
                aa[j]=new
                ee=err[seed]+u[j]*(new-a[j,seed])
                upper=solve_slice(aa,ee,tol[seed])
                trials.append(dict(j=j,wires=wires,inv=inv,upper=upper))
        del x
    trials.sort(key=lambda t:-t['upper'])
    print('screen',trials[:6],flush=True)
    (folder/'sign_screen.json').write_text(json.dumps(trials,indent=1))
    accepted=[]
    for rec in trials:
        if rec['upper']<base+50: break
        j=rec['j']
        q=z[f'gate{j}']
        y=B.unpack_bits(np.bitwise_xor.reduce(q[rec['wires']],axis=0),B.MAX_X)
        new=(a[j]^y^rec['inv']).astype(np.int8)
        m=a.copy()
        m[j]=new
        e=err+u[j]*(new-a[j])
        w=np.unique(np.r_[cuts,np.argpartition(tol-np.abs(e),511)[:511]])
        upper=solve_slice(m[:,w],e[w],tol[w])
        rec['bound2']=upper
        if upper<base+50: continue
        result,active=fit(m,e,tol,seed=w,stop_if_infeasible=True)
        cuts=np.unique(np.r_[cuts,active])
        if 'margin' in result and result['margin']>base:
            result.update(rec)
            result['synth_equivalent']=charge(len(a),result['margin'])
            print('record',result,flush=True)
            base=result['margin']
            accepted.append(result)
            (folder/'best_sign.json').write_text(json.dumps(accepted,indent=1))
    (folder/'sign_screen.json').write_text(json.dumps(trials,indent=1))
    print('end',base,'improved',len(accepted),flush=True)
if __name__=='__main__': search(Path(sys.argv[1]))
