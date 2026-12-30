# SPDX-License-Identifier: Apache-2.0
"""Optional physical-word refinement on the fully locked grid. The SHL ledgers remain immutable."""
from polish96 import *
from weights94 import exact_refit
from scipy.linalg import orthogonal_procrustes
def solve(parent,name,cycles):
    checkenv()
    folder=HERE/'runs'/parent
    original=json.loads((folder/'cpu.json').read_text())
    assert digest(folder/'grid.npz')==original['rows'][-1]['grid_sha256']
    z=dict(np.load(folder/'grid.npz'));q,w,e=z['q'],z['w'],z['e']
    inputs=load()[0];x=Raw();x.dual();x.e=e
    d=HERE/'free'/name;d.mkdir(parents=True)
    full=np.vstack((OFF[:76].copy(),q))
    rows=[]
    def record(label):
        u=decode(full[76:],e)
        y=y_of(u,w)
        o,_=x.offsets(y,w)
        wr,orr=gap_retract(x,y,w,o)
        wr,orr=rotate(wr,orr,140)
        yh=y_of(u,wr)
        one=np.linalg.eigh(x.base-unpack(orr.ravel()@yh))[1].T
        v=dm.evaluate_dfthc_vectors(np.vstack([one,u]),wr,orr,x.S,x.beta,inputs,energy_upper=ref.UPPER_ENERGY)
        np.savez(d/(label+'.npz'),q=full[76:],w=w,e=e)
        r=dict(state=label,grid_sha256=digest(d/(label+'.npz')),e2_mHa=1000*np.linalg.norm(y.T@y-x.M),target_mHa=1000*np.linalg.norm(y.T@y-x.target),corrected_mHa=1000*v['error_2'],official=v,process=cpu_info())
        rows.append(r);savejson(d/'trials.json',rows)
        print(label,r['target_mHa'],r['e2_mHa'],r['corrected_mHa'],v['lambda_eff'],flush=True)
    record('start')
    for i in range(cycles):
        full=two(x,full,w,[],10)
        before=w
        w=exact_refit(decode(full[76:],e),w,x.target,8)
        record('block'+str(i))
    print('done',cpu_info(),flush=True)
if __name__=='__main__':solve(sys.argv[1],sys.argv[2],int(sys.argv[3]))
