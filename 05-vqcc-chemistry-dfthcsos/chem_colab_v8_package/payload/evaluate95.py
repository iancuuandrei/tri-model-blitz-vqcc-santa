# Colab V8 adaptation, Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""Isolated score-infrastructure CPU evaluation on the hash-pinned local FCIDUMP parse."""
from receipt92 import *
from physics import summary
def signs(y,w):
    eig=np.linalg.eigvalsh(unpack(y))
    purity=np.abs(eig.sum(1))/np.maximum(1e-30,np.abs(eig).sum(1))
    tax=.5*np.sum(abs(w).sum(1)**2-w.sum(1)**2)
    return dict(copy_tax=tax,min_purity=purity.min(),median_purity=np.median(purity),min_purity_sq=purity.min()**2,
                median_purity_sq=np.median(purity**2),indefinite=int(((eig[:,0]<-1e-10)&(eig[:,-1]>1e-10)).sum()))
def evaluate(folder,raw,inputs):
    run=json.loads((folder/'run.json').read_text())
    assert digest(folder/'state.json')==run['state_sha256']
    z=states.read(folder)
    u,w,tie=z['u'],z['w'],z['tie']
    assert np.array_equal(tie.ravel(),np.arange(len(u))) and np.max(abs(np.linalg.norm(u,axis=1)-1))<1e-10
    y=tensor(u,w,tie)
    pre_mha=1000*np.linalg.norm(y.T@y-raw.M)
    pre=signs(y,w)
    o,_=raw.offsets(y,w)
    w,o=gap_retract(raw,y,w,o)
    w,o=rotate(w,o,140)
    y=tensor(u,w,tie)
    one=np.linalg.eigh(raw.base-unpack(o.ravel()@y))[1].T
    v=dm.evaluate_dfthc_vectors(np.vstack([one,u]),w,o,raw.S,raw.beta,inputs,energy_upper=ref.UPPER_ENERGY)
    err=1000*np.linalg.norm(y.T@y-raw.M)
    assert abs(err-1000*v['error_2'])<1e-7
    f=folder/'corrected.npz'
    np.savez(f,u=u,w=w,tie=tie,edges=z['edges'],o=o,one=one)
    cost=resource(*w.shape)
    # Matched 3817-pass comparator, subtract one CCX per missing bank per loader as an explicit scenario.
    n=3817+15*(cost['H16']-93)
    walk=cost['T_nl']+2*n
    rec=dict(**run,pre_gap_mHa=pre_mha,unrotated=pre,**signs(y,w),official=v,kind='continuous',e_c_mHa=err,
        checker='dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_vectors',process=cpu_info(),inputs=PINS,corrected_sha256=digest(f),
        resources=cost,scenario_pass_ccx=n,scenario_walk=walk,projected_factor=v['lambda_eff']*cost['Q']*walk,
        equal_pass_factor=v['lambda_eff']*cost['Q']*(cost['T_nl']+2*3817),status_tag='VERIFIED')
    savejson(folder/'cpu.json',rec)
    print(run['shape'],run['beta'],err,v,rec['copy_tax'],rec['median_purity'],rec['projected_factor'],rec['process']['peak_host_bytes'],flush=True)
def main():
    checkenv()
    raw=Raw();raw.dual()
    inputs=load()[0]
    for path in sys.argv[1:]:
        folder=(HERE/path).resolve()
        assert folder.is_relative_to(HERE/'runs')
        if (folder/'run.json').exists():evaluate(folder,raw,inputs)
        else:
            for z in sorted(folder.glob('b*/run.json')):
                if not (z.parent/'cpu.json').exists():evaluate(z.parent,raw,inputs)
if __name__=='__main__':main()
