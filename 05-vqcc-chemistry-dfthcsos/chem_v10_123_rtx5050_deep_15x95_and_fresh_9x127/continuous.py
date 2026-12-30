# Modified #123 for nested C+4 runs and the two original checkpoints.
# SPDX-License-Identifier: Apache-2.0
"""Single native CPU process. Reparse official FCIDUMP and replay every saved shape."""
from common import *
import gc
from dfthcsos.scoreinfra import costs_prepare as cp
def resources(shape,eff):
    r,b,c=shape
    g=cp.SpinFreeData_V1(N=N,R=r,B=b,C=c,chi=10,beta=7)
    a=N+r*b
    costs=[g.outer_state_prep_qubit_cost(),g.inner_state_prep_qubit_cost()]
    persistent=35+sum(int(z['persistent']) for z in costs)
    temp=max(128-35-(a-1).bit_length(),*(int(z['temporary']) for z in costs))
    Q=persistent+temp
    outer,inner,givens=int(g.outer_state_prep()),int(g.inner_state_prep()),int(g.givens_rotations())
    nl=outer+inner+givens
    def score(p):return eff*(nl+2*p)*Q
    projection={str(i):score(i) for i in [3217,3400,3500,3603,3628,3795,3944,4052,4070]}
    thresholds={}
    for limit in [212800000,218000000,222000000,225000000,230000000,236000000,238000000,243996000,244000000,259430000]:
        p=math.ceil(.5*(limit/eff/Q-nl))-1
        assert score(p)<limit<=score(p+1)
        thresholds[str(limit)]=dict(max_pass_ccx=p,projected_score=score(p),one_more=score(p+1))
    return dict(A=a,H8=(a+7)//8,H16=(a+15)//16,Q=Q,persistent=persistent,temporary=temp,T_nl=nl,
        outer=outer,inner=inner,givens=givens,chi=10,beta=7,J=5,width=128,scenarios=projection,thresholds=thresholds)
def evaluate(path,raw,f,s,beta):
    info=json.loads(path.with_suffix('.json').read_text())
    assert sha(path)==info['sha256']
    z=ref.load_factorization(path)
    assert all(v.dtype==np.float64 and np.isfinite(v).all() for v in z.values())
    assert all(np.array_equal(z[k].ravel(),f[k].ravel()) for k in ('H1_I','Hsym_lower'))
    u,w,o=z['U'],z['W'],z['H2_I']
    assert list(w.shape)==info['shape']
    assert np.abs(np.linalg.norm(u,axis=2)-1).max()<2.e-12
    x=dm.reconstruct_x(u,w)
    x=np.tril(x)+tril_transpose(x)
    h=dm.build_h1_prime(raw['h1_thc'],s,beta,raw['electrons'],o,x)
    one=np.linalg.eigh(h)[1].T
    del x
    v=dm.evaluate_dfthc_vectors(np.vstack([one,u.reshape(-1,N)]),w,o,s,beta,raw,energy_upper=ref.UPPER_ENERGY)
    err=1000*v['error_2']
    assert v['gap_in_domain'] and v['E_gap']>3.914898 and v['Lambda']>49 and v['error_1']<1e-10
    assert abs(err-info['e_c_mHa'])<2e-8 and abs(v['lambda_eff']-info['lambda_eff'])<1e-8
    rec=dict(file=str(path),sha256=sha(path),stage=info['stage'],shape=info['shape'],e_c_mHa=err,
          official=v,packed_delta_mHa=err-info['e_c_mHa'],resources=resources(w.shape,v['lambda_eff']),
          angle_lock_trigger=err<=13.0 and v['lambda_eff']<46.98,within_14_5=err<=14.5,
          within_continuous_limits=err<=20 and v['error_1']<=.020)
    return rec
def tril_transpose(x):return np.swapaxes(np.tril(x,-1),-1,-2)
def main():
    assert 'torch' not in sys.modules and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    started=time.time()
    pins=dict(FCIDUMP=sha(ref.PACKAGED_FCIDUMP),shifts=sha(ref.PACKAGED_FIXED_SHIFTS),checker=sha(dm.__file__),parser=sha(ref.__file__),costs=sha(cp.__file__))
    assert pins['checker']=='ae82898d47a7a86b96378fb906e0f8a9f46003065cf19c7c09952a123b5b5af8'
    assert pins['parser']=='a2d5a63191d655729e29f0fde1e85fe4630bf896a91a63bb894d8d7daf71ed39'
    assert pins['costs']=='7f1e190c42fc5325f3e6689fbbef51f95b0cb12f1c828cda92b6c088e72206da'
    raw=ref.load_reference(ref.check_fcidump())
    f,s,beta=fixed()
    checks=[]
    log('parsed',pins=pins)
    for path in sorted((ROOT/'checkpoints').glob('*/*.npz'))+[(ROOT.parent/'chem_v9_105_gpu_lm_shape_strike'/'checkpoints'/n) for n in ('9_127_45.npz','15_95_29.npz')]:
        if path.name.endswith('.fit.npz'):continue
        row=evaluate(path,raw,f,s,beta)
        gc.collect()
        checks.append(row)
        # All input checkpoints stay read only.
        log('verified',path=path.name,e_c=row['e_c_mHa'],lambda_eff=row['official']['lambda_eff'])
        assert peak()<=850000000
    assert checks
    save('continuous_replay.json',dict(inputs=pins,checker='dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_vectors',
         reference='reference.load_reference(reference.check_fcidump())',pid=os.getpid(),start=started,seconds=time.time()-started,
         source=sha(__file__),peak_bytes=peak(),checks=checks))
if __name__=='__main__':main()


