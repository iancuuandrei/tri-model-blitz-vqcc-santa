# SPDX-License-Identifier: Apache-2.0
"""Isolated continuous readback using the unmodified official vector evaluator."""
import sys,os,time
from working_set import limit_rss,peak_rss
limit_rss(1100)
from physics import Raw,unpack,tensor,gap_retract,rotate,savejson
from readback import dm,ref,np,HERE,Path,digest,PINS,json
import states
from costs90 import resource,cp
def validate_env():
    assert 'torch' not in sys.modules and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    assert all(os.environ[k]=='1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    assert peak_rss()<1.3*1024**3
    assert digest(cp.__file__)=='7f1e190c42fc5325f3e6689fbbef51f95b0cb12f1c828cda92b6c088e72206da'
def metrics(inputs,u,w,o,s,beta):
    y=tensor(u,w,np.arange(len(u)).reshape(w.shape[:2]))
    base=inputs['h1_thc']-.5*inputs['electrons']*s+beta*np.eye(76)
    rows=np.linalg.eigh(base-unpack(o.ravel()@y))[1].T
    v=dm.evaluate_dfthc_vectors(np.vstack((rows,u)),w,o,s,beta,inputs,energy_upper=ref.UPPER_ENERGY)
    assert v['gap_in_domain'] and np.isfinite(v['lambda_eff'])
    return v,rows
def evaluate(folder):
    start=time.monotonic()
    validate_env()
    z=states.read(folder)
    u,w,tie=z['u'],z['w'],z['tie']
    assert np.array_equal(tie,np.arange(len(u)).reshape(w.shape[:2]))
    assert np.max(abs(np.linalg.norm(u,axis=1)-1))<1e-10
    raw=Raw()
    raw.dual()
    y=tensor(u,w,tie)
    o,_=raw.offsets(y,w)
    wc,oc=gap_retract(raw,y,w,o)
    wc,oc=rotate(wc,oc)
    s,beta=raw.S,raw.beta
    del raw,y
    inputs=__import__('fcicache90').reference(ref)
    orig,_=metrics(inputs,u,w,o,s,beta)
    fixed,one=metrics(inputs,u,wc,oc,s,beta)
    dest=folder/'corrected'
    sha=states.save(dest,u=u,w=wc,o=oc,one=one)
    validate_env()
    return dict(shape=list(w.shape),source=folder.relative_to(HERE).as_posix(),state_sha256=digest(folder/'state.json'),
        corrected_sha256=sha,tag='continuous_vectors',steps=int(folder.name[1:]),raw=orig,official=fixed,
        e_c_mHa=1000*fixed['error_2'],lambda_eff=fixed['lambda_eff'],resource=resource(*w.shape),
        input_sha256=PINS,checker='dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_vectors',
        process=dict(pid=os.getpid(),parent=os.getppid(),CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],
          torch_imported='torch' in sys.modules,peak_host_bytes=peak_rss(),script_sha256=digest(__file__),wall_s=time.monotonic()-start))
if __name__=='__main__':
    folder=Path(sys.argv[1]).resolve()
    v=evaluate(folder)
    savejson(folder/'cpu.json',v)
    print(v['source'],v['e_c_mHa'],v['lambda_eff'],v['process'],flush=True)
