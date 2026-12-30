# SPDX-License-Identifier: Apache-2.0
"""Re-evaluate every corrected continuous state after one independent raw parse."""
from working_set import limit_rss,peak_rss
limit_rss(1100)
from readback import os,sys,json,np,dm,ref,digest,HERE,PINS
import states,time
def replay():
    assert 'torch' not in sys.modules and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    assert all(os.environ[k]=='1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    assert PINS==dict(FCIDUMP=digest(ref.PACKAGED_FCIDUMP),shifts=digest(ref.PACKAGED_FIXED_SHIFTS),checker=digest(dm.__file__),reference=digest(ref.__file__))
    start=time.monotonic()
    raw=ref.load_reference(ref.check_fcidump())
    fixed=ref.load_fixed_shifts()
    s=dm.symmetric_from_lower(fixed['Hsym_lower'],76).astype(np.float64)
    beta=float(fixed['H1_I'].item())-np.trace(s)/2
    checks=[]
    for f in sorted((HERE/'runs').glob('*/s*/cpu.json')):
        rec=json.loads(f.read_text())
        folder=f.parent/'corrected'
        assert rec['corrected_sha256']==digest(folder/'state.json')
        z=states.read(folder)
        v=dm.evaluate_dfthc_vectors(np.vstack([z['one'],z['u']]),z['w'],z['o'],s,beta,raw,energy_upper=ref.UPPER_ENERGY)
        assert v==rec['official'],(f,v,rec['official'])
        checks.append(dict(source=rec['source'],receipt_sha256=digest(f),state_sha256=rec['corrected_sha256'],matches_exactly=True,
                           e_c_mHa=1000*v['error_2'],lambda_eff=v['lambda_eff']))
    assert len(checks)>0 and peak_rss()<1.3*1024**3 and 'torch' not in sys.modules
    out=dict(checked=len(checks),raw_FCIDUMP=str(ref.PACKAGED_FCIDUMP),input_sha256=PINS,reference_reparsed=True,
             checker='dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_vectors',checks=checks,
             process=dict(pid=os.getpid(),CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],torch_imported=False,
                          wall_s=time.monotonic()-start,peak_host_bytes=peak_rss(),script_sha256=digest(__file__)))
    print('Exact matches',len(checks),out['process'],flush=True)
    if '--dry' not in sys.argv:(HERE/'raw_audit.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':replay()
