# Modified for Astra 102. Hard working set capped at 884 MiB, accounting headroom to 900 MiB.
# Astra 96: request 884 MiB, allow four MiB accounting margin.
# Astra 95: physical pass gate, no historical lambda filter.
# SPDX-License-Identifier: Apache-2.0
"""Isolated verifier receipts. --raw never consults a reference cache."""
import sys,os,time
from working_set import limit_rss,peak_rss
limit_rss(884)
from readback import PINS,HERE,dm,ref,load,np,json,digest,Path
import states
from physics import Raw,unpack,tensor,gap_retract,rotate,savejson,decode
from costs90 import resource,cp
def checkenv():
    assert 'torch' not in sys.modules and os.environ['CUDA_VISIBLE_DEVICES']=='-1'
    assert all(os.environ[k]=='1' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    assert peak_rss()<=900*1024**2,peak_rss()
    assert digest(cp.__file__)=='7f1e190c42fc5325f3e6689fbbef51f95b0cb12f1c828cda92b6c088e72206da'
def cpu_info():
    checkenv()
    return dict(pid=os.getpid(),parent=os.getppid(),CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],torch_imported=False,peak_host_bytes=peak_rss(),script_sha256=digest(__file__))
def exact_pass(v):
    return bool(v['gap_in_domain'] and 3.914898<v['E_gap']<=2*v['Lambda'] and v['Lambda']>49 and
                max(v['error_1'],v['error_2'])<=.020)
def table(path,inputs):
    raw,fixed=inputs
    params=ref.load_factorization(path)
    with np.load(path,allow_pickle=False) as z:
        q,e,w=z['angle_words'],z['tree_edges'],z['W']
        if 'brot' in z:assert int(z['brot'])==7
        assert q.dtype==np.uint8 and q.max()<128 and q.shape==(76+w.shape[0]*w.shape[1],75)
        assert e.shape==(75,2) and e.dtype==np.int64 and w.dtype==np.float64
        assert all(np.array_equal(z[k],fixed[k]) for k in ('Hsym_lower','H1_I'))
        dev=np.max(abs(params['U'].reshape(-1,76)-decode(q[76:],e)))
        assert dev<1.e-13
    s=dm.symmetric_from_lower(fixed['Hsym_lower'],76).astype(float)
    beta=float(fixed['H1_I'].item())-np.trace(s)/2
    v=dm.evaluate_dfthc_angle_words(q,w,params['H2_I']-w.sum(1),s,beta,raw,brot=7,tree_edges=e,energy_upper=ref.UPPER_ENERGY)
    return dict(path=os.path.relpath(path,HERE).replace('\\','/'),sha256=digest(path),shape=list(w.shape),kind='angle_words',brot=7,
        checker='dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_angle_words',input_sha256=PINS,
        addresses=len(q),max_U_difference=dev,official=v,passes=exact_pass(v),resources=resource(*w.shape),process=cpu_info())
def main():
    checkenv()
    if sys.argv[1]=='--raw':
        assert PINS==dict(FCIDUMP=digest(ref.PACKAGED_FCIDUMP),shifts=digest(ref.PACKAGED_FIXED_SHIFTS),checker=digest(dm.__file__),reference=digest(ref.__file__))
        inputs=ref.load_reference(ref.check_fcidump()),ref.load_fixed_shifts()
        original=Path(sys.argv[2])
        prev=json.loads(original.read_text())
        rec=table(HERE/prev['path'],inputs)
        assert rec['sha256']==prev['sha256'] and rec['official']==prev['official'] and rec['passes']
        rec.update(reference_reparsed=True,original_receipt_sha256=digest(original),metrics_equal_exactly=True,
            raw_FCIDUMP=str(ref.PACKAGED_FCIDUMP))
        savejson(HERE/'independent_best.json',rec)
        print(rec)
        return
    inputs=load()
    for path in sys.argv[1:]:
        path=Path(path).resolve()
        assert path.is_relative_to(HERE)
        rec=table(path,inputs)
        savejson(path.with_suffix(".cpu.json"),rec)
        print(rec["path"],rec["official"],rec["passes"],rec["process"])
if __name__=="__main__":main()


