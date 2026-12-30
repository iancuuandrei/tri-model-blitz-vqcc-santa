# SPDX-License-Identifier: Apache-2.0
"""Fresh unmodified FCIDUMP parse. No calls to the optimization or cache readers."""
import os,sys,json,time
from working_set import limit_rss,peak_rss
limit_rss(1100)
from readback import dm,ref,np,HERE,Path,digest,PINS,check,encode
import states
def replay(source):
    start=time.monotonic()
    assert os.environ['CUDA_VISIBLE_DEVICES']=='-1' and 'torch' not in sys.modules
    assert all(os.environ[k]=='1' for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'))
    assert PINS==dict(FCIDUMP=digest(ref.PACKAGED_FCIDUMP),shifts=digest(ref.PACKAGED_FIXED_SHIFTS),checker=digest(dm.__file__),reference=digest(ref.__file__))
    raw=ref.load_reference(ref.check_fcidump())
    fixed=ref.load_fixed_shifts()
    original={key:digest(HERE/'fci_cache'/(key+'.npy')) for key in raw}
    for key in raw:
        x=np.load(HERE/'fci_cache'/(key+'.npy'),allow_pickle=False,mmap_mode='r')
        assert np.asarray(raw[key]).dtype==x.dtype and np.array_equal(np.asarray(raw[key]),x)
    del x
    if source.is_dir():
        receipt=source/'cpu.json'
        prev=json.loads(receipt.read_text())
        assert prev['corrected_sha256']==digest(source/'corrected/state.json')
        z=states.read(source/'corrected')
        u,w,o,one=(z[k] for k in ('u','w','o','one'))
        s=dm.symmetric_from_lower(fixed['Hsym_lower'],76).astype(np.float64)
        beta=float(fixed['H1_I'].item())-np.trace(s)/2
        out=dm.evaluate_dfthc_vectors(np.concatenate((one,u)),w,o,s,beta,raw,energy_upper=ref.UPPER_ENERGY)
        rec=dict(kind='continuous_vectors',shape=list(w.shape),corrected_sha256=prev['corrected_sha256'],
                 official=out,e_c_mHa=1000*out['error_2'],seven_bit_pass=None,checker='dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_vectors')
    else:
        receipt=source.parent/'dfthc_math.json'
        prev=json.loads(receipt.read_text())
        rec=check((raw,fixed),source)
        assert prev['archive_sha256']==rec['archive_sha256'] and rec['post_sign']==prev['post_sign']
        rec['kind']='seven_bit'
    assert rec['official']==prev['official']
    assert 'torch' not in sys.modules and peak_rss() < 1.3*1024**3
    rec.update(reference_reparsed=True,reference_equal_to_local_cache=True,cached_files_sha256=original,
         input_sha256=PINS,source=source.relative_to(HERE).as_posix(),original_receipt_sha256=digest(receipt),
         metrics_equal_exactly=True,script_sha256=digest(__file__),raw_FCIDUMP=str(ref.PACKAGED_FCIDUMP),
         replay_process=dict(pid=os.getpid(),CUDA_VISIBLE_DEVICES=os.environ['CUDA_VISIBLE_DEVICES'],
          torch_imported=False,peak_host_bytes=peak_rss(),wall_s=time.monotonic()-start))
    return rec
if __name__=='__main__':
    if len(sys.argv)>1: path=(HERE/sys.argv[1]).resolve()
    else:
        from ledger91 import collect
        rows,summary,ranked=collect()
        best=min((e['endpoint'] for e in summary.values()),key=lambda r:r['e_c_mHa'])
        path=HERE/best['path']
    assert path.is_relative_to(HERE)
    limit_rss(1100)
    v=replay(path)
    print(v['source'],v['official'],v['replay_process'])
    if '--dry' not in sys.argv: (HERE/'independent_best.json').write_text(json.dumps(json.loads(encode(v)),indent=2)+'\n')

