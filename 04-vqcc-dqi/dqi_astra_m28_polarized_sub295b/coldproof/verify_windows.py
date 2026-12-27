# SPDX-License-Identifier: Apache-2.0
"""Independent fallback for the unchanged Python verifier when WSL is unavailable.
Uses Google's Windows Kickmix source build. Never creates a Linux receipt.
"""
import argparse,ctypes,os,json,sys,time,multiprocessing
from pathlib import Path
from validate import ROOT, SALTS, sha, save, emit

def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--threads',type=int,required=True,choices=[2])
    ap.add_argument('--project',type=Path,required=True)
    ap.add_argument('--native-dir',type=Path,default=ROOT/'tmp/native_src')
    ap.add_argument('--draws',type=int,nargs='+',choices=[0,1,2],default=[0,1,2])
    a=ap.parse_args()
    assert sys.platform=='win32' and 'fork' not in multiprocessing.get_all_start_methods()
    import ctypes.wintypes as wt
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.GetCurrentProcess.restype=wt.HANDLE
    proc=k.GetCurrentProcess()
    P=ctypes.c_size_t
    A=P()
    B=P()
    k.GetProcessAffinityMask.argtypes=[wt.HANDLE,ctypes.POINTER(P),ctypes.POINTER(P)]
    k.SetProcessAffinityMask.argtypes=[wt.HANDLE,P]
    assert k.GetProcessAffinityMask(proc,ctypes.byref(A),ctypes.byref(B))
    available=[i for i in range(8*ctypes.sizeof(P)) if A.value & (1<<i)]
    cpus=[8,19] if {8,19}<=set(available) else available[:2]
    assert len(cpus)==2 and k.SetProcessAffinityMask(proc,sum(1<<j for j in cpus))
    k.SetProcessWorkingSetSizeEx.argtypes=[wt.HANDLE,P,P,wt.DWORD]
    # QUOTA_LIMITS_HARDWS_MAX_ENABLE. The working set does not include paged-out memory.
    limit=3456<<20
    if not k.SetProcessWorkingSetSizeEx(proc,1<<20,limit,4):raise ctypes.WinError(ctypes.get_last_error())
    os.environ.update(OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',OMP_THREAD_LIMIT='1')
    verdir=a.project.resolve()/'data/official/verifiers'
    native=a.native_dir.resolve()
    sys.path[:0]=[str(native),str(verdir)]
    import kickmix as km
    from dqi import verify_submission_dqi as official
    ver=Path(official.__file__).resolve()
    lib=Path(km.__file__).resolve()
    assert ver==verdir/'dqi/verify_submission_dqi.py'
    assert sha(ver)=='f14274bc0943fb9769ddb01131be6063191a15009fe1caf1d4bdd9fd25194e65'
    assert lib.parent==native and lib.suffix=='.pyd'
    for name,digest in json.loads((ROOT/'native_hashes.json').read_text()).items():
        assert sha(native/name)==digest,name
    build=json.loads((ROOT/'stack/lowering.json').read_text())
    path=ROOT/build['selected']
    digest=sha(path)
    assert digest==build['sha256']==(ROOT/'EXPECTED.sha256').read_text().strip()
    dest=ROOT/'receipts/windows'
    dest.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    print('Google verifier',sha(ver),'native extension',sha(lib),'affinity',cpus,'working set',limit,'max_workers',a.threads,'execution serial',flush=True)
    print('reading',path,digest,flush=True)
    circuit=km.Circuit.from_file(str(path),format='kmb')
    spec=official.ProblemSpecDQI.benchmark_instance()
    assert spec.num_shots==102400 and spec.m==4095 and spec.n==70 and spec.degree==12
    print('read seconds',round(time.monotonic()-t0,2),'ops',len(circuit),flush=True)
    for i in a.draws:
        salt=SALTS[i]
        p=dest/f'official-{i}.json'
        meta=dest/f'verifier-run-{i}.json'
        if p.exists() and meta.exists():
            old=json.loads(p.read_text())
            assert old['verified_shots']==102400 and old['circuit_sha256']==digest
            assert json.loads(meta.read_text())['draws'][0]['salt']==salt
            continue
        t1=time.monotonic()
        print('starting',i,repr(salt),time.strftime('%Y-%m-%d %H:%M:%S'),flush=True)
        rpt=official.verify(circuit,spec,salt=salt,max_workers=a.threads)
        assert rpt['circuit_sha256']==digest and rpt['verified_shots']==102400
        emit('Windows '+str(i),rpt)
        save(p,rpt)
        draw=dict(salt=salt,draw=i,seconds=round(time.monotonic()-t1,2),status=rpt['status'],errors=rpt['value_errors']+rpt['phase_errors'])
        save(meta,dict(verifier=str(ver),verifier_sha256=sha(ver),kickmix=str(lib),kickmix_sha256=sha(lib),
                   circuit_sha256=digest,system='Windows',workers=a.threads,actual_workers=1,cpus=cpus,working_set_limit_bytes=limit,draws=[draw]))
        print('complete',draw,flush=True)
        alt=ROOT/f'receipts/full/engine-{i}.json'
        if alt.is_file():
            engine=json.loads(alt.read_text())
            diff={key:[engine.get(key),v] for key,v in rpt.items() if engine.get(key)!=v}
            print('engine differences',diff,flush=True)
if __name__=='__main__':run()
