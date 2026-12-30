# SPDX-License-Identifier: Apache-2.0
from device import boot,done,guard,log,save,ROOT,time,gc,sys,os
tag=sys.argv[1]
t=boot()
def work():
    from discrete import Problem,Grid,stats,flush
    import traceback
    p=Problem()
    p.chem.M=__import__('numpy').load(ROOT.parent/'chem_v9_106_gpu_v9_locking_strike'/'M.npy',mmap_mode='r')
    end=time.monotonic()+360
    log('ready',tag=tag,**stats())
    while time.monotonic()<end:
        files=sorted((ROOT/'queue').glob('*.py'))
        if not files:
            if (ROOT/'queue'/'stop').exists():break
            time.sleep(2)
            continue
        file=files[0]
        dest=ROOT/'runs'/file.name
        file.replace(dest)
        try:
            guard(t)
            exec(compile(dest.read_text(encoding="utf-8-sig"),str(dest),'exec'),dict(p=p))
        except Exception as exc:
            traceback.print_exc()
            log('failure',file=dest.name,error=repr(exc))
        flush()
        log('idle',file=dest.name,**stats())
        end=time.monotonic()+240
try:work()
finally:done(t,tag)
