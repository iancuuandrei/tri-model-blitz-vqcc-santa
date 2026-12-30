# SPDX-License-Identifier: Apache-2.0
import ctypes,ctypes.util,os,sys,json,hashlib
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
def nvrtc(lib,version):
    major=version.split('.')[0]
    dirs=[lib,lib.parents[1]/'nvidia/cuda_nvrtc/lib',lib.parents[1]/'nvidia/cu13/lib',Path('/usr/local/cuda/lib64')]
    files=[f for d in dirs for f in sorted(d.glob('libnvrtc*.so*')) if 'builtins' not in f.name and 'alt' not in f.name]
    candidates=[f for f in files if '.so.'+major in f.name]+[f'libnvrtc.so.{major}',*files,ctypes.util.find_library('nvrtc'),'libnvrtc.so.12','libnvrtc.so']
    errors=[]
    for f in dict.fromkeys(candidates):
        if not f:continue
        try:
            rtc=ctypes.CDLL(str(f))
            _=rtc.nvrtcGetCUBIN
            print('NVRTC',f,flush=True)
            return rtc
        except (OSError,AttributeError) as e:errors.append(str(e))
    raise RuntimeError(errors)
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check_inputs(cold_only=False):
    import states
    pins=json.loads((ROOT/'inputs.json').read_text())
    if cold_only:pins={k:v for k,v in pins.items() if k.startswith("cold/")}
    for name,h in pins.items():
        if sha(ROOT/name)!=h:raise ValueError(name)
    for name,r,c in [('k137',11,37),('r10',10,43),('r9',9,48)]:
        a=states.read(ROOT/'cold'/name)
        assert a['w'].shape==(r,127,c) and a['u'].shape==(r*127,76)
        assert np.array_equal(a['tie'].ravel(),np.arange(r*127))
        assert np.max(abs(np.linalg.norm(a['u'],axis=1)-1))<1e-10
    print('Verified input SHA-256 pins',len(pins))
def waves(size,density):
    # Retain exact #96 anchors. The first 308 available integer counts cannot hold 480 locks.
    n=(240,248,248,248,60,100) if density==1280 else (300,530,568,570,60,100)
    assert density in (1280,2560)
    out=[]
    for end,k in zip((332,1072,3462,11182,25008,size),n):
        start=out[-1] if out else 24
        for c in np.rint(np.geomspace(start,end,k+1)[1:]):
            out.append(max(int(c),out[-1]+1 if out else 24))
        assert out[-1]==end
    assert len(set(out))==len(out)==sum(n)
    return out
def atomic_json(path,obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False,default=lambda v:v.item())+'\n')
    os.replace(tmp,path)
def snapshot(path,meta,**arrays):
    import states
    import tempfile
    path.parent.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=path.parent,prefix='.pending') as stage:
        temp=Path(stage)/'data'
        meta=dict(meta,state_sha256=states.save(temp,**arrays))
        atomic_json(temp/'run.json',meta)
        os.replace(temp,path)
def restore(path):
    import states
    m=json.loads((path/'run.json').read_text())
    if m['state_sha256']!=sha(path/'state.json'):raise ValueError(path)
    return m,states.read(path)
