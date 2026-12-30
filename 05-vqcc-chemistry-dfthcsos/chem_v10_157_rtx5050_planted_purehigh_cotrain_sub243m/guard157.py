# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import ctypes as ct,os,sys,subprocess,time,json,threading,hashlib
assert Path.cwd()==Path(__file__).resolve().parent
k=ct.WinDLL("kernel32",use_last_error=True)
if not k.SetProcessWorkingSetSizeEx(ct.c_void_p(-1),ct.c_size_t(2<<20),ct.c_size_t(870000000),4):raise ct.WinError(ct.get_last_error())
def pin():
    root=Path.cwd().parents[1]/'data/official/verifiers/dfthcsos'
    pins=json.loads(Path('official.json').read_text())
    assert pins['FeMoCo76o113e.fcidump']=='e5a48af746fd075026dec9e8f5df2d363802a121e8c53af9a0b984bde695e1bd'
    for name,value in pins.items():
        with open(root/name,'rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==value,name
def smi(kind='gpu',cols='memory.used'):
    return subprocess.check_output(['nvidia-smi','--query-'+kind+'='+cols,'--format=csv,noheader,nounits','-i','0'],timeout=8).decode().strip()
pause=threading.Event()
def watch():
    while not pause.is_set():
        try:
            used=int(smi())
            foreign=[p for p in smi('compute-apps','pid').splitlines() if p.strip().isdigit() and int(p)!=os.getpid()]
            with open('logs/gpu.jsonl','a') as f:print(json.dumps(dict(time=time.time(),pid=os.getpid(),used=used,foreign=foreign)),file=f)
            if foreign or used>=2360:pause.set()
        except Exception as e:
            print(e,flush=True);pause.set()
        pause.wait(.55)
def start():
    assert os.environ['TITAN_TF32']==os.environ['NVIDIA_TF32_OVERRIDE']=='0'
    pin()
    handle=k.CreateMutexW(None,False,'Local\\VQCC157')
    assert handle and ct.get_last_error()!=183
    if int(smi())!=0 or smi('compute-apps','pid'):
        print('device busy, clean deferral before CUDA startup',flush=True)
        sys.exit(0)
    import torch as t
    t.set_num_threads(1);t.set_num_interop_threads(1)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    assert '5050' in t.cuda.get_device_name()
    t.cuda.set_per_process_memory_fraction((1520<<20)/t.cuda.get_device_properties(0).total_memory)
    assert not t.backends.cuda.matmul.allow_tf32 and not t.backends.cudnn.allow_tf32
    from common import log
    log('device',name=t.cuda.get_device_name(),cap_mib=1520,tf32=False,argv=sys.argv)
    threading.Thread(target=watch,daemon=True).start()
def stopping():
    return pause.is_set() or Path('halt').exists()
def atomic(name,**data):
    import numpy as np
    path=Path(name);tmp=path.with_suffix('.tmp.npz')
    np.savez(tmp,**data);tmp.replace(path)
def done():
    from lm_engine import flush,stats,log
    flush();log('release',**stats());pause.set()


