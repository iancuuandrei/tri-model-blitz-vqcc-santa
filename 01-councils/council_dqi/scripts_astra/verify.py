# SPDX-License-Identifier: Apache-2.0
"""Run serially with native python -B -S verify.py. No external dependencies."""
import ctypes, sys, json, os, hashlib
from pathlib import Path
if not __debug__:
    raise RuntimeError('Assertions are required')
def begin():
    if os.name!='nt':return
    from ctypes import wintypes as w
    k=ctypes.WinDLL('kernel32',use_last_error=True)
    k.GetCurrentProcess.restype=w.HANDLE
    k.CreateJobObjectW.restype=w.HANDLE
    k.SetInformationJobObject.argtypes=[w.HANDLE,ctypes.c_int,ctypes.c_void_p,w.DWORD]
    k.AssignProcessToJobObject.argtypes=[w.HANDLE,w.HANDLE]
    assert ctypes.sizeof(ctypes.c_void_p)==8
    global job
    job=k.CreateJobObjectW(None,None)
    buf=ctypes.create_string_buffer(144)
    w.DWORD.from_buffer(buf,16).value=0x100
    ctypes.c_size_t.from_buffer(buf,112).value=180_000_000
    if not(job and k.SetInformationJobObject(job,9,buf,len(buf)) and k.AssignProcessToJobObject(job,k.GetCurrentProcess())):
        raise ctypes.WinError(ctypes.get_last_error())
def peak():
    if os.name!='nt':return None
    from ctypes import wintypes as w
    k=ctypes.WinDLL('kernel32')
    k.GetCurrentProcess.restype=w.HANDLE
    f=ctypes.WinDLL('psapi').GetProcessMemoryInfo
    f.argtypes=[w.HANDLE,ctypes.c_void_p,w.DWORD]
    b=ctypes.create_string_buffer(80)
    assert f(k.GetCurrentProcess(),b,80)
    return ctypes.c_size_t.from_buffer(b,8).value
if __name__=='__main__':
    begin()
    import ledger,extract,pivot,tensor_check,synthesis,hermite,stream
    folder=Path(__file__).resolve().parent
    data={}
    for m in (ledger,tensor_check,pivot,extract,synthesis,stream,hermite):
        data[m.__name__]=m.run()
        print(m.__name__,'ok',peak(),flush=True)
    assert data['ledger']['projection_savings']==sum(x['saved_raw']for x in data['pivot'].values())+data['extract']['conservative_saving']+data['hermite']['delta_static']
    data['source_script_hashes']={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.glob('*.py'))}
    data['peak_working_set_bytes']=peak()
    data['process_limit_bytes']=180_000_000 if os.name=='nt' else None
    (folder/'results.json').write_text(json.dumps(data,indent=2)+'\n',encoding='utf-8')

