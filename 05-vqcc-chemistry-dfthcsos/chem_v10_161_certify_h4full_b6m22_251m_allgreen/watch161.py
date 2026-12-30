# SPDX-License-Identifier: Apache-2.0
from run161 import *
import ctypes as ct,time
k=limit.k
k.OpenProcess.restype=ct.c_void_p
tasks={}
for arg in sys.argv[2:]:
    pid=int(arg)
    handle=ct.c_void_p(k.OpenProcess(0x00100410,False,pid))
    if not handle.value:continue
    tasks[pid]=handle
while tasks:
    rows=[]
    for pid,handle in list(tasks.items()):
        if k.WaitForSingleObject(handle,0)==0:
            del tasks[pid]
            k.CloseHandle(handle)
            continue
        lo,hi,flags=ct.c_size_t(),ct.c_size_t(),ct.c_ulong()
        assert k.GetProcessWorkingSetSizeEx(handle,ct.byref(lo),ct.byref(hi),ct.byref(flags))
        v=(ct.c_size_t*11)()
        assert ct.windll.psapi.GetProcessMemoryInfo(handle,v,ct.sizeof(v))
        assert 0<hi.value<=220000000 and flags.value&4 and v[1]<=240000000
        rows.append(dict(ts_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),pid=pid,peak_rss_bytes=v[1],ws_cap_bytes=hi.value,flags=flags.value))
    with open('logs/monitor.jsonl','a') as f:
        for record in rows:f.write(json.dumps(record)+'\n')
    if tasks:time.sleep(20)
