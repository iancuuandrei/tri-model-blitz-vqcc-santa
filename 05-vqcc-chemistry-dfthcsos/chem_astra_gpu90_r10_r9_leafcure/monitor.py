# SPDX-License-Identifier: Apache-2.0
"""Native Windows GPU sampling and stage boundaries. No GPU runtime is initialized."""
import csv, datetime, time, sys, os, subprocess, json, ctypes
from pathlib import Path
HERE=Path(__file__).resolve().parent
def sample(name,stage,event,pid):
    d=subprocess.check_output(["nvidia-smi","-i","0","--query-gpu=memory.used,memory.free,utilization.gpu,temperature.gpu","--format=csv,noheader,nounits"],text=True)
    values=list(map(int,d.split(',')))
    p=HERE/'devices.csv'
    with p.open('a',newline='') as f:
        writer=csv.writer(f)
        if f.tell()==0: writer.writerow(['date','name','stage','event','pid','used_MiB','free_MiB','util_percent','degC'])
        writer.writerow([datetime.datetime.now().astimezone().isoformat(),name,stage,event,pid,*values])
    return values
def terminal(name,stage,pid):
    vals=sample(name,stage,'after',pid)
    for i in range(10):
        if vals[0]==0: break
        time.sleep(1)
        vals=sample(name,stage,'after_wait',pid)
    print(name,stage,'after',vals,flush=True)
    return vals
def observe(name,stage,pid):
    kernel=ctypes.WinDLL("kernel32",use_last_error=True)
    kernel.OpenProcess.restype=ctypes.c_void_p
    handle=kernel.OpenProcess(0x00100000,False,pid)
    assert handle
    while True:
        sample(name,stage,'run',pid)
        v=kernel.WaitForSingleObject(ctypes.c_void_p(handle),10000)
        if not v: break
        assert v==258
    kernel.CloseHandle(ctypes.c_void_p(handle))
    terminal(name,stage,pid)
if __name__=="__main__":
    observe(sys.argv[1],sys.argv[2],int(sys.argv[3]))
