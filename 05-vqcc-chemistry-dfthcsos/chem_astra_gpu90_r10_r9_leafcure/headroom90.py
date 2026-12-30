# SPDX-License-Identifier: Apache-2.0
"""Wait for system memory before starting the next private allocation."""
import ctypes as ct,time,os,sys,json
from pathlib import Path
class Memory(ct.Structure):
    _fields_=[('size',ct.c_uint32),('load',ct.c_uint32),('ram',ct.c_uint64),('avail',ct.c_uint64),('commit',ct.c_uint64),('left',ct.c_uint64),('other',ct.c_uint64*3)]
def probe():
    x=Memory()
    x.size=ct.sizeof(x)
    assert ct.windll.kernel32.GlobalMemoryStatusEx(ct.byref(x))
    return x.avail//(1<<20),x.left//(1<<20)
def wait(physical=550,commit=1024):
    path=Path(__file__).with_name('headroom.jsonl')
    count=0
    while True:
        free,room=probe()
        ok=free>=physical and room>=commit
        if ok or count%4==0:
            with path.open('a') as f:
                print(json.dumps(dict(pid=os.getpid(),wall=time.time(),entry=sys.argv[0],free_MiB=free,commit_left_MiB=room,ok=ok,checks=count+1)),file=f)
        if ok:break
        count+=1
        time.sleep(6)
if __name__=='__main__':print(probe())

