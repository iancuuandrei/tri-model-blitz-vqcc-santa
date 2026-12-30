# SPDX-License-Identifier: Apache-2.0
"""Load CPU modules first. Keep CUDA uninitialized until a sustained empty-device check."""
import sys,os,subprocess,time
from pathlib import Path
assert Path.cwd()==Path(__file__).resolve().parent
os.environ['TITAN_OUTPUT']=str(Path.cwd()/'runs_resume')
from main147 import *
import main147
assert not t.cuda.is_initialized()
def read_device():
    row=subprocess.check_output(['nvidia-smi','--query-gpu=timestamp,memory.used,memory.free','--format=csv,noheader,nounits','-i','0']).decode().strip()
    with open('receipts/idle147.csv','a') as f:f.write(row+'\n')
    return tuple(map(int,row.split(',')[-2:]))
def go():
    idle=0
    until=time.monotonic()+360
    while time.monotonic()<until:
        used,free=read_device()
        if used==0 and free>=5200:
            idle+=1
            if idle>=5:break
        else:idle=0
        time.sleep(3)
    else:
        print('No 12-second idle window. CUDA never initialized.',flush=True)
        return
    assert not t.cuda.is_initialized()
    print('Stable idle confirmed',read_device(),flush=True)
    main147.main()
if __name__=='__main__':go()
