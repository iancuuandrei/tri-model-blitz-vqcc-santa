# SPDX-License-Identifier: Apache-2.0
"""Run native jobs strictly one at a time, retaining logs and device samples."""
import os,sys,subprocess
from pathlib import Path
from monitor import terminal,sample
HERE=Path(__file__).resolve().parent
def run(name,stage,*args):
    worker="train.py" if stage=="continuous" else "experiment.py"
    log=HERE/('job_'+name+'_'+stage+'.log')
    if sample(name,stage,'before',0)[0]!=0: raise RuntimeError("Device busy")
    with log.open('x') as out:
        p=subprocess.Popen([sys.executable,'-B','-u',worker,name,stage,*args],cwd=HERE,stdout=out,stderr=subprocess.STDOUT)
        print(name,stage,'pid',p.pid,flush=True)
        while True:
            try:
                status=p.wait(timeout=12)
                break
            except subprocess.TimeoutExpired:
                v=sample(name,stage,'run',p.pid)
                if v[0]>4096:
                    print("Device cap exceeded",v,flush=True)
                    raise RuntimeError('VRAM')
        if terminal(name,stage,p.pid)[0] or status: raise RuntimeError((name,stage,status))
    print((HERE/'runs'/name/stage/'report.json').read_text(),flush=True)
if __name__=='__main__':
    for job in sys.argv[1:]:
        run(*job.split('/'))
