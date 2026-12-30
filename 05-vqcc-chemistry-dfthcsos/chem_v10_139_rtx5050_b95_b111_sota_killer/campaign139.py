# SPDX-License-Identifier: Apache-2.0
"""Serial worker launcher with durable stage receipts and sampled device usage."""
import os,subprocess,sys,json,time,ctypes
from pathlib import Path
assert Path.cwd()==Path(__file__).resolve().parent
gpu=r'D:\tri-model-blitz\00-alphaevolve-arena\sota_infra\win_gpu_venv\Scripts\python.exe'
def sample(tag):
    a,b=map(int,subprocess.check_output(['nvidia-smi','--query-gpu=memory.used,memory.free','--format=csv,noheader,nounits','-i','0']).decode().strip().split(','))
    with open('logs/hardware.csv','a') as f:f.write(f'{time.time()},{tag},{a},{b}\n')
    return a,b
def run(tag,script,*args,cpu=False):
    if Path('halt').exists():raise SystemExit(2)
    a,b=sample(tag)
    if not cpu:assert b>=2400,(a,b)
    cmd=[sys.executable if cpu else gpu,'-B','-u',script,*map(str,args)]
    with open('logs/'+tag+'.log','a') as out,open('logs/'+tag+'.err','a') as err:
        p=subprocess.Popen(cmd,stdout=out,stderr=err)
        print(time.time(),tag,p.pid,cmd,flush=True)
        while p.poll() is None:
            try:p.wait(6)
            except subprocess.TimeoutExpired:sample(tag)
        print('end',tag,p.returncode,sample('end_'+tag),flush=True)
        if p.returncode:raise RuntimeError(tag)
def read(f):return json.loads(Path('receipts/'+f+'.json').read_text())
def track(name,mode,seconds):
    def done(f):return Path('receipts/'+name+f+'.json').exists()
    if not done('.continuous'):run(name+'_cont','continuous139.py',name,mode,seconds)
    if not read(name+'.continuous')['eligible']:return
    if not done('_base.raw'):
        run(name+'_lock','lock139.py',name)
        run(name+'_base','base135.py',name,cpu=True)
    if read(name+'_base.raw')['chemistry_pass']:
        run(name+'_ladder','wave139.py',name+'_base')
if __name__=='__main__':
    if 'wave' in sys.argv:
        while not any('"kind": "release"' in line for line in Path('logs/wave.log').read_text().splitlines()):
            if Path('logs/wave.err').read_text().strip():raise RuntimeError('check waves')
            sample('waves')
            time.sleep(4)
        time.sleep(3)
    for name,mode,seconds in [('15_95_29','warm15',600),('14_95_31','cold',960),('13_95_33','cold',960),('15_95_27','shrink15',600),('12_111_33','cold',960)]:
        if len(sys.argv)==1 or 'all' in sys.argv or name in sys.argv:track(name,mode,seconds)
    print('final',sample('final'),flush=True)

