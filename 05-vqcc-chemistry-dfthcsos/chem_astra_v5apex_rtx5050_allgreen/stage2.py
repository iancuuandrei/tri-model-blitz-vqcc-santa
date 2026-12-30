# SPDX-License-Identifier: Apache-2.0
"""SHL320, focused relock, CPU recovery and pre-release gate in serialized workers."""
from serial import run,HERE
import subprocess,sys,json,os

def report(name,stage):
    return json.loads((HERE/'runs'/name/stage/'report.json').read_text())
def finish(name,stages):
    best=min(stages,key=lambda s:report(name,s)['e2_mHa'])
    print('pre-recovery',name,best,report(name,best)['e2_mHa'],flush=True)
    with (HERE/f'job_{name}_endgame.log').open('x') as out:
        subprocess.run([sys.executable,'-B','-u','endgame.py',name,'--stage',best],check=True,
            env={**os.environ,'CUDA_VISIBLE_DEVICES':''},stdout=out,stderr=subprocess.STDOUT)
    fb=report(name,'endgame')
    print(name,fb['best']['official'],fb['published'],flush=True)
def stage(name):
    passes=2 if name=='R11B' else 1
    run(name,'lock','probe','best',str(passes))
    run(name,'focus','focus' if passes==2 else 'first','lock')
    finish(name,['lock','focus'])
if __name__=='__main__':
    for name in sys.argv[1:]:
        assert name in ('R11B','R14','R11')
        stage(name)
