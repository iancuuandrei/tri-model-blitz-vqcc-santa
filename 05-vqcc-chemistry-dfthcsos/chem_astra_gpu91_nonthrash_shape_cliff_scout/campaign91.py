# SPDX-License-Identifier: Apache-2.0
import subprocess,os,sys,json,time,datetime
from pathlib import Path
from working_set import limit_rss
limit_rss(128)
HERE=Path(__file__).resolve().parent
os.chdir(HERE)
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
for k in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): assert os.environ[k]=='1'
def sample(name,phase,pid=0):
    mib=int(subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=memory.used','--format=csv,noheader,nounits']))
    f=HERE/'gpu_samples.csv'
    new=not f.exists()
    with f.open('a') as out:
        if new: print('utc,job,phase,child_pid,MiB',file=out)
        print(datetime.datetime.now(datetime.timezone.utc).isoformat(),name,phase,pid,mib,sep=',',file=out)
    return mib
def gpu(job,script,*args):
    if sample(job,'before')!=0: raise RuntimeError("GPU not empty")
    with (HERE/(job+'.log')).open('x') as out:
        p=subprocess.Popen([sys.executable,'-B','-u',script,*args],stdout=out,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='0'))
        print(job,'started',p.pid,flush=True)
        while True:
            try: status=p.wait(timeout=6); break
            except subprocess.TimeoutExpired:
                if sample(job,'active',p.pid)>2560:
                    p.terminate()
                    p.wait()
                    raise RuntimeError('GPU memory cap')
        for _ in range(40):
            if sample(job,'after',p.pid)==0: break
            time.sleep(.5)
        else: raise RuntimeError("GPU did not drain")
        if status: raise RuntimeError((job,status))
def one(name):
    f=HERE/'runs'/name/'report.json'
    if not f.exists(): gpu(name,'scout91.py',name)
    res=json.loads(f.read_text())
    print(name,res,flush=True)
    return res['e_c_mHa']
def main():
    moon=False
    for name in ['87_16_5','60_16_8']:
        if one(name)<18 and not moon:
            one('93_15_5')
            moon=True
    twin=one('22_63_30')
    if one('22_63_26')<=13: one('22_63_24')
    if 12.5<=twin<=14.5: one('24_63_26')
    if one('28_47_28')<=14.5: one('30_47_24')
    one('14_95_31')
    one('15_95_29')
    print("STAGE 1 COMPLETE",flush=True)
if __name__=='__main__': main()
