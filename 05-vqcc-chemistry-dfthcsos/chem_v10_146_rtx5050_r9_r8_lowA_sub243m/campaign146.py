# SPDX-License-Identifier: Apache-2.0
from working_set import limit_rss
limit_rss(100)
import os,time,sys,subprocess,json
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']=='-1'
def idle(tag):
 for i in range(40):
    row=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=timestamp,name,memory.used,memory.free','--format=csv,noheader,nounits']).decode().strip()
    with open('logs/idle.csv','a') as f:f.write(tag+','+row+'\n')
    a,b=map(int,row.split(',')[-2:])
    if a==0 and b>=5200:return
    time.sleep(2)
 raise RuntimeError(row)
def run(tag,*args,cpu=False):
 if Path('halt').exists():raise SystemExit(2)
 if not cpu:idle(tag)
 print('begin',tag,time.ctime(),args,flush=True)
 with open('logs/'+tag+'.log','a') as out,open('logs/'+tag+'.err','a') as err:
    result=subprocess.run([sys.executable,'-u','-B',*map(str,args)],stdout=out,stderr=err)
 if not cpu:idle('exit_'+tag)
 print('end',tag,result.returncode,time.ctime(),flush=True)
 result.check_returncode()
def track(name,mode,budget):
 rec=Path('receipts/'+name+'.continuous.json')
 if not rec.exists():run(name+'_cont','continuous146.py',name,mode,budget)
 d=json.loads(rec.read_text())
 if not d['eligible'] and mode=='cold':return
 if not Path('receipts/'+name+'.fit.json').exists():
    if not Path('runs/'+name+'.locked').exists():
        run(name+'_lock','lock146.py',name)
        if Path('halt').exists():raise SystemExit(2)
        Path('runs/'+name+'.locked').write_text('320')
    run(name+'_fit','fit146.py',name)
 if not Path('receipts/'+name+'_base.raw.json').exists():
    run(name+'_raw','raw146.py','inputs/'+name+'.npz','exports/'+name+'_base.npz',cpu=True)
if __name__=='__main__':
 tasks=[('9_127_48','warm',200),('9_127_45','trim',525),('9_111_47','cold',1020),('8_118_53','cold',1020)]
 for name,mode,seconds in tasks:
    if sys.argv[1:] and name not in sys.argv[1:]:continue
    try:track(name,mode,seconds)
    except Exception:
        import traceback
        traceback.print_exc()
        print('FAILED',name,flush=True)
 idle('campaign_end')
 subprocess.run(['nvidia-smi'],stdout=open('logs/release-training.txt','w'),check=True)
 print('campaign end',time.ctime(),flush=True)
