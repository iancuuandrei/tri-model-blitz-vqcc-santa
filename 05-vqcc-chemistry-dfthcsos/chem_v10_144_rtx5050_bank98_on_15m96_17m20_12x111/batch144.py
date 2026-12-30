# SPDX-License-Identifier: Apache-2.0
"""Serial search queue. Only proceeds after the preceding process exits and device use is zero."""
import os,sys,subprocess,time,json,ctypes
from pathlib import Path
from working_set import limit_rss,peak_rss
limit_rss(180)
from portfolio144 import runs
root=Path(__file__).resolve().parent
assert Path.cwd()==root
assert os.environ['CUDA_VISIBLE_DEVICES']==''
def receipt(tag):
 for i in range(10):
    data=subprocess.check_output(['nvidia-smi','-i','0','--query-gpu=timestamp,name,memory.used,memory.free','--format=csv,noheader,nounits']).decode().strip()
    if data.split(',')[-2].strip()=='0':break
    time.sleep(1)
 print(tag,data,flush=True)
 with open('release144.csv','a') as f:f.write(tag+','+data+'\n')
 assert data.split(',')[-2].strip()=='0',data
 return data
def worker(args,label):
 receipt('before '+label)
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='0',SEARCH144='1',USERPROFILE=str(root),LOCALAPPDATA=str(root),APPDATA=str(root),PYTORCH_CUDA_ALLOC_CONF='expandable_segments:False')
 print(time.ctime(),'start',label,args,flush=True)
 with open(label+'.log','a') as out,open(label+'.err','a') as err:
    p=subprocess.Popen([sys.executable,'-u','-B',*args],stdout=out,stderr=err,env=env,creationflags=subprocess.CREATE_NO_WINDOW)
    Path(label+'.pid').write_text(str(p.pid))
    code=p.wait()
 receipt('after '+label)
 print(time.ctime(),'exit',label,code,flush=True)
 assert code==0
def run():
 for s in (sys.argv[1:] or runs):
    todo=[n for n in runs[s] if not (root/'work'/s/n/'done.json').exists()]
    if not todo:continue
    if (root/'stop144').exists():break
    worker(['run144.py',s,*todo],'gpu_'+s)
    if (root/'stop144').exists():break
    assert all((root/'work'/s/n/'done.json').exists() for n in todo)
 receipt('queue exited')
if __name__=='__main__':run()
