# SPDX-License-Identifier: Apache-2.0
"""Only independently replayed tables are eligible for compilation."""
import guard143 as guard
guard.setup_apache_paths()
from pathlib import Path
import json,shutil,sys,zipfile,subprocess,os,time
from concurrent.futures import ThreadPoolExecutor
root=guard.WORK_DIR
assert Path.cwd()==root
assert 'torch' not in sys.modules and os.environ['CUDA_VISIBLE_DEVICES']==''
def job(args,tag):
 with open(root/'logs'/(tag+'.log'),'a') as out,open(root/'logs'/(tag+'.err'),'a') as err:
    cmd=[sys.executable,'-u','-B',*args]
    print('start',tag,time.ctime(),flush=True)
    subprocess.run(cmd,stdout=out,stderr=err,check=True)
    print('end',tag,time.ctime(),flush=True)
def main(name):
 rec=root.parent/'receipts'/(name+'.raw.json')
 r=json.loads(rec.read_text())
 f=root.parent/r['path']
 assert r['kind']=='7-bit' and r['chemistry_pass'] and r['sha256']==guard.sha256_file(f)
 folder=root/'compiled'/name
 folder.mkdir(exist_ok=True,parents=True)
 dest=folder/'submission.npz'
 shutil.copyfile(f,dest)
 with zipfile.ZipFile(dest) as z:
    assert z.testzip() is None and len(z.namelist())==8
    (folder/'tree_edges.npy').write_bytes(z.read('tree_edges.npy'))
 shutil.copyfile(rec,root/'receipts'/rec.name)
 with ThreadPoolExecutor(max_workers=2) as pool:
    list(pool.map(lambda j:job(['compile146.py',name,str(j)],name+'_'+str(j)),range(15)))
 for cmd in [['compile146.py',name,'family'],['faults146.py',name],['official146.py',name]]:
    job(cmd,name+'_'+cmd[0].split('.')[0])
 result=json.loads((root/'receipts'/(name+'.official.json')).read_text())
 assert result['status']=='PASS'
 if result['score']<255829990.81:
    best=json.loads((root/'receipts/best.json').read_text())
    assert guard.sha256_file(root/'best.zip')==best['sha256']
    shutil.copyfile(root/'best.zip',root.parent/'best.zip')
 print(name,result['score'],flush=True)
if __name__=='__main__':
 for name in sys.argv[1:]:main(name)
