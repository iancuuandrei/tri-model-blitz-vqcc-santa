# SPDX-License-Identifier: Apache-2.0
"""Fresh raw chemistry, 15 loader races and native verification. CPU only."""
from batch144 import root,receipt
from working_set import peak_rss
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os,json,sys,subprocess,shutil,time
assert os.environ['CUDA_VISIBLE_DEVICES']=='' and 'torch' not in sys.modules
def child(label,*args):
 path=root/'cpulogs'/label
 with open(path.with_suffix('.log'),'a') as out,open(path.with_suffix('.err'),'a') as err:
    st=time.time()
    code=subprocess.run([sys.executable,'-u','-B',*args],stdout=out,stderr=err,creationflags=subprocess.CREATE_NO_WINDOW).returncode
 print(time.ctime(),label,code,round(time.time()-st,2),flush=True)
 if code:raise RuntimeError('failed '+label)
def main():
 receipt('before Track 4')
 (root/'cpulogs').mkdir(exist_ok=True)
 targets=sys.argv[1:]
 assert 1<=len(targets)<=3
 if not all((root/'receipts'/(s.replace('/','_')+'.raw.json')).exists() for s in targets):child('raw144','raw144.py',*targets)
 for target in targets:
    name=target.replace('/','_')
    def loader(k):child(name+'_'+str(k),'compile144.py',name,str(k))
    with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(loader,range(15)))
    child(name+'_family','compile144.py',name,'family')
    child(name+'_faults','faults144.py',name)
    child(name+'_official','official144.py',name)
 if (root/'best.zip').exists():
    winner=json.loads((root/'receipts/best.json').read_text())
    folder=root/'compiled'/winner['name']
    shutil.copyfile(root/'receipts'/(winner['name']+'.official.json'),root/'official.json')
    shutil.copyfile(folder/'submission.npz',root/'lower.npz')
    for f in ['tree_edges.npy']+[f'angle_k_{i}.kmb' for i in range(15)]:shutil.copyfile(folder/f,root/f)
 print('driver peak',peak_rss())
 receipt('after Track 4')
if __name__=='__main__':main()

