# SPDX-License-Identifier: Apache-2.0
"""Retest the first four H1 loaders after the corrected #143 prefix order became available."""
import os,sys,subprocess
from working_set import limit_rss
limit_rss(180)
from pathlib import Path
assert os.environ['CUDA_VISIBLE_DEVICES']==''
def retry(name,k):
 from compile144 import ROOT,sha,new,columns93,rss144,peak_rss_bytes,verify_single_kmb,save
 import time
 rss144.refresh()
 folder=ROOT/'compiled'/name
 words,_=new.load_angle_words(folder/'submission.npz')
 x,y=columns93.ends(words,k)
 start=time.monotonic()
 raw,meta,vmode=new.compile_cache89_143(x.copy(),y.copy(),mode='planted' if k else 'strict',prefix_budget=36000000,seed=143+17*k,max_gap_lock=26 if k else 25)
 row=dict(racer='143 update',engine=meta['engine'],mode=vmode,ccx=meta['ccx'],ccz_if=meta['ccz_if'],expected_one_way=meta['expected_one_way'],seconds=time.monotonic()-start,peak_rss=peak_rss_bytes())
 print('upgrade',k,row,flush=True)
 v=verify_single_kmb(raw,x,y,mode=vmode,salt='144-upgrade-'+str(k),repeats=16)
 assert v['verified'] and v['mutations_rejected']>0 and v['qubits']<=128 and not any(v[j] for j in ('z_pow','word_errors','phase_errors','selection_errors','scratch_errors'))
 alt=ROOT/'alternates'/name
 alt.mkdir(exist_ok=True,parents=True)
 dest=alt/f'angle_k_{k}.kmb'
 dest.write_bytes(raw)
 assert sha(dest)==v['sha256']
 save(alt/f'loader_{k}.json',dict(src=sha(folder/'submission.npz'),chosen=row,verify=v,peak_rss=peak_rss_bytes()))
def run(k):
 name=sys.argv[1]
 with open('cpulogs/upgrade_'+name+'_'+str(k)+'.log','w') as f:
    rv=subprocess.run([sys.executable,'-u','-B',__file__,name,str(k)],stdout=f,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
    print(k,rv.returncode,flush=True)
if __name__=='__main__':
 if len(sys.argv)==3:retry(sys.argv[1],int(sys.argv[2]))
 else:
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=2) as pool:list(pool.map(run,range(4)))
