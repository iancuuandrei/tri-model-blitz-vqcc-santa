# SPDX-License-Identifier: Apache-2.0
"""Recompile only the dense transitions that exceeded the nominal cost in the first H1 race."""
import os,sys,json,subprocess,time
from pathlib import Path
from working_set import limit_rss
limit_rss(180)
from batch144 import receipt,root
from cpu144 import child
name='11_127_35_H1'
folder=root/'compiled'/name
label=name+'_refined'
alt=root/'compiled'/label
def one(k):
 import compile144 as c
 from lock144 import compile_cache89_143
 c.rss144.refresh()
 words,_=c.new.load_angle_words(folder/'submission.npz')
 x,y=c.columns93.ends(words,k)
 p=alt/f'loader_{k}.json'
 row=json.loads(p.read_text())
 for attempt in range(2):
    if row['chosen']['expected_one_way']<=(270 if k else 279):break
    seed=143+17*k+1067*attempt+(1067 if k else 0)
    args=dict(mode='strict' if not k else 'planted',prefix_budget=(72000000 if attempt==0 else 96000000),seed=seed,max_gap_lock=26,max_ccz=0)
    tic=time.monotonic()
    try:
        raw,meta,vmode=compile_cache89_143(x.copy(),y.copy(),**args)
        result=dict(racer='143 dense retry',params=args,engine=meta['engine'],mode=vmode,ccx=meta['ccx'],ccz_if=meta['ccz_if'],expected_one_way=meta['expected_one_way'],seconds=time.monotonic()-tic,peak_rss=c.peak_rss_bytes())
        print(k,result,flush=True)
        if result['expected_one_way']<row['chosen']['expected_one_way']:
            v=c.verify_single_kmb(raw,x,y,mode=vmode,salt='144-dense-'+str(k),repeats=16)
            assert v['verified'] and v['mutations_rejected']>0 and v['qubits']<=128 and not any(v[j] for j in ('z_pow','word_errors','phase_errors','selection_errors','scratch_errors'))
            assert c.guard.sha256_bytes(raw)==v['sha256']
            (alt/row['kmb']).write_bytes(raw)
            row.update(chosen=result,verify=v)
    except Exception as e:
        result=dict(racer='143 dense retry',params=args,skipped=repr(e),seconds=time.monotonic()-tic)
        print(k,result,flush=True)
    row['races'].append(result);row['peak_rss']=max(row['peak_rss'],c.peak_rss_bytes())
    c.save(p,row)
def run():
 from concurrent.futures import ThreadPoolExecutor
 import shutil
 receipt('before second H1 race')
 alt.mkdir(exist_ok=True)
 for f in [folder/'submission.npz',folder/'tree_edges.npy',*folder.glob('*.kmb'),*folder.glob('loader_*.json')]:
    if not (alt/f.name).exists():shutil.copyfile(f,alt/f.name)
 rec=json.loads((root/'receipts'/(name+'.raw.json')).read_text());rec['name']=label
 (root/'receipts'/(label+'.raw.json')).write_text(json.dumps(rec,indent=2))
 with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(lambda k:child(label+'_'+str(k),'shave144.py',str(k)),(0,1,11,3,6)))
 def total(d):return sum(json.loads(f.read_text())['chosen']['expected_one_way'] for f in d.glob('loader_*.json'))
 print(total(folder),total(alt),flush=True)
 if total(alt)<total(folder):
    child(label+'_family','compile144.py',label,'family')
    child(label+'_native','faults144.py',label)
    child(label+'_official','official144.py',label)
 receipt('after second H1 race')
if __name__=='__main__':
 if len(sys.argv)>1:one(int(sys.argv[1]))
 else:run()
