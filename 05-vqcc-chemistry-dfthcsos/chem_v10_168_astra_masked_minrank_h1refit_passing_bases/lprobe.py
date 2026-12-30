# SPDX-License-Identifier: Apache-2.0
from common import *
import traceback
def probe(n,k,fb):
 f=load(n);q=f['angle_words'];x,y=pair(q,k)
 print('attempt',n,k,fb,flush=True)
 if fb:
  raw,meta,mode=comp.compile_fb2_surgical_166(x,y,L_core=12 if k==14 else 15,seed=168+k)
 else:
  raw,meta,mode,_=comp.compile_best_hybrid_loader_v166(x,y,fast=True,seed=168+k,prefix_budget=250000)
 print(meta['expected_one_way'],mode,flush=True)
 r=verify_single_kmb(raw,x,y,mode=mode,salt=f'168-{n}-{k}')
 assert r['verified'] and r['mutations_rejected']>=11 and r['z_pow']==0 and r['qubits']<=128
 stem=f'{n}_{k}'
 Path(stem+'.kmb').write_bytes(raw)
 dump(stem+'.loader.json',dict(route=n,batch=k,fb=fb,receipt=r,engine=meta['engine'],raced=meta.get('all_candidate_costs')))
 print('passed',n,k,r['observed_mean_one_way'],flush=True)
if __name__=='__main__':
 for arg in sys.argv[1:]:
  n,k,fb=arg.split(':')
  try:probe(n,int(k),int(fb))
  except Exception:traceback.print_exc()


