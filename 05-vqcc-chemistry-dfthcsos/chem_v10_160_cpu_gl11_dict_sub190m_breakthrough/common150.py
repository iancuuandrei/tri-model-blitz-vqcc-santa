# SPDX-License-Identifier: Apache-2.0
import guard143 as g
import sys, os, json, time, atexit, traceback
from pathlib import Path
w=g.WORK_DIR
assert Path.cwd()==w and __debug__
a=w.parent/'chem_v10_143_neon_car5quad_cache89_priority66_compiler'
b=w.parent/'chem_v10_148_certify_144_255m_allgreen'
c=w.parent/'chem_v10_a100_overnight/job04c_winners'
for d in ['logs','proofs','kmb','fixtures','chem']:
 (w/d).mkdir(exist_ok=True)
def peak():
 assert not any(n=='torch' or n.startswith(('torch.','cuda.')) for n in sys.modules)
 with open('logs/peak.jsonl','a') as f:
  print(json.dumps(dict(pid=os.getpid(),argv=sys.argv,cap_requested=g._CAP_BYTES,cap_effective=g.assert_cap(),torch_imported="torch" in sys.modules,peak_rss_bytes=g.peak_rss_bytes())),file=f)
atexit.register(peak)
sys.path.extend([str(a),str(b)])
g.setup_apache_paths()
class BlockGPU:
 def find_spec(self,name,*args):
  if name.split('.')[0] in ('torch','cupy','cuda'):raise ImportError(name)
sys.meta_path.insert(0,BlockGPU())
old=w.parent/'chem_v10_156_cpu_planted_purehigh_v9lock_and_job04dd'
import numpy as np
def save(k,x,y,raw,m,mode,extra={}):
 from verify143 import verify_single_kmb
 v=verify_single_kmb(raw,x,y,mode=mode,salt='150-'+k,repeats=16)
 assert v['verified'] and v['mutations_rejected']>=11 and v['qubits']<=128 and not any(v[j] for j in ('z_pow','word_errors','phase_errors','selection_errors','scratch_errors'))
 assert g.sha256_bytes(raw)==v['sha256'] and v['expected_one_way']==m['expected_one_way']
 (w/'kmb'/f'{k}.kmb').write_bytes(raw)
 np.savez(w/'fixtures'/f'{k}.npz',prev=x,nxt=y)
 g.safe_dump_json(f'proofs/{k}.json',dict(meta=m,verify=v,extra=extra,peak_rss_bytes=g.peak_rss_bytes()))
 print('VERIFIED',k,v['expected_one_way'],v['qubits'],g.peak_rss_bytes(),flush=True)
def run(keys,func):
 for k in keys:
  if Path(f'proofs/{k}.json').exists():continue
  print('START',k,flush=True)
  try:func(k)
  except Exception: traceback.print_exc()
  import gc
  gc.collect()
  print('PEAK',g.peak_rss_bytes(),flush=True)



