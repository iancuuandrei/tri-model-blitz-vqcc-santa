# SPDX-License-Identifier: Apache-2.0
from common import *
def cert(n,src=None):
 f=load(n);q=f['angle_words'].astype(np.uint8)
 folder=Path(n);folder.mkdir(exist_ok=True)
 np.savez(folder/'submission.npz',**f)
 np.save(folder/'tree_edges.npy',f['tree_edges'])
 if src:assert np.array_equal(q,load(src)['angle_words'])
 recs=[]
 for k in range(15):
  st=time.time()
  p=folder/f'angle_k_{k}.kmb';t=p.with_suffix('.json')
  prev,nxt=pair(q,k)
  if t.exists() and p.exists() and read(t)['sha256']==g.sha256_file(p) and read(t)['delta_sha256']==g.sha256_bytes((prev^nxt).tobytes()):
   recs.append(read(t));continue
  if src:
   raw=(Path(src)/p.name).read_bytes();mode=read(Path(src)/t.name)['mode_used'];engine=src
  elif n=='167':
   raw=zipfile.ZipFile(zpath).read(p.name);mode='trajectory' if k else 'strict';engine='167'
  else:
   raw,meta,mode=comp.compile_cache89_153(prev,nxt,mode='strict' if not k and not comp.inspect_batch_v166(prev,nxt)['zero_carrier'] else 'auto',seed=1210 if not k else 168+k,prefix_budget=480000,stream_budget=300000 if not k else 60000,dt_targets=[16,14],max_gap_lock=18)
   engine='cache89-16'
  r=verify_single_kmb(raw,prev,nxt,mode=mode,salt=f'168-{n}-{k}')
  assert r['verified'] and r['mutations_rejected']>=11 and r['qubits']<=128 and r['z_pow']==0
  r.update(mode_used=mode,engine_used=engine)
  p.write_bytes(raw);dump(t,r);recs.append(r)
  print(n,k,r['expected_one_way'],r['qubits'],mode,engine,round(time.time()-st,2),flush=True)
 m=h.eval_official_raw_fcidump(f);gc.collect()
 try:o=verify(folder,shots_per_address=64,salt='168-'+n)
 except AssertionError as ex:
  if m['pass']:raise
  o={'status':'FAIL','reason':str(ex)}
 print(n,o,flush=True)
 dump(n+'.cert.json',dict(official=o,raw=m,loaders=recs))
if __name__=='__main__':
 for n in sys.argv[1:]:
  try:cert(*n.split(':'))
  except Exception:
   import traceback; traceback.print_exc()




