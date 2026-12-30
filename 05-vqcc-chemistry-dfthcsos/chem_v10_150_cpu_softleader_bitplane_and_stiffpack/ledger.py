# SPDX-License-Identifier: Apache-2.0
from common150 import *
from collections import Counter
import re
def js(path):return json.loads(Path(path).read_text(encoding='utf-8'))
As=[1311,1406,1408,1473,1501];Ls=[15,14,13,12];Ms=[30,28,26,24,22]
def ledger():
 allp={};checks=[]
 for file in sorted(Path('proofs').glob('*.json')):
  k=file.stem;receipt=js(file);v=receipt['verify'];m=receipt['meta'];kp=f'kmb/{k}.kmb';fp=f'fixtures/{k}.npz'
  assert v['verified'] and v['qubits']<=128 and v['shots_per_addr_per_dir']==64 and v['mutations_rejected']>=11
  assert not any(v[j] for j in ('word_errors','phase_errors','selection_errors','scratch_errors','z_pow'))
  with np.load(fp) as inp:
   assert g.sha256_bytes((inp['prev']^inp['nxt']).tobytes())==v['delta_sha256']
   assert inp['prev'].shape==(v['A'],5)
  assert g.sha256_file(kp)==v['sha256']
  assert v['expected_one_way']==v['ccx']+.5*v['ccz_if']
  if not v['ccz_if']:assert abs(v['observed_mean_one_way']-v['ccx'])<1e-8
  allp[k]=dict(id=k,A=v['A'],ccx=v['ccx'],ccz_if=v['ccz_if'],exp=v['expected_one_way'],obs=v['observed_mean_one_way'],qubits=v['qubits'],mutations_rejected=v['mutations_rejected'],z_pow=0,shots_per_address_direction=64,errors=0,mode=v['mode'],engine=m['engine'],comp=m.get('components'),sha256=v['sha256'],kmb=kp,fixture=fp,proof=file.as_posix())
  checks.append(v)
 assert len(allp)==len(list(Path('kmb').glob('*.kmb')))==len(list(Path('fixtures').glob('*.npz')))
 stats=dict(circuits=len(allp),unique_hashes=len(set(v['sha256'] for v in checks)),by_tag=Counter(k.split('_')[0] for k in allp),verification_modes=Counter(v['mode'] for v in checks),max_qubits=max(v['qubits'] for v in checks),errors=0,z_pow=0,shots_per_addr_per_dir=64,one_direction_address_shots=64*sum(v['A'] for v in checks),mutations=Counter(str(v['mutations_rejected']) for v in checks),total_mutations=sum(v['mutations_rejected'] for v in checks),nonzero_cczif=sum(v['ccz_if']>0 for v in checks))
 def best(tags):
  return min((allp[x] for x in tags if x in allp),key=lambda obj:obj['exp'])
 grid={};strict={};sp={};tight={}
 for A in As:
  ref=allp['ref_'+str(A)]
  grid[A]={};strict[A]={}
  for L in Ls:
   for m in Ms:
    trial=[f'{t}_{A}_{L}_{m}' for t in ['g0','bal0','dc','d3']]
    if L==15 and m==30:trial.append('ref_'+str(A))
    win=best(trial)
    grid[A][f'L{L}_m{m}']=dict(**win,saving_vs_143_dense=ref['exp']-win['exp'],trials=[x for x in trial if x in allp])
   strict[A][f'L{L}_m30']=allp[f'st0_{A}_{L}_30']
  if A in [1473,1408]:
   sp[A]={}
   for n in [1,2]:
    for L in [8,4,2]:
     tags=[f'{t}_{A}_{L}_{n}' for t in ['sp4','su3','sp3']]
     win=best(tags)
     sp[A][f'{5*n}bits_L{L}']=dict(**win,saving_vs_143_dense=ref['exp']-win['exp'],trials=tags)
  if A!=1473:
   before=js(a/'price_table_v143.json')['entries'][str(A)]['B0_car5']['exp']
   tests=[f'pt_{A}_0_143',f'p2_{A}_0_1210'];win=best(tests)
   tight[A]=dict(before=before,after=win['exp'],saved=before-win['exp'],trials=tests)
 current={}
 for i in [0,1,2,3,6,9,11,13]:
  tags=[f'rt_1473_{i}_1210',f'p2_1473_{i}_143']
  current[i]=dict(best_new=best(tags)['exp'],ref=allp['real_'+str(i)]['exp'],trials=[x for x in tags if x in allp])
 assert sum(allp['real_'+str(i)]['exp'] for i in range(15))==3596
 g.safe_dump_json('price_table_softleader_v150.json',dict(units='CCX + 0.5 CCZ_IF per one-way transition',verification=stats,entries=grid,strict_zero_to_absolute=strict,split=sp,B0=tight,real148=current,all_trials=allp))
 print(stats)
 for A in As:
  print(A,[[grid[A][f'L{L}_m{m}']['exp'] for m in Ms] for L in Ls])
  if A in sp:print([x['exp'] for x in sp[A].values()])
 print(current)
 print('worker_max',max(json.loads(l)['peak_rss_bytes'] for l in open('logs/peak.jsonl')))
if __name__=='__main__':ledger()
