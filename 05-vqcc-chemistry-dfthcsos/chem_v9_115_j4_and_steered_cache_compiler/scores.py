# SPDX-License-Identifier: Apache-2.0
"""Build a content-checked measurement ledger and price complete chains."""
from core115 import *
from emit115 import table
from math import ceil
def read(p):return json.loads(p.read_text(encoding="utf-8-sig"))
def inputs():
 d106=read(D106/'results.json')
 ds=read(DS/'hybrid.receipt.json')
 d60=read(FILES[1840].with_suffix('.json'))
 src={1219:(ds['sha256']['submission.npz'],ds['metrics']),
      1840:(d60['archive_sha256'],d60['official'])}
 for a,z in [(1501,d106['exports']['15_95_29_compressed']),(1588,d106['diagnostic_24'])]:
  src[a]=z['sha256'],z['official']
 ret={}
 for a,path in FILES.items():
  hash0,metrics=src[a]
  assert digest(path.read_bytes())==hash0
  with np.load(path) as d:r,b,c=d['W'].shape
  assert 76+r*b==a
  ret[a]=dict(path=str(path),sha256=hash0,shape=[r,b,c],chemistry=metrics,
    prior_gate=bool(metrics['error_1']<.02 and metrics['error_2']<.02 and metrics['gap_in_domain']))
 return ret
def price(inp,j,passccx,nq,alias=False):
 R,B,C=inp['shape']
 model=SpinFreeData_V1(R,B,C,76,10,7)
 o=model.outer_state_prep_qubit_cost();i=model.inner_state_prep_qubit_cost()
 p=o['persistent']+i['persistent']+7*j
 tmp=max(o['temporary'],i['temporary'],nq-11-7*j)
 Q=p+tmp
 fixed=model.inner_state_prep()+model.outer_state_prep()+model.givens_rotations()
 T=fixed+passccx*2
 lam=inp['chemistry']['lambda_eff']
 cost=lam*T*Q
 eligible=not alias and inp['prior_gate']
 return dict(ccx_pass=passccx,Q=Q,T_nl=fixed,T=T,lambda_eff_basis=lam,model_cost=cost,
             raw_gate_eligible=eligible,eligible_model_score=cost if eligible else None,
             threshold_ccx=ceil((2e8/(Q*lam)-fixed)/2)-1)
def ledger():
 inp=inputs();items={}
 for sub in ('chains','combo','steered','additional','ablation'):
  for p in (ROOT/sub).glob('*/angle_k_*.json'):
   r=read(p);v=r['verify']
   assert v['kickmix_pass'] and v['kickmix_shots_per_dir']==64*r['A']
   assert 0<v['mutations_total']==v['mutations_rejected']
   assert r['input_sha256']==inp[r['A']]['sha256']
   assert v['ccx']==r['ccx']==v['kickmix_toffoli_per_pass'] and 0<v['nq']<=128 and v['z_pow']==0
   assert digest((ROOT/r['path']).read_bytes())==v['sha256']
   items.setdefault(p.parent.relative_to(ROOT).as_posix(),{})[r['k']]=r
 return inp,items
def process(partial=False):
 inp,by=ledger()
 families=[];shared=[];probes=[]
 for a in inp:
  for j in (5,4,3):
   u=by.get(f'chains/{a}_J{j}',{})
   q=by.get(f'combo/{a}_J{j}',{})
   N=ceil(75/j)
   if len(u)!=N:
    if partial:continue
    assert len(u)==N,(a,j,len(u))
   sel=[min([d[k] for d in (u,q) if k in d],key=lambda x:x['ccx']) for k in range(N)]
   p=price(inp[a],j,sum(x['ccx'] for x in sel),max(x['verify']['nq'] for x in sel))
   p.update(A=a,J=j,loaders=N,scratch=117-7*j,dynamic_pass=sum(x['ccx'] for x in u.values()),combo_tested=len(q),
     combo_selected=[x['k'] for x in sel if x['engine']=='47_combo_hmr'],
     per_k=[x['ccx'] for x in sel],circuits=[x['path'] for x in sel])
   families.append(p)
 for key,g in sorted(by.items()):
  if not key.startswith(('steered/','additional/')):continue
  x=g[0]
  a,j,r=x['A'],x['J'],x['r'];K=x['K'] if x['shared'] else None
  w=table(a,j,r,K)
  assert all(t['table_sha256']==digest(w.astype('u1').tobytes()) for t in g.values())
  if not K or len(g)==1:
   probes.append(dict(A=a,J=j,r=r,K=K,ccx=x['ccx'],path=x['path'],peak_q=x['verify']['nq'],
    off=x['off_pairs'],helpers=x['class_helpers'],tail=x['tail_CCX'],spill=x['spill_CCX'],solved=x['projected_bits']))
  elif len(g)==ceil(75/j):
   p=price(inp[a],j,sum(t['ccx'] for t in g.values()),max(t['verify']['nq'] for t in g.values()),True)
   p.update(A=a,J=j,K=K,r=r,per_k=[g[k]['ccx'] for k in range(len(g))],folder=key)
   shared.append(p)
  elif not partial:raise ValueError(key)
 allrows=[x for g in by.values() for x in g.values()]
 if not partial:
  assert len(families)==12
  assert sum(g['r']==30 and g['J']==5 for g in shared)==6
  assert sum(g['r']==24 and g['J']==4 for g in shared)==6
  assert len(shared)==18 and len(allrows)==655
 v=dict(circuits=len(allrows),bidirectional_native_shots=sum(2*x['verify']['kickmix_shots_per_dir'] for x in allrows),
    peak_bytes_retained=max(x['peak_bytes'] for x in allrows),peak_bytes_including_tuning=max(read(ROOT/'calibration.json')['peak_bytes'],max(x['peak_bytes'] for x in allrows)),
    max_nq=max(x['verify']['nq'] for x in allrows),mutation_rejections=sum(x['verify']['mutations_total'] for x in allrows),
    z_pow=0,errors=0,chunk_shots=12,shots_per_address_per_direction=64,
    nonzero_carrier_count=sum(x.get('n_carriers',0)>0 for x in allrows))
 out=dict(inputs=inp,verification=v,full_chains=families,shared_bank_counterfactuals=shared,probes=probes,
  note='Native compiler checks only. Chemistry and lambda values from digest-matched receipts. Shared scores freeze original lambda and have no chemistry validation.',
  dependencies={str(p):digest(p.read_bytes()) for p in (SRC/'compile_table.py',SRC/'dynamic38.dll',SRC/'kmb_codec.py',OFF/'costs_prepare.py',OFF/'circuits.py')},
  records=by)
 if not partial:(ROOT/'results.json').write_text(json.dumps(out,indent=2,default=int))
 for x in families+shared:print(x['A'],x['J'],x.get('K','-'),x.get('r','-'),x['ccx_pass'],x['Q'],x['T_nl'],round(x['model_cost'],3),x.get('combo_selected'))
 print(v)
 return out
if __name__=='__main__':process('--partial' in sys.argv)
