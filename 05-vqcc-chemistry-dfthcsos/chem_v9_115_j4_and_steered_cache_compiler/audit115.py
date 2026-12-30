# SPDX-License-Identifier: Apache-2.0
"""Independent all-z response check over saved circuits. No RNG probes."""
import io
from scores import *
km=kc._import_kickmix()
import circuits
def proof(r):
 raw=(ROOT/r['path']).read_bytes()
 assert digest(raw)==r['verify']['sha256']
 j=r['J'];nq,nb,ops=kc.decode_kmb(raw,J=j)
 # Linear sensitivity to an arbitrary input word. The nonlinear, phase,
 # and measurement inputs are all independent of it, gate by gate.
 basis=[0]*nq
 for i in range(7*j):basis[11+i]=1<<i
 live=basis.copy()
 for op in ops:
  if op[0]=='CX':live[op[2]]^=live[op[1]]
  elif op[0] in ('CCX','CZ'):assert not (live[op[1]]|live[op[2]])
  elif op[0] in ('HMR','Z'):assert live[op[1]]==0
  else:assert op[0] in ('X','NEG')
 assert live==basis
 circ=km.Circuit.from_file(ROOT/r['path'],format='kmb')
 layout=circuits.register_layout([circ])
 assert len(layout.selection)==11 and layout.brot==7 and layout.batch_size==j
 assert int(circ.operation_statistics().num_toffoli_like)==r['ccx']
def run():
 d=process()
 rows=[r for g in d['records'].values() for r in g.values()]
 for row in rows:proof(row)
 for x in d['full_chains']:
  family=[km.Circuit.from_file(ROOT/p,format='kmb') for p in x['circuits']]
  layout=circuits.register_layout(family)
  assert len(family)==ceil(75/layout.batch_size)
  with np.load(FILES[x['A']]) as src:
   x['submission_sha256']=circuits.submission_sha256(family,FILES[x['A']],src['tree_edges'])
  del family
 d['verification'].update(arbitrary_z_proofs=len(rows),official_layout_checks=len(rows),audit_peak_bytes=peak())
 d['ablations']=[dict(A=r['A'],J=r['J'],r=r['r'],K=r['K'] if r['shared'] else None,control=r['ccx'],steered=r['with_swaps']) for r in rows if 'with_swaps' in r]
 print('all-z and layout checks',len(rows),peak())
 (ROOT/'results.json').write_text(json.dumps(d,indent=2,default=int))
if __name__=='__main__':run()

