# SPDX-License-Identifier: Apache-2.0
"""Stream all shots, using exact static count for unconditional CCX."""
import io,time,random
import numpy as np
import kmb_codec as kc
def verify(raw,p,n,seed,strict=False):
 a,j=p.shape
 nq,nb,ops=kc.decode_kmb(raw,11,7,j)
 assert nq<=128 and not any(op[0].startswith('Z_POW') for op in ops)
 def test(q,x,y):return kc.simulate_symbolic(q,nq,nb,a,11,7,j,x,y,forbid_word_control=strict)
 stat=test(ops,p,n)
 test(ops,n,p)
 assert stat['ccx']==sum(o[0]=='CCX' for o in ops)
 # Mutations with observable consequences. Check whole outputs and all HMR outcomes.
 mutations=[]
 for tag in ('CCX','CZ'):
  i=next((ix for ix,v in enumerate(ops) if v[0]==tag),None)
  if i is not None:mutations.append((tag,ops[:i]+ops[i+1:]))
 for x in [('X',11),('X',0),('X',nq-1),('Z_POW',0,0.5),('HMR',11,0),('Z',0,0)]:
  mutations.append((str(x),ops+[x]))
 for name,z in mutations:
  try:test(z,p,n)
  except (AssertionError,IndexError,ValueError,KeyError):continue
  raise RuntimeError('undetected mutation '+name)
 count=len(mutations)
 del mutations,ops,z
 km=kc._import_kickmix()
 circ=km.Circuit.from_file(io.BytesIO(raw),format='kmb')
 assert int(circ.num_qubits)==nq and circ.operation_statistics().num_toffoli_like==stat['ccx']
 assert 'Z_POW' not in str(circ)
 reg=circ.register_data
 sel=reg['selection']
 words=km.array([q for i in range(j) for q in reg[f'word_{i}']])
 work=km.array([km.q(q) for q in range(11+j*7,nq)])
 addr=(np.arange(a)[None,:]>>np.arange(11)[:,None]&1).astype(bool)
 def bits(w):return ((w.T[:,None,:]>>np.arange(7)[None,:,None])&1).astype(bool).reshape(7*j,a)
 x,y=bits(p),bits(n)
 for size,iterations in ((12,5),(4,1)):
  sim=km.Simulator(batch_size=a*size,seed=seed+size*10007,debug_print=False,counting_operations=False)
  sim.use_same_registers_as(circ)
  aa,xx,yy=[np.tile(b,(1,size)) for b in (addr,x,y)]
  for _ in range(iterations):
   for u,v in ((xx,yy),(yy,xx)):
    sim.clear_for_shot()
    sim.write_across_shots(sel,aa)
    sim.write_across_shots(words,u)
    sim.do(circ)
    assert not sim.read_phase_flipped_across_shots().any()
    assert np.array_equal(sim.read_across_shots(sel),aa)
    assert not sim.read_across_shots(work).any()
    assert np.array_equal(sim.read_across_shots(words),v)
  del sim
 return dict(**stat,strict_xor=strict,kickmix_pass=True,kickmix_shots_per_dir=64*a,
  kickmix_toffoli_per_pass=stat['ccx'],count='native static, unconditional',mutations_total=count,
  mutations_rejected=count,sha256=kc.hashlib.sha256(raw).hexdigest())

