import sys,json,hashlib
from pathlib import Path
import numpy as np
base=Path(r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts');sys.path.insert(0,str(base))
import qhdl_bitsim as B
p=Path(r'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13\output\invsqrt.kmx')
ops,_,xq=B.parse_kmx(p)
# Adjacent high-carry HMRs in adjacent reverse rows (identified from exact emitted stream).
first,second=8956,8995
assert ops[first].code==B.C_HMR and ops[first].bit==508
assert ops[second].code==B.C_HMR and ops[second].bit==509
sim=B.BitSim(ops,outcome='zero',num_qubits=36,x_qubits=xq)
sim.run(stop=first)
old=B.unpack_bits(sim.q[ops[first].q[0]],sim.n).copy()
sim.run(stop=second)
features=[B.unpack_bits(sim.q[q],sim.n) for q in range(36)]
# Test exact ANF degree <= 2 on every legal x by a packed GF(2) solve.
def pack(x): return int.from_bytes(np.packbits(np.asarray(x,dtype=np.uint8),bitorder='little').tobytes(),'little')
def solve(cols,target):
 piv={}
 for j,col in enumerate(cols):
  x=col;tag=1<<j
  while x:
   h=x.bit_length()-1
   if h not in piv:piv[h]=(x,tag);break
   a,b=piv[h];x^=a;tag^=b
 x=target;tag=0
 while x:
  h=x.bit_length()-1
  if h not in piv:return None
  a,b=piv[h];x^=a;tag^=b
 return tag
one=(1<<sim.n)-1
cols=[one]+[pack(x) for x in features]
for i in range(36):
 for j in range(i+1,36):cols.append(pack(features[i]&features[j]))
ans=solve(cols,pack(old))
# Positive control: fixed zero readout is recorded as zero.
sim.run(stop=second+1)
rec=B.unpack_bits(sim._bit(508),sim.n)
assert not rec.any()
result={'scope':'One actual adjacent HMR pair in emitted key13 reverse MAIN stream, all 3,133,452 legal x, all prior HMR outcomes fixed to zero. Test asks only whether old carry is a quadratic Boolean function of the 36 data qubits at the next HMR cut.','first_hmr':{'op':first,'qubit':ops[first].q[0],'bit':508},'next_hmr':{'op':second,'qubit':ops[second].q[0],'bit':509},'quadratic_data_repayment_exists':ans is not None,'features':667,'rows':sim.n,'zero_readout_control_matches':True,'limitation':'A negative result excludes this data-only quadratic at this one cut. It does not include intervening measurement bits as variables, other cuts, or multirow state recoding.'}
Path(__file__).with_name('adjacent_support.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))

