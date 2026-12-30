"""Reproduce the reachable q26 support and sparse Boolean truth set."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts')
import qhdl_bitsim as sim

BASE=Path(r'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_ultra_research_sub55k\work\key13\output')
OUT=Path(__file__).parent
def main():
    p=BASE/'invsqrt.kmx'
    assert hashlib.sha256(p.read_bytes()).hexdigest()=='4fe910e8a1775f297d9f05ae74e572352e43e13f717703236a443d9644a52905'
    ops,_,register=sim.parse_kmx(p)
    xs=np.arange(1,3133453,dtype=np.int64)
    st=sim.BitSim(ops,rows=xs,num_qubits=36,x_qubits=register,outcome='zero').run(stop=11423)
    addr=np.zeros(len(xs),np.uint8)
    for i,q in enumerate([15,16,17,18,19,20,21,34]):
        addr |= sim.unpack_bits(st.q[q],len(xs)).astype(np.uint8)<<i
    target=sim.unpack_bits(st.q[26],len(xs)).astype(np.uint8)
    tab=np.full(256,255,np.uint8)
    for a,b in zip(addr,target):
        assert tab[a] in (255,b)
        tab[a]=b
    valid=tab!=255
    result={'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'cut':11423,
      'coordinates_lsb_first':[15,16,17,18,19,20,21,34],
      'reachable_addresses':int(valid.sum()),'unreachable_addresses':int((~valid).sum()),
      'target_ones':int(np.sum(target)),'address_counts':np.bincount(addr,minlength=256).tolist(),
      'truth_on_reachable':{str(i):int(tab[i]) for i in np.flatnonzero(valid)}}
    (OUT/'support.json').write_text(json.dumps(result,indent=2)+'\n')
    print({k:v for k,v in result.items() if k not in ('address_counts','truth_on_reachable')})
if __name__=='__main__':main()
