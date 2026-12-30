"""Verify the q26 witness directly from key13 KMX with an independent data simulator."""
import hashlib,sys,json
from pathlib import Path
import numpy as np
from inspect_inv import key,comp
base=Path(r'D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\manwithacat-tools\scripts')
sys.path.insert(0,str(base))
import qhdl_bitsim as sim

def verify():
    w=json.loads((comp/'q26_witness.json').read_bytes())
    path=key/'invsqrt.kmx'
    assert hashlib.sha256(path.read_bytes()).hexdigest()=='4fe910e8a1775f297d9f05ae74e572352e43e13f717703236a443d9644a52905'
    ops,_,register=sim.parse_kmx(path)
    span={0}
    for v in w['basis']:span|={v^u for u in span}
    assert len(span)==256 and span-{0}==set(map(int,w['pairs_by_direction']))
    xs=sorted({x for pairs in w['pairs_by_direction'].values() for pair in pairs for x in pair})
    assert xs[0]>=1 and xs[-1]<=3133452
    states=[]
    for seed in ['zero',5437,20261228]:
        r=sim.BitSim(ops,rows=np.array(xs,dtype=np.int64),num_qubits=36,x_qubits=register,outcome=seed)
        r.run(stop=w['cut'])
        words=sum((sim.unpack_bits(r.q[j],len(xs)).astype(np.uint64)<<j) for j in range(36))
        value=dict(zip(xs,map(int,words)))
        for d,pairs in w['pairs_by_direction'].items():
            shift=sum(1<<j for i,j in enumerate(w['variables_lsb_first']) if (int(d)>>i)&1)
            for bit,(x,y) in enumerate(pairs):
                assert value[x]^value[y]==shift^(bit<<w['target'])
        states.append(value)
    assert states[0]==states[1]==states[2]
    return {'distinct_inputs':len(xs),'pairs':510,'rank':8,'histories':['zero',5437,20261228],'status':'PASS'}
if __name__=='__main__':
    result=verify()
    print(result)
    (comp/'check_witness.json').write_text(json.dumps(result,indent=2)+'\n')
