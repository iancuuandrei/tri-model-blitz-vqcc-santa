# SPDX-License-Identifier: Apache-2.0
"""Search-effort and dual-plane ablation on a trained candidate."""
from final12 import read
from nine import *
if __name__=='__main__':
    src,name=sys.argv[1:3]
    z=read(src+'.npz');q=z['angle_words']
    v,G=labels(len(q),5)
    q=plant(z,5,v)['angle_words']
    rows=[]
    for arg in sys.argv[3:]:
        k,eff=map(int,arg.split('_'))
        start=time.monotonic()
        row,buf=solution(deltas(q,5)[k],k,G,eff)
        file=Path(name+arg+'.kmb');file.write_bytes(buf)
        c=kmb.Circuit.from_file(file,11,7,5)
        gates=prove.parse(c)
        x=cols(q[:,(k-1)*5:k*5],7);y=cols(q[:,k*5:k*5+5],7)
        for a,b in [(x,y),(y,x)]:assert chainproof.simulate(gates,len(q),a,b,c.num_qubits)[0]==row['ccx']
        rows.append(row)
        print(row,time.monotonic()-start,flush=True)
        Path(name+'.json').write_text(json.dumps(rows,indent=2))
