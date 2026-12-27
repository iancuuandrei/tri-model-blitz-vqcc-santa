# SPDX-License-Identifier: Apache-2.0
"""Measured alternative for Target A. Use from the extracted source after rebuild."""
from wave import *
import kmb,prove
def run():
    data=deltas(np.load('input.npz')['angle_words'])
    out=Path('split344');out.mkdir(exist_ok=True)
    records=[]
    for k,d in enumerate(data):
        terms,r,vals=plan(d,8,4,717+139*k)
        for t in range(10):
            try:
                base,events,stats=layer(78,11,8,4,terms,6411+601*k+t,20,54,9)
                break
            except ValueError as ex:print('retry',k,t,ex,flush=True)
        else:raise RuntimeError('No initial pencil')
        w=Writer(11,8,4,78)
        buf=w.emit(base,events,vals,terms)
        p=out/f'angle_k_{k}.kmb';p.write_bytes(buf)
        c=kmb.Circuit.from_file(p,11,8)
        count=prove.simulate(prove.parse(c),len(d),prove.cols(d,8),c.num_qubits)
        assert count==(w.ccx,w.meas) and w.ccx==11+len(terms)+stats['high']
        row=dict(k=k,rank=r,pairs=len(terms),ccx=w.ccx,hmr=w.meas,qubits=c.num_qubits,proof=True,hash=hashfile(p),**stats)
        records.append(row)
        print(k,w.ccx,len(terms),stats['high'],c.num_qubits,flush=True)
    Path('split344.json').write_text(json.dumps(records,indent=2))
    print(sum(z['ccx']for z in records),flush=True)
if __name__=='__main__':run()
