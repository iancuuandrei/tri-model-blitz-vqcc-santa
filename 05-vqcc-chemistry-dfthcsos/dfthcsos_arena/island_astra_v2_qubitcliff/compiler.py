# SPDX-License-Identifier: Apache-2.0
"""Truncated 4-row positive-polarity Reed-Muller tables on a 10-bit grid."""
from collections import Counter
import json
from pathlib import Path
import numpy as np
from pprm import Circuit,ints,ones,stream,zeta
from audit import audit

class Adjacent(Circuit):
    """Use the lowest two address bits as faces. Keep the public layout fixed."""
    def add(self,op,*qubits,read=None,write=None):
        def wire(q):return (q+2)%12 if q<12 else q
        super().add(op,*(wire(q) for q in qubits),read=read,write=write)

def compile_batch(delta,save=True,quadratic=False):
    assert len(delta)%4==0 and 512<len(delta)//4<=1024
    m=len(delta)//4
    # The cross term is the second Boolean derivative. Only one product
    # of the low controls is needed for all three derivative banks.
    a,b,c,d=[delta[i::4] for i in range(4)]
    planes=([q^r for q,r in zip(a,b)],[q^s for q,s in zip(a,c)],
            [q^r^s^t for q,r,s,t in zip(a,b,c,d)])
    g=zeta(a)
    h=[0]*1024
    targets=[]
    for diff in planes:
        nz=0
        for v in diff:nz|=v
        loc=list(ones(nz))
        off=sum(map(len,targets))
        targets.append(loc)
        for i,v in enumerate(zeta(diff)):
            h[i]|=sum(((v>>t)&1)<<(off+k) for k,t in enumerate(loc))
    rank=sum(map(len,targets))
    assert rank<=81
    circ=Adjacent(12,10,3,save)
    coeff=[v|(h[i]<<30) for i,v in enumerate(g)]
    if quadratic:
        from phase import repair
        late=[(1<<j)|512 for j in range(5)]
        stream(circ,coeff,h,rank,late=late)
        retained=list(range(123,128))
        for j,t in enumerate(retained):
            circ.put(j,9,t)
            circ.fan(coeff[late[j]],t)
        # Measure the first two columns immediately, leaving space for the
        # low-address product without dropping the five retained monomials.
        index=0
        for ctrl,loc in zip((10,11,circ.temp),targets):
            if ctrl==circ.temp:
                assert index>0
                circ.put(10,11,ctrl)
            for bit in loc:
                circ.add('CCX',ctrl,circ.temp+index,12+bit)
                circ.add('HMR',circ.temp+index,write=1+index)
                index+=1
            if ctrl==circ.temp:circ.erase(10,11,ctrl)
        repair(circ,h,retained)
    else:
        stream(circ,[v|(h[i]<<30) for i,v in enumerate(g)],h,rank)
        scratch=circ.temp+rank
        circ.put(10,11,scratch)
        index=0
        for ctrl,loc in zip((10,11,scratch),targets):
            for bit in loc:
                circ.add("CCX",ctrl,circ.temp+index,12+bit)
                index+=1
        circ.erase(10,11,scratch)
        for k in range(rank):
            circ.add("HMR",circ.temp+k,write=1+k)
        circ.phase(h,10)
    assert circ.qubits<=128 and circ.cost['Z_POW']==0
    return circ,rank

def deltas(words):
    assert not np.any((words<0)|(words>=512))
    last=[0]*len(words)
    for i in range(0,75,3):
        data=ints(words[:,i:i+3],10)
        yield [a^b for a,b in zip(data,last)]
        last=data

def build(source,folder,inspect=False,quadratic=False):
    if not inspect:import kickmix as km
    with np.load(source,allow_pickle=False) as data:
        words=data['angle_words']
        params={k:data[k] for k in ('U','W','H2_I','H1_I','Hsym_lower','tree_edges')}
    out=Path(folder)
    if not inspect:
        out.mkdir(exist_ok=True)
        if any(out.iterdir()):raise FileExistsError(out)
        np.savez(out/'submission.npz',**params)
    logs=[]
    for k,delta in enumerate(deltas(words)):
        circ,rank=compile_batch(delta,quadratic=quadratic)
        hmr=audit(circ.text,delta,12,30)
        t=circ.cost['CCX']
        if not inspect:
            binary=km.Circuit('\n'.join(circ.text))
            assert binary.num_qubits==circ.qubits
            assert binary.operation_statistics().num_toffoli_like==t
            binary.to_file(out/f'angle_k_{k}.kmb',format='kmb')
        row=dict(batch=k,qubits=circ.qubits,CCX=t,rank=rank,HMR_checked=hmr,gates=dict(circ.cost))
        print(k,rank,circ.qubits,t,hmr,flush=True)
        logs.append(row)
    result=dict(source=str(source),batches=logs,angles_toffoli=2*sum(i['CCX'] for i in logs),
        addressed=len(words),symbolic_selection_domain=4096,arbitrary_XOR_target_width=30,
        strategy='Adjacent fours, two Boolean derivatives and a shared cross term',
        phase_repair='quadratic_33' if quadratic else 'half_products_52',
        direct_unary_toffoli=2*25*(len(words)-2),
        status='PASS')
    Path(out.name+('_audit.json' if inspect else '_circuits.json')).write_text(json.dumps(result,indent=2))
if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('source')
    parser.add_argument('folder')
    parser.add_argument('--inspect',action='store_true')
    parser.add_argument('--quadratic',action='store_true')
    args=parser.parse_args()
    build(args.source,args.folder,args.inspect,args.quadratic)
