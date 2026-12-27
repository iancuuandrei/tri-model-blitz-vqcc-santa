"""Exhaustive selection-bit simulation of the emitted Clifford+AND program.

Represent all 4096 selection states as parallel bits. The public target's
formal affine indeterminates sit above those bits. Nonlinear gates and
measurements must never use those formal symbols as a control.
"""
import json
from pathlib import Path
import numpy as np
from synth import synthesize,deltas

def check(lines,delta,bits):
    n=(len(delta)-1).bit_length()
    SIZE=1<<n
    ALL=(1<<SIZE)-1
    SEL=[int.from_bytes(np.packbits((np.arange(SIZE)>>k)&1,bitorder="little").tobytes(),"little") for k in range(n)]
    w=[0]*128
    w[:n]=SEL
    for i in range(3*bits):w[n+i]=1<<(SIZE+i)
    pending={}
    measurements=0
    for line in lines:
        op,*fields=line.split()
        if op in ('REGISTER','APPEND_TO_REGISTER'):continue
        wires=[int(k[1:]) for k in fields if k.startswith('q')]
        if op=='CX':
            src,dst=wires
            w[dst]^=w[src]
        elif op=='X': w[wires[0]]^=ALL
        elif op=='CCX':
            a,b,c=wires
            assert (w[a]|w[b])<=ALL
            w[c]^=w[a]&w[b]
        elif op=='R': assert w[wires[0]]==0
        elif op=='HMR':
            m=int(fields[-1][1:])
            assert pending.get(m,0)==0
            src=wires[0]
            assert w[src]<=ALL
            pending[m]=w[src]; w[src]=0; measurements+=1
        elif op in ('NEG','Z','CZ'):
            m=int(fields[-1][1:])
            assert fields[-2]=='if'
            phase=ALL
            for q in wires:
                assert w[q]<=ALL
                phase&=w[q]
            pending[m]^=phase
        else: raise AssertionError(op)
    assert w[:n]==SEL and not any(w[n+3*bits:])
    assert not any(pending.values())
    mask=(1<<len(delta))-1
    data=np.asarray(delta,dtype=np.int64)
    for k in range(3*bits):
        val=int.from_bytes(np.packbits((data>>k)&1,bitorder="little").tobytes(),"little")
        assert w[n+k]>>SIZE==1<<k
        assert w[n+k]&mask==val
    return measurements

def run(source='submission_sparseframe/submission.npz',outfile='oracle_audit.json'):
    data=np.load(source)
    z=data['angle_words']
    bits=int(data['bits']) if 'bits' in data else 10
    records=[]
    for i,delta in enumerate(deltas(z,bits)):
        circuit=synthesize(delta,bits)
        n=check(circuit.lines,delta,bits)
        records.append(dict(index=i,HMR=n,CCX=circuit.count['CCX'],qubits=circuit.peak))
        print(i,n,circuit.peak,flush=True)
    Path(outfile).write_text(json.dumps(dict(programs=records,valid_addresses=len(z),selection_states=1<<(len(z)-1).bit_length(),
        target_symbols=bits*3,phase_coefficients=sum(r['HMR'] for r in records)),indent=2)+'\n')

if __name__=="__main__":
    import sys
    run(*sys.argv[1:])
