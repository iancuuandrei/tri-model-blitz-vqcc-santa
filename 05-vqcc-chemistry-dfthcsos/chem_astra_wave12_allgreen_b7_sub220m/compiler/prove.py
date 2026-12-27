# SPDX-License-Identifier: Apache-2.0
# Wave 11. Generalize #42 to variable word count, bit width, and high domain.
"""Adapted from Astra strict-source emit.py and verify_all.py.

Decode each KMB anew. Represent each address function by a bitset and each
incoming word variable by a distinct extra bit. Phase is affine in independent
measurement outcomes because all data gates must be unconditional.
"""
from pathlib import Path
import sys,json,hashlib
import numpy as np
from rank import deltas,cols
import kmb as km
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def parse(c):
    gates=[]
    for line in str(c).splitlines():
        p=line.split()
        if not p or p[0] in ('REGISTER','APPEND_TO_REGISTER'):continue
        op=p.pop(0)
        bit=None
        if op=='HMR':
            assert len(p)==2 and p[1].startswith('b')
            bit=int(p.pop()[1:])
        if 'if' in p:
            assert p[-2]=='if' and p[-1].startswith('b')
            bit=int(p[-1][1:])
            p=p[:-2]
        if op not in ('CX','X','CCX','HMR','Z','CZ','NEG'):raise ValueError('unsupported')
        assert all(q.startswith('q') for q in p)
        gates.append((op,tuple(int(q[1:]) for q in p),bit))
    return gates
def simulate(gates,A,required,width=128):
    if width>128:raise ValueError('width')
    full=(1<<A)-1
    addr_bits=(A-1).bit_length()
    rest=addr_bits+len(required)
    addr=[int.from_bytes(np.packbits((np.arange(A)>>k)&1,bitorder='little'),'little') for k in range(addr_bits)]
    target=[1<<(A+j) for j in range(len(required))]
    vals=addr+target+[0]*(width-rest)
    n=0
    phases={}
    for op,q,m in gates:
        if len(set(q))!=len(q):raise ValueError('alias')
        if op in ('CX','X','CCX'):
            if m is not None:raise ValueError('guarded data')
            if len(q)!={'X':1,'CX':2,'CCX':3}[op]:raise ValueError('arity')
            v=full
            for z in q[:-1]:
                if addr_bits<=z<rest or vals[z]>full:raise ValueError('word control')
                v&=vals[z]
            vals[q[-1]]^=v
            n+=int(op=='CCX')
        elif op=='HMR':
            if len(q)!=1 or q[0]<rest or m in phases or m is None:raise ValueError('measurement')
            phases[m]=vals[q[0]]
            vals[q[0]]=0
        elif op in ('NEG','Z','CZ'):
            if m not in phases:raise ValueError('guard')
            if len(q)!={'NEG':0,'Z':1,'CZ':2}[op]:raise ValueError('arity')
            v=full
            for z in q:
                if addr_bits<=z<rest or vals[z]>full:raise ValueError('phase control')
                v&=vals[z]
            phases[m]^=v
        else:raise ValueError('unsupported')
    if vals[:addr_bits]!=addr:raise ValueError('selection')
    if any(vals[rest:]):raise ValueError('workspace')
    if any(phases.values()):raise ValueError('phase')
    if vals[addr_bits:rest]!=[x^y for x,y in zip(required,target)]:raise ValueError('XOR')
    return n,len(phases)
def run(path):
    p=Path(path)
    f=np.load(p/'submission.npz')
    b=int(f['brot'])
    entries=[]
    prior=json.loads(Path(path+'.compile.json').read_text())
    J=prior['J']
    assert J in (5,6)
    for k,d in enumerate(deltas(f['angle_words'].astype(np.int64),J)):
        file=p/f'angle_k_{k}.kmb'
        circuit=km.Circuit.from_file(file,(len(d)-1).bit_length(),b,J,format='kmb')
        assert sha(file)==prior['loaders'][k]['sha256']
        reg=circuit.register_data
        ns=(len(d)-1).bit_length()
        assert [x.id for x in reg['selection']]==list(range(ns))
        for j in range(J):assert [x.id for x in reg[f'word_{j}']]==list(range(ns+j*b,ns+(j+1)*b))
        assert 0<max(circuit.num_bits,circuit.num_qubits)<=699049
        width=circuit.num_qubits
        gates=parse(circuit)
        want=cols(d,b)
        A=len(d)
        ccx,meas=simulate(gates,A,want,width)
        assert ccx==circuit.operation_statistics().num_toffoli_like==prior['loaders'][k]['ccx']
        m=next(v for op,q,v in gates if op=='HMR')
        first=ns+J*b
        tests=[('word control',[('CX',(11,12),None)]*2),('word control',[('CCX',(0,11,12),None)]*2),
               ('XOR',[('X',(11,),None)]),('XOR',[('CX',(0,first-1),None)]),
               ('workspace',[('X',(first,),None)]),('selection',[('X',(ns-1,),None)]),
               ('phase',[('NEG',(),m)]),('phase',[('Z',(0,),m)]),
               ('unsupported',[('Z_POW',(0,),None)]),('measurement',[('HMR',(first,),m)]),
               ('measurement',[('HMR',(11,),meas+5)]),('phase control',[('Z',(12,),m)]),
               ('alias',[('CX',(0,0),None)]),('guard',[('CZ',(0,1),meas+20)]),
               ('guarded data',[('CX',(0,1),m)]),('selection',[('CX',(1,0),None)]),('XOR',[('CCX',(0,1,ns),None)]),('phase',[('CZ',(1,2),m)]),('phase control',[('CZ',(0,ns),m)])]
        rejected=[]
        for reason,extra in tests:
            try:simulate(gates+extra,A,want,width)
            except ValueError as ex:
                if str(ex)!=reason:raise
                rejected.append(reason)
            else:raise RuntimeError('negative accepted')
        for h,(op,q,v) in enumerate(gates):
            if op!='CZ':continue
            try:simulate(gates[:h]+gates[h+1:],A,want,width)
            except ValueError as ex:
                if str(ex)!='phase':raise
                rejected.append('dropped CZ');break
        assert len(rejected)==20
        entries.append(dict(k=k,sha256=sha(file),addresses=A,arbitrary_word_bits=J*b,ccx=ccx,hmr=meas,
                       qubits=width,classical_bits=circuit.num_bits,max_id=max(width,circuit.num_bits)-1,ops=len(circuit),selection_restored=True,workspace_clean=True,
                       phase_coefficients_zero=True,z_pow=0,word_controls=0,mutations_rejected=rejected))
        print(k,'full XOR',A,ccx,meas,width,'20/20 rejected',flush=True)
    stats=dict(J=J,loaders=entries,negative_rejections=sum(len(e['mutations_rejected']) for e in entries),
               ccx_per_pass=sum(e['ccx'] for e in entries),width=max(e['qubits'] for e in entries),
               submission_npz_sha256=sha(p/'submission.npz'))
    assert len(entries)==(75+J-1)//J and stats['negative_rejections']==20*len(entries)
    Path(path+'.proof.json').write_text(json.dumps(stats,indent=2)+'\n')
if __name__=='__main__':run(sys.argv[1])
