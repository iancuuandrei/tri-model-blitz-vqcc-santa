# SPDX-License-Identifier: Apache-2.0
"""Emit fresh KMB from classical plan text. Prove the serialized circuit, not the plan."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import kickmix as km

def emit(plan):
    _,J,B=next(line.split() for line in Path(plan).read_text().splitlines() if line.startswith('words '))
    J,B=int(J),int(B)
    bound=10+J*B
    b=km.CircuitBuilder()
    b.create_quantum_register(10,'selection')
    for j in range(J):b.create_quantum_register(B,f'word_{j}')
    # Keep one clean qubit for fan-out. The planner uses the remaining width.
    scratch=int(next(l.split()[1] for l in Path(plan).read_text().splitlines() if l.startswith('scratch ')))
    assert 0<scratch<128-bound
    temp=bound+scratch
    b.alloc_qubits(scratch+1)
    lines=[str(b.finish_circuit()).strip()]
    made={}; mid=0
    def add(op,*qs,bit=None):
        lines.append(op+''.join(f' q{q}' for q in qs)+('' if bit is None else f' if b{bit}'))
    def step(spec,t,erase=False):
        nonlocal mid
        a,b,fan=spec
        seq=[]
        for part in (a,b):
            for q in part[1:]:
                seq.append(('X',part[0]) if q=='~' else ('CX',q,part[0]))
        for g in seq:add(*g)
        if erase:
            assert not fan
            lines.append(f'HMR q{t} b{mid}')
            add('CZ',a[0],b[0],bit=mid)
        elif fan:
            # The sole fan-out control carries the new product alone.
            # Measure before undoing the two linear forms, then repair the sign.
            assert 10<=t<bound and all(10<=int(q)<bound for q in fan)
            add('CCX',a[0],b[0],temp)
            for q in [t,*fan]:add('CX',temp,q)
            lines.append(f'HMR q{temp} b{mid}')
            add('CZ',a[0],b[0],bit=mid)
            mid+=1
        else:add('CCX',a[0],b[0],t)
        for g in reversed(seq):add(*g)
    for line in Path(plan).read_text().splitlines():
        p=line.split('#')[0].split()
        if not p or p[0] in ('sel','plan','words','scratch'):continue
        op=p[0];t=int(p[1])
        if op=='s':
            j=p.index('*'); k=p.index('>') if '>' in p else len(p)
            spec=(p[3:j],p[j+1:k],p[k+1:])
            if t>=bound:made[t]=spec
            step(spec,t)
        elif op=='c':
            for q in p[3:]:add('CX',t,q)
        elif op=='l':
            if '~' in p:add('X',t)
            for q in p[p.index('=')+1:]:add('CX',q,t)
        elif op=='e':
            step(made.pop(t),t,True); mid+=1
        elif op=='m':
            lines.append(f'HMR q{t} b{mid}')
            for term in p[3:]:
                if term=='~':add('NEG',bit=mid)
                elif '.' in term:add('CZ',*term.split('.'),bit=mid)
                else:add('Z',term,bit=mid)
            mid+=1;made.pop(t,None)
        else: raise ValueError(f'Unsupported step {line}')
    return km.Circuit('\n'.join(lines))

def bits(x):
    return int.from_bytes(np.packbits(x,bitorder='little').tobytes(),'little')

def prove(c,table,state=None,suffix=None,remember=None):
    """Bit-sliced valid domain and J*B formal, independent incoming target variables."""
    J=table.shape[1]
    B=len(c.register_data['word_0']);bound=10+J*B
    n=1024; full=(1<<n)-1; regs=c.register_data
    A=len(table);assert 512<A<=n
    table=np.pad(table,((0,n-A),(0,0)))
    sel=[q.id for q in regs['selection']]
    dst=[q.id for j in range(J) for q in regs[f'word_{j}']]
    assert sel==list(range(10)) and dst==list(range(10,bound)) and c.num_qubits<=128
    assert all(len(regs[f'word_{j}'])==B for j in range(J))
    vals=[0]*c.num_qubits
    for i,q in enumerate(sel):vals[q]=bits((np.arange(n)>>i)&1)
    for i,q in enumerate(dst):vals[q]=1<<(n+i)
    desired=vals.copy()
    for i,q in enumerate(dst):desired[q]^=bits((table[:,i//B]>>(i%B))&1)
    phases={};ccx=0
    if state is not None:
        vals,phases,ccx=state[0].copy(),state[1].copy(),state[2]
    for line in (str(c) if suffix is None else suffix).splitlines():
        p=line.split()
        if not p or p[0] in ('REGISTER','APPEND_TO_REGISTER'):continue
        op=p[0]
        if op in ('X','CX','CCX'):
            assert 'if' not in p
            ids=[int(t[1:]) for t in p[1:]]
            assert not set(ids[:-1]).intersection(dst),'word control'
            assert len(ids)==len(set(ids))
            if op=='CCX':
                a,b,t=ids
                assert (vals[a]|vals[b])<=full, 'nonlinear dependence on target data'
                vals[t]^=vals[a]&vals[b];ccx+=1
            elif op=='CX':vals[ids[1]]^=vals[ids[0]]
            else:vals[ids[0]]^=full
        elif op=='HMR':
            q=int(p[1][1:])
            assert q>=bound
            assert vals[q]<=full and p[2] not in phases
            phases[p[2]]=vals[q];vals[q]=0
        elif op in ('CZ','Z','NEG'):
            assert p[-2]=='if'
            sign=full
            for t in p[1:-2]:
                assert int(t[1:]) not in dst
                value=vals[int(t[1:])];assert value<=full
                sign&=value
            phases[p[-1]]^=sign
        else:raise ValueError(f'Unexpected instruction {line}')
    assert vals==desired, [(i,(x^y).bit_count()) for i,(x,y) in enumerate(zip(vals,desired)) if x!=y]
    assert all(v==0 for v in phases.values())
    if suffix is None:assert c.operation_statistics().num_toffoli_like==ccx
    if remember is not None:remember.extend([vals,phases,ccx])
    return dict(ccx=ccx,qubits=c.num_qubits,ops=len(c),z_pow=0,measurements=len(phases),
        valid_addresses=A,selection_inputs=n,arbitrary_target_bits=J*B,clean_workspace=True,phase_coefficients_zero=True,word_controls=0)

