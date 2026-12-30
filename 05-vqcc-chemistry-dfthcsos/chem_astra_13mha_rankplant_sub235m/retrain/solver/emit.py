# SPDX-License-Identifier: Apache-2.0
"""Emit fresh KMB from classical plan text. Prove the serialized circuit, not the plan."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np
import kickmix as km

def emit(plan,precision=7):
    b=km.CircuitBuilder()
    b.create_quantum_register(11,'selection')
    for j in range(5):b.create_quantum_register(precision,f'word_{j}')
    # Keep one clean qubit for fan-out. The planner uses at most 81.
    scratch=int(next(l.split()[1] for l in Path(plan).read_text().splitlines() if l.startswith('scratch ')))
    boundary=11+5*precision
    assert 0<scratch<=127-boundary
    temp=boundary+scratch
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
            assert 11<=t<boundary and all(11<=int(q)<boundary for q in fan)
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
            if t>=boundary:made[t]=spec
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

def prove(c,table):
    """Bit-sliced valid domain and 35 formal, independent incoming target variables."""
    n=len(table); full=(1<<n)-1; regs=c.register_data
    sel=[q.id for q in regs['selection']]
    dst=[q.id for j in range(5) for q in regs[f'word_{j}']]
    assert sel==list(range(11)) and dst==list(range(11,46)) and c.num_qubits<=128
    assert all(len(regs[f'word_{j}'])==7 for j in range(5))
    vals=[0]*c.num_qubits
    for i,q in enumerate(sel):vals[q]=bits((np.arange(n)>>i)&1)
    for i,q in enumerate(dst):vals[q]=1<<(n+i)
    desired=vals.copy()
    for i,q in enumerate(dst):desired[q]^=bits((table[:,i//7]>>(i%7))&1)
    phases={};ccx=0
    for line in str(c).splitlines():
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
            assert q>=46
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
    assert c.operation_statistics().num_toffoli_like==ccx
    return dict(ccx=ccx,qubits=c.num_qubits,ops=len(c),z_pow=0,measurements=len(phases),
        valid_addresses=n,arbitrary_target_bits=35,clean_workspace=True,phase_coefficients_zero=True,word_controls=0)

def compile_folder(source,plans,dest):
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    with np.load(source) as raw:
        table=raw['angle_words'].astype(np.int64)
        assert np.all((table>=0)&(table<128))
        np.savez(dest/'submission.npz',**dict(raw))
    delta=table.reshape(len(table),15,5).transpose(1,0,2).copy()
    delta[1:]^=delta[:-1]
    evidence=Path(str(dest)+'.decoded')
    evidence.mkdir(exist_ok=True)
    (evidence/'words.bin').write_bytes(table.astype(np.uint8).tobytes())
    result=[]
    for k,target in enumerate(delta):
        choice=[]
        for folder in plans:
            plan=Path(folder)/f'angle_k_{k}.plan'
            if plan.exists():
                cost=sum(line.startswith('s ') for line in plan.read_text().splitlines())
                choice.append((cost,plan))
        if not choice:raise ValueError(f'missing k={k}')
        cost,plan=min(choice)
        out=dest/f'angle_k_{k}.kmb'
        circuit=emit(plan)
        circuit.to_file(out,format='kmb')
        decoded=km.Circuit.from_file(out,format='kmb')
        row=prove(decoded,target)
        text=str(decoded).encode('ascii')
        (evidence/f'{k}.kmx').write_bytes(text)
        row.update(decoded_sha256=hashlib.sha256(text).hexdigest(),target_to_target_cx=0)
        assert cost==row['ccx']
        row.update(k=k,source=str(plan),sha256=hashlib.sha256(out.read_bytes()).hexdigest())
        print(row,flush=True)
        result.append(row)
    report=dict(ccx_per_pass=sum(r['ccx'] for r in result),max_qubits=max(r['qubits'] for r in result),loaders=result)
    print('CCX/pass',report['ccx_per_pass'],flush=True)
    Path(str(dest)+'.proof.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('source');p.add_argument('dest');p.add_argument('plans',nargs='+')
    compile_folder(**vars(p.parse_args()))
