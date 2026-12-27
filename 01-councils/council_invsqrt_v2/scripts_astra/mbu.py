"""Kickmix grammar/semantics probe, exact guarded prices, and local replacements."""
from common import *
import kickmix as km
from fractions import Fraction
from collections import Counter
import re
def calls():
    out={}
    a,b=km.b(0),km.b(1)
    for name,f in (('a^b',lambda:a^b),('a&b',lambda:a&b),('a|b',lambda:a|b),('~a',lambda:~a),
                   ('CCX_IF',lambda:km.Circuit('CCX_IF q0 q1 q2 b0')),('CCZ_IF',lambda:km.Circuit('CCZ_IF q0 q1 q2 b0')),
                   ('expr',lambda:km.Circuit('CCX q0 q1 q2 if b0 & b1')),('XOR',lambda:km.Circuit('BIT_XOR b0 b1')),
                   ('push',lambda:km.Circuit('PUSH_CONDITION if b0\nCCX q0 q1 q2 if b1\nPOP_CONDITION'))):
        try:out[name]=str(f())
        except Exception as e:out[name]=type(e).__name__+' '+str(e)[:128]
    # Exercise conditions on all Boolean inputs and independent HMR captures.
    code="""BIT_STORE0 b2
BIT_INVERT b2 if b0
BIT_INVERT b2 if b1
BIT_STORE0 b3
PUSH_CONDITION if b0
BIT_STORE1 b3 if b1
POP_CONDITION
BIT_STORE0 b4
BIT_STORE1 b4 if b0
BIT_STORE1 b4 if b1
CCX q0 q1 q3 if b2
CCZ q0 q1 q2 if b3
PUSH_CONDITION if b0
CCX q0 q1 q4 if b1
POP_CONDITION"""
    c=km.Circuit(code)
    x=np.arange(32)
    b0=x&1;b1=(x>>1)&1
    s=km.Simulator(batch_size=32,seed=345,counting_operations=True)
    s.clear_for_shot()
    for i,arr in enumerate([b0,b1]):s.write_across_shots(km.b(i),arr.astype(bool))
    for j in range(3):s.write_across_shots(km.q(j),((x>>(j+2))&1).astype(bool))
    s.do(c)
    z=(x&12)==12
    for j,ans in enumerate([b0^b1,b0&b1,b0|b1]):assert np.array_equal(s.read_across_shots(km.b(j+2)),ans)
    assert np.array_equal(s.read_across_shots(km.q(3)),z&(b0^b1))
    assert np.array_equal(s.read_across_shots(km.q(4)),z&b0&b1)
    assert [s.read_shot_phase(i) for i in range(32)]==[int(i==31) for i in range(32)]
    assert s.operation_statistics().num_toffoli_like==32
    out.update(program=code,assignments=32,failures=0,version=km.__version__,builder=[a for a in dir(km.CircuitBuilder) if 'bit_' in a or 'condition' in a])
    return out
def monomial(d):
    # Compute d-fold AND from clean chains. Erase intermediates. Recompute
    # only d-3 under the final HMR and apply CCZ directly to the last 3.
    a=[];p=0
    for i in range(1,d):
        a.append(f'CCX q{p} q{i} q{d+i-1}')
        p=d+i-1
    def erase(i,b):
        old=0 if i==1 else d+i-2
        return [f'HMR q{d+i-1} b{b}',f'CZ q{old} q{i} if b{b}']
    for i in reversed(range(1,d-1)):a+=erase(i,i)
    a+=['HMR q'+str(2*d-2)+' b0','PUSH_CONDITION if b0']
    for i in range(1,d-2):a.append(a[i-1])
    a.append(f'CCZ q{0 if d==3 else 2*d-4} q{d-2} q{d-1}')
    for i in reversed(range(1,d-2)):a+=erase(i,i+d)
    a+=['POP_CONDITION']
    c=km.Circuit('\n'.join(a));w=1<<(d+6)
    s=km.Simulator(batch_size=w,counting_operations=True,seed=3)
    s.clear_for_shot()
    x=np.arange(w)
    for i in range(d):s.write_across_shots(km.q(i),((x>>i)&1).astype(bool))
    s.do(c)
    for i in range(2*d-1):
        want=((x>>i)&1) if i<d else np.zeros(w)
        assert np.array_equal(s.read_across_shots(km.q(i)),want)
    assert s.read_phase_flipped_across_shots(out=int)==0
    on=int(s.read_across_shots(km.b(0)).sum())
    assert s.operation_statistics().num_toffoli_like==w*(d-1)+on*(d-2)
    return dict(sample_shots=w,static=c.operation_statistics().num_toffoli_like,HMR=sum(t.startswith('HMR') for t in a),Q=c.num_qubits,expected_erase=(d-2)/2,failures=0)
def walk(p):
    stack=[]; block={}; n=Counter(); gates=Counter(); ids=set()
    lines=p.read_text().splitlines();intervals=[]; erased=[]
    for i,line in enumerate(lines):
        t=line.split()
        if not t:continue
        g=t[0];gates[g]+=1
        if g=='HMR':
            assert t[-1] not in ids
            ids.add(t[-1]); block[t[-1]]=set()
        if g=='PUSH_CONDITION':stack.append(t[-1])
        if g=='POP_CONDITION':stack.pop()
        if g=='BIT_STORE0':
            assert not block[t[-1]]
            block[t[1]].add(t[-1])
        if g in ('CCX','CCZ','CSWAP'):
            controls=set(stack+([t[-1]] if 'if' in t else []))
            denied=set().union(*(block[b] for b in controls))
            assert not denied&controls
            n[len(controls|denied)]+=1
        if g=='CCX' and 'if' in t:
            ctl=t[-1]
            if i+5<len(lines):
                q=lines[i+1].split()
                if len(q)==5 and q[0]=='CZ' and t[3] in q[1:3] and q[-1]==ctl and lines[i+2].startswith('HMR '+t[3]+' '):
                    b=lines[i+2].split()[-1]
                    if lines[i+3:i+6]==['PUSH_CONDITION if '+ctl,f'CZ {t[1]} {t[2]} if {b}','POP_CONDITION']:
                        # additionally require no future use of the retired local bit
                        if not any(b in r.split() for r in lines[i+6:]):
                            erased.append(i+1)
    assert not stack
    return dict(gates=gates,counts_by_guard_bits=n,expected=sum(v/2**k for k,v in n.items()),exact_single_ccz_candidates_1based=erased)
def anf(j):
    x=np.arange(1<<(j+1))
    z=x*x>>j&1
    for k in range(j+1):
        for i in np.flatnonzero((x>>k)&1):z[i]^=z[i^(1<<k)]
    return [int(i) for i in np.flatnonzero(z)]
def phase_adder(w):
    # A,B plus HMR transcript m. Recompute c1..c(J-1) only.
    gates=[];and_ops=[]
    for i in range(1,w):
        gates.append(f'BIT_STORE0 b{w+i}')
        for k in range(i+1,w):gates.append(f'BIT_STORE1 b{w+i} if b{k}')
    for i in range(w):
        gates.extend([f'Z q{i} if b{i}',f'Z q{w+i} if b{i}'])
        if i==w-1:break
        k=2*w+i
        prep=[] if i==0 else [f'CX q{k-1} q{i}',f'CX q{k-1} q{w+i}']
        gates.extend(prep)
        gates.append(f'CZ q{i} q{w+i} if b{i+1}')
        if i:gates.append(f'Z q{k-1} if b{i+1}')
        if i<w-2:
            cond=f' if b{w+i+1}'
            gates.append(f'CCX q{i} q{w+i} q{k}'+cond)
            if i:gates.append(f'CX q{k-1} q{k}'+cond)
            inv=([f'CX q{k-1} q{k}'+cond] if i else [])+prep+[f'HMR q{k} b{k}',f'PUSH_CONDITION'+cond,f'CZ q{i} q{w+i} if b{k}','POP_CONDITION']+prep[::-1]
            and_ops.append(inv)
        gates.extend(prep[::-1])
    for z in reversed(and_ops):gates.extend(z)
    c=km.Circuit('\n'.join(gates))
    n=1<<(w*3);mask=(1<<w)-1;total=0
    for begin in range(0,n,8192):
        x=np.arange(begin,min(begin+8192,n));s=km.Simulator(batch_size=len(x),seed=begin+43,counting_operations=True);s.clear_for_shot()
        a=x&mask;b=(x>>w)&mask;m=x>>(2*w)
        for i in range(2*w):s.write_across_shots(km.q(i),((x>>i)&1).astype(bool))
        for i in range(w):s.write_across_shots(km.b(i),((m>>i)&1).astype(bool))
        s.do(c)
        goal=(a+b)&m
        ph=np.zeros_like(x)
        for i in range(w):ph^=(goal>>i)&1
        assert np.array_equal(s.read_phase_flipped_across_shots(),ph)
        for i in range(c.num_qubits):assert np.array_equal(s.read_across_shots(km.q(i)),(x>>i)&1 if i<2*w else np.zeros_like(x))
        total+=int(s.operation_statistics().num_toffoli_like)
    assert total/n==w-3+2**(2-w)
    return dict(assignments=n,mean=total/n,static=c.operation_statistics().num_toffoli_like,Q=c.num_qubits,sign_failures=0,HMR=w-2)
if __name__=='__main__':
    data=dict(api=calls(),monomial={i:monomial(i) for i in (3,4,5,6)},square_ANF_masks={j:anf(j) for j in range(7)},cut9=walk(OUT/'invsqrt.kmx'),lowtof=walk(LOW/'lowtof.kmx'),skip={w:phase_adder(w) for w in (3,4,5,6)})
    print(data)
    dump('mbu',data,[Path(km.__file__),OUT/'invsqrt.kmx',LOW/'lowtof.kmx']+list(HERE.glob('kickmix*.whl')))
