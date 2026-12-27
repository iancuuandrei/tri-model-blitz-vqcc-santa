# SPDX-License-Identifier: Apache-2.0
"""Exact finite-domain linear and two-product rewrites of a reversible tape.

Remove two products with the same propagated destination in one measurement
when the resulting column is affine. Also merge two products when their
difference is affine in the incoming basis. The scout proposes identities,
but an exact simulation of the actual circuit is required to accept each one.
"""
from core import *
from affine_erase import sample,packed
from prefix import solve
import re
from collections import Counter

def operands(line):
    return [int(k[1:]) for k in line.split() if k.startswith('q')]

def execute(state,op,q):
    if op=='CX':state[q[1]]^=state[q[0]]
    elif op=='X':state[q[0]]^=state[36]
    elif op=='HMR':state[q[0]]=0
    elif op=='SWAP':state[q[0]],state[q[1]]=state[q[1]],state[q[0]]
    elif op=='CCX':state[q[2]]^=state[q[0]]&state[q[1]]
    elif op=='CSWAP':
        a,b,c=q
        v=state[a]&(state[b]^state[c])
        state[b]^=v;state[c]^=v

def initial(x):
    return [packed((x>>i)&1) for i in range(22)]+[0]*14+[packed(np.ones(len(x)))]

def instructions(lines):
    return [('skip',[]) if ' if ' in line else (line.split()[0],operands(line)) for line in lines]

def select(v):return [j for j in range(37) if v>>j&1]
def taps(v,t):
    return [f'X q{t}' if j==36 else f'CX q{j} q{t}' for j in select(v)]

def pair_windows(lines):
    parsed=instructions(lines)
    state=initial(sample())
    proposals={}
    next_bit=max(map(int,re.findall(r'\bb(\d+)','\n'.join(lines))))+1
    for i,(op,q) in enumerate(parsed):
        if op=='CCX':
            a,b,t=q
            forms=[1<<k for k in range(37)]
            first=state[a]&state[b]
            for j in range(i+1,min(len(lines),i+100)):
                g,r=parsed[j]
                if g in ('X','CX','SWAP'):
                    execute(forms,g,r);continue
                if g!='CCX':break
                d,e,u=r
                # Express the second product's destination in the incoming
                # frame and express its actual value after the first product.
                dest=1<<u
                for m,rs in reversed(parsed[i+1:j]):
                    if m=='CX' and dest>>rs[0]&1:dest^=1<<rs[1]
                    if m=='SWAP' and ((dest>>rs[0]^dest>>rs[1])&1):dest^=(1<<rs[0])|(1<<rs[1])
                def value(mask):
                    x=first if mask>>t&1 else 0
                    for y in select(mask):x^=state[y]
                    return x
                pd,pe=forms[d],forms[e]
                prod=first^(value(pd)&value(pe))
                controls=(1<<a)|(1<<b)
                ans=None
                if dest==(1<<t):
                    # Both products have the same output direction, so each
                    # factor of the second one is independent of that output.
                    assert not (pd|pe)>>t&1
                    span=state[:];span[t]=0
                    for erase in (False,True):
                        lin=solve(span,prod^(state[t] if erase else 0))
                        if lin is None:continue
                        block=taps(lin,t)
                        if erase:
                            bit=next_bit;next_bit+=1
                            block=[f'HMR q{t} b{bit}',f'CZ q{a} q{b} if b{bit}']+[
                                f'NEG if b{bit}' if k==36 else f'Z q{k} if b{bit}' for k in select(lin)]+block
                            block+=lines[i+1:j]+[f'CZ q{d} q{e} if b{bit}']
                        else:block+=lines[i+1:j]
                        ans=('pair_erase' if erase else 'pair_linear',block,2)
                        break
                elif not dest&controls:
                    # Add the affine correction along dest before the first
                    # product. Fan that product into both t and dest.
                    # Work in the quotient by dest for the correction.
                    z=(dest&-dest).bit_length()-1
                    span=state[:]
                    for w in select(dest):span[w]^=state[z]
                    lin=solve(span,prod)
                    if lin is not None:
                        if (dest&lin).bit_count()%2:lin^=1<<z
                        spread=[f'CX q{z} q{w}' for w in select(dest) if w!=z]
                        block=spread+taps(lin,z)+spread
                        fan=dest^(1<<t)
                        z=(fan&-fan).bit_length()-1
                        spread=[f'CX q{z} q{w}' for w in select(fan) if w!=z]
                        block+=spread+[f'CCX q{a} q{b} q{z}']+spread+lines[i+1:j]
                        ans=('pair_merge',block,1)
                if ans:proposals[i]=(j+1,)+ans
                break
        execute(state,op,q)
    return proposals

def validate(lines,proposals):
    # Compare exact resulting states for every individual replacement.
    # Erasure signs are separately checked for all measurement outcomes
    # by the emitted-text verifier, including overlapping repair groups.
    if not proposals:return {}
    parsed=instructions(lines)
    valid={i:instructions(h[2]) for i,h in proposals.items()}
    for lo in range(1,3133453,262144):
        state=initial(np.arange(lo,min(lo+262144,3133453),dtype=np.int64))
        orig=state[:]
        for j,(op,q) in enumerate(parsed):
            if j in valid:
                target=state[:];other=state[:]
                for x,y in parsed[j:proposals[j][0]]:execute(target,x,y)
                for x,y in valid[j]:execute(other,x,y)
                if target!=other:del valid[j]
            execute(state,op,q)
        assert orig==state
    return {i:proposals[i] for i in valid}

def shorten(lines,stages):
    candidates=pair_windows(lines)
    exact=validate(lines,candidates)
    out=[];matches=[];k=0
    while k<len(lines):
        if k not in exact:out.append(lines[k]);k+=1;continue
        end,kind,block,cost=exact[k]
        if stages[k]!=stages[end-1]:out.append(lines[k]);k+=1;continue
        out.extend(block)
        matches.append(dict(start=k,end=end,stage=stages[k],kind=kind,saving=cost))
        k=end
    return out,dict(domain=3133452,proposed=len(candidates),rejected=len(candidates)-len(exact),accepted=matches)
if __name__=='__main__':
    lines=Path(sys.argv[1]).read_text().splitlines()
    print([(a,k,cost) for a,(j,k,block,cost) in pair_windows(lines).items()])
