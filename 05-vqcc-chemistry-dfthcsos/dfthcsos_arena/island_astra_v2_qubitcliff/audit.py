# SPDX-License-Identifier: Apache-2.0
# Independent bitset checker adapted from island_astra_real_femoco_freeangle/check_oracles.py.
def audit(lines,delta,n,d):
    # Each int bitset has one entry for every address. Track arbitrary
    # incoming target bits as additional formal GF(2) variables. Nonlinear
    # gates may only use variables known to be target-independent.
    size=1<<n
    mask=(1<<size)-1
    state=[0]*128
    variables=[0]*128
    for i in range(n):
        state[i]=sum(1<<j for j in range(size) if j&(1<<i))
    for k in range(d):
        variables[n+k]=1<<k
    original=variables.copy()
    selection=state[:n]
    phases={}
    measurements=0
    for line in lines:
        op,*fields=line.split()
        if op in ("REGISTER","APPEND_TO_REGISTER"):continue
        if op=="HMR":
            q=int(fields[0][1:])
            b=int(fields[1][1:])
            assert phases.get(b,0)==0 and not variables[q]
            phases[b]=state[q]
            measurements+=1
            state[q]=0
        elif op in ("NEG","Z","CZ"):
            assert fields[-2]=="if"
            b=int(fields[-1][1:])
            value=mask
            for field in fields[:-2]:
                k=int(field[1:])
                assert not variables[k]
                value&=state[k]
            phases[b]^=value
        elif op=="X":
            state[int(fields[0][1:])]^=mask
        elif op=="CX":
            a,t=(int(x[1:]) for x in fields)
            state[t]^=state[a]
            variables[t]^=variables[a]
        elif op=="CCX":
            a,b,t=(int(x[1:]) for x in fields)
            assert not (variables[a] or variables[b])
            state[t]^=state[a]&state[b]
        elif op=="R":
            k=int(fields[0][1:])
            assert state[k]==0 and variables[k]==0
        else: raise ValueError(op)
    assert variables==original
    assert not any(phases.values())
    assert state[:n]==selection
    assert not any(state[n+d:])
    for j in range(d):
        desired=sum(((x>>j)&1)<<i for i,x in enumerate(delta))
        assert not ((desired^state[n+j])&((1<<len(delta))-1))
    return measurements

