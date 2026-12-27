# SPDX-License-Identifier: Apache-2.0
"""Commute a missing affine direction through the circuit until its value is observable."""
from affine_erase import *
def propagate(lines,x=None):
    if x is None:x=sample()
    one=packed(np.ones(len(x)))
    w=[packed((x>>i)&1) for i in range(36)]
    cmds={};pending=[]
    for i,line in enumerate(lines):
        t=line.split();op=t[0]
        if op in ('APPEND_TO_REGISTER','REGISTER'):continue
        qs=[int(e[1:]) for e in t[1:] if e.startswith('q')]
        if 'if' in t or op=='POP_CONDITION':
            if op in ('Z','CZ','Z_POW'):
                pending=[o for o in pending if not o[3].intersection(qs)]
            elif op!='NEG':pending=[]
            continue
        def search():
            for j,f,r,d in reversed(pending):
                pivot=min(d)
                vec=w[:]+[one]
                for a in d:vec[a]^=w[pivot]
                for kind,target in [('linear',f),('erase',r)]:
                    sol=solve(vec,target)
                    if sol is not None:
                        taps=[k for k in range(37) if sol>>k&1]
                        cmds[j]=dict(at=i+1,kind=kind,pivot=pivot,delta=sorted(d-{pivot}),taps=taps)
                        return True
            return False
        if op=='X':w[qs[0]]^=one
        elif op=='CX':
            a,b=qs;w[b]^=w[a]
            for obj in pending:
                if a in obj[3]:obj[3].symmetric_difference_update([b])
        elif op=='SWAP':
            a,b=qs;w[a],w[b]=w[b],w[a]
            for obj in pending:
                if (a in obj[3])!=(b in obj[3]):obj[3].symmetric_difference_update([a,b])
        elif op=='CCX':
            a,b,z=qs
            pending=[o for o in pending if a not in o[3] and b not in o[3] and i-o[0]<230]
            f=w[a]&w[b]
            w[z]^=f
            if pending and search():pending=[]
            pending.append((i,f,w[z],{z}))
        elif op=='CSWAP':
            a,b,z=qs
            pending=[o for o in pending if a not in o[3] and (b in o[3])==(z in o[3])]
            f=w[a]&(w[b]^w[z])
            w[z]^=f;w[b]^=f
            if pending and search():pending=[]
        elif op=='HMR':
            a=qs[0];w[a]=0
            pending=[o for o in pending if a not in o[3]]
        else:pending=[o for o in pending if not o[3].intersection(qs)]
    return cmds
def rewrite_delayed(lines,cmds):
    bit=1+max(int(u) for s in lines for u in re.findall(r'\bb(\d+)',s))
    out=[];late={}
    for i,line in enumerate(lines+['']):
        if i in late:out.extend(late.pop(i))
        if i not in cmds:
            if line:out.append(line)
            continue
        q=cmds[i];j=q['at'];p=q['pivot']
        assert j not in late
        out2=late[j]=[f'CX q{p} q{a}' for a in q['delta']]
        carry=out2[::-1]
        if q['kind']=='erase':
            _,a,b,t=line.split()
            out.extend([f'HMR {t} b{bit}',f'CZ {a} {b} if b{bit}'])
            for k in q['taps']:out2.append(f'NEG if b{bit}' if k==36 else f'Z q{k} if b{bit}')
            bit+=1
        for k in q['taps']:out2.append(f'X q{p}' if k==36 else f'CX q{k} q{p}')
        out2.extend(carry)
    assert not late
    return out
if __name__=='__main__':
    lines=(ROOT/sys.argv[1]/'invsqrt.kmx').read_text().splitlines()
    out=propagate(lines)
    print(len(out),list(out.items())[:12],flush=True)
    (ROOT/'tmp/delay.json').write_text(json.dumps(out,indent=2))
