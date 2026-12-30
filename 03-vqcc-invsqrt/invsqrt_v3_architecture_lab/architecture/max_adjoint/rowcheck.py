"""Exhaustive packed local arithmetic and branch sign check for both widths."""
from transport import *
import core

def check(C):
    c=core.Tape(36)
    c.tag('BM')
    c.alloc(14-C)
    core.row(c,10,['1',*range(15,22),'1'],list(range(10)))
    forward=c.ops
    reverse=c.rev(forward)
    nfw=len(core.K.kmx_text(c,list(range(22))).splitlines())-23
    c.ops=forward+reverse
    lines=core.K.kmx_text(c,list(range(22))).splitlines()[23:]
    ops=[]
    for line in lines:
        op,*args=line.split()
        guard=None
        if 'if' in args:
            guard=int(args[-1][1:])
            args=args[:-2]
        ops.append((op,[int(w[1:]) for w in args],guard))
    # 10 target, one sign and 7 independent divisor bits.
    n=2**18
    full=(1<<n)-1
    def bit(i):
        half=1<<i
        return (full//((1<<(2*half))-1))*(((1<<half)-1)<<half)
    q0=[0]*36
    q0[:11]=map(bit,range(11))
    q0[15:22]=map(bit,range(11,18))
    expected=q0[:]
    sign=q0[10]
    carry=0
    for i,a in enumerate([full]+q0[15:22]+[full,0]):
        b=q0[i]^sign^full
        expected[i]=a^q0[i]^carry
        carry=(a&b)^(a&carry)^(b&carry)
    controls=list(range(7,10 if C==3 else 9))
    others=[a[1] for op,a,_ in ops if op=='HMR' and a[1] not in controls]
    prices=[]
    for branches in itertools.product((0,1),repeat=len(controls)):
        for one in [None]+others:
            m=dict(zip(controls,branches))
            m.update({b:int(b==one) for b in others})
            signerr=0
            q=q0.copy()
            stack=[True]
            price=0
            for idx,(g,a,guard) in enumerate(ops):
                if idx==nfw: assert q==expected and price==8
                if guard in others: assert g in ('Z','CZ')
                on=stack[-1] and (guard is None or m[guard])
                if g=='PUSH_CONDITION': stack.append(on)
                elif g=='POP_CONDITION': stack.pop()
                elif on:
                    if g=='X': q[a[0]]^=full
                    elif g=='CX': q[a[1]]^=q[a[0]]
                    elif g=='CCX':
                        q[a[2]]^=q[a[0]]&q[a[1]]
                        price+=1
                    elif g=='Z': signerr^=q[a[0]]
                    elif g=='CZ': signerr^=q[a[0]]&q[a[1]]
                    elif g=='CCZ':
                        signerr^=q[a[0]]&q[a[1]]&q[a[2]]
                        price+=1
                    elif g=='NEG': signerr^=full
                    elif g=='HMR':
                        if m[a[1]]: signerr^=q[a[0]]
                        q[a[0]]=0
                    elif g=='BIT_STORE0':
                        assert a[0] in controls
                        m[a[0]]=0
                    else: raise ValueError(g)
            assert q==q0 and signerr==0 and stack==[True]
            if one is None: prices.append(price-8)
    return dict(C=C,local_inputs=n,quantum_control_branches=len(prices),
                remaining_sign_variables=len(others),reverse_prices=prices,
                mean=sum(prices)/len(prices),forward=8,errors=0)

if __name__=='__main__':
    result=[check(3),check(4)]
    print(result)
    (HERE/'rowcheck.json').write_text(json.dumps(result,indent=2)+'\n')
