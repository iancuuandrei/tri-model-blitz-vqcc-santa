"""Static peephole optimization of the X/CX/CCX parts of a Kickmix circuit.
All computations below are exact identities on arbitrary input wires.
"""
from pathlib import Path
import sys
OPS={'X','CX','CCX','SWAP','CSWAP','Z','CZ','CCZ'}
def parse(s):
    f=s.split()
    if not f or f[0] not in OPS or 'if' in f:return ('!',(),(),s)
    q=tuple(int(j[1:]) for j in f[1:])
    if f[0].endswith('SWAP'):nw=2
    elif f[0].endswith('X'):nw=1
    else:nw=0
    return (f[0],tuple(sorted(q[:-nw] if nw else q)),tuple(q[-nw:] if nw else ()),s)
def gate(*args):
    return parse(('X','CX','CCX')[len(args)-1]+''.join(' q'+str(x) for x in args))
def cancel(ops):
    stack=[]
    for op in ops:
        g,r,w,l=op
        if g=='!':stack.append(op);continue
        for i in range(len(stack)-1,max(-1,len(stack)-200),-1):
            h,u,v,k=stack[i]
            if h=='!':break
            if (g,r,w)==(h,u,v):
                stack.pop(i);break
            if set(w).intersection(u) or set(r).intersection(v) or ((len(v)==2 or len(w)==2) and set(w).intersection(v)):break
        else:stack.append(op);continue
        if h=='!' or (g,r,w)!=(h,u,v):stack.append(op)
    return stack
def indices(mask):
    while mask:
        l=mask&-mask
        yield l.bit_length()-1
        mask^=l
def reduce_window(op,t):
    # Express all target changes in the basis at the right boundary of the window.
    lin=0;rows=[0]*36;basis=[1<<j for j in range(37)];one=1<<36
    for g,r,w,_ in reversed(op):
        if w==(t,):
            if g=='CCX':
                a,b=(basis[q] for q in r)
                lin^=a&b
                if a&one:lin^=b&(one-1)
                if b&one:lin^=a&(one-1)
                for j in indices(a&(one-1)):rows[j]^=b&(one-1)
                for j in indices(b&(one-1)):rows[j]^=a&(one-1)
            else:lin^=one if not r else basis[r[0]]
        elif g=='X':basis[w[0]]^=one
        elif g=='CX':basis[w[0]]^=basis[r[0]]
        elif g=='SWAP':a,b=w;basis[a],basis[b]=basis[b],basis[a]
    code=[]
    for j in range(36):
        if not rows[j]:continue
        k=next(indices(rows[j]))
        a,b=rows[k],rows[j]
        lin^=a&b
        for x in indices(a):rows[x]^=b
        for x in indices(b):rows[x]^=a
        enter=[gate(x,j) for x in indices(a^(1<<j))]+[gate(x,k) for x in indices(b^(1<<k))]
        code.extend(enter);code.append(gate(j,k,t));code.extend(reversed(enter))
    code.extend(gate(q,t) if q<36 else gate(t) for q in indices(lin))
    return code
def compact(ops):
    for t in range(36):
        a=[]
        group=[]
        def flush():
            if not group:return
            old=[x for x in group if x[2]==(t,)]
            nt=sum(x[0]=='CCX' for x in old)
            if nt>=2 or len(old)>=4:
                new=reduce_window(group,t)
                nt2=sum(x[0]=='CCX' for x in new)
                if (nt2,len(new))<(nt,len(old)) and len(new)<len(old)+20:
                    a.extend(x for x in group if x[2]!=(t,))
                    a.extend(new);group.clear();return
            a.extend(group);group.clear()
        for op in ops:
            g,r,w,s=op
            if g=='!' or t in r or (g in ('CCX','CSWAP') and w!=(t,)) or (len(w)==2 and t in w):
                flush();a.append(op)
            else:group.append(op)
        flush();ops=a
    return ops
def optimize(src,dst):
    orig=[parse(s) for s in Path(src).read_text().splitlines()]
    stats=lambda ops:(sum(x[0]=='CCX' for x in ops),len(ops))
    a=orig
    print('original',stats(a))
    for k in range(6):
        b=cancel(compact(cancel(a)))
        print('pass',k,stats(b))
        if stats(b)>=stats(a):break
        a=b
    Path(dst).write_bytes(('\n'.join(x[3] for x in a)+'\n').encode('ascii'))
if __name__=='__main__':optimize(*sys.argv[1:])
