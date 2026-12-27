# SPDX-License-Identifier: Apache-2.0
"""A complete, deliberately costed 36-wire realization of the same phase words.
The partial permutations are synthesized from arithmetic cuts, not an angle lookup.
No large list of expanded gates is retained.
"""
from pathlib import Path
from collections import Counter
import csv,sys,json,hashlib
from fuse import Compact,idx,norm,start,runroot,rnet,angles
from functools import lru_cache

def gate(g,*args):return g+''.join(f' q{i}' for i in args)+'\n'
def mcx(cs,t):
    # Dirty ladder. The outside sweep removes every contribution from borrowed lines.
    assert len(set(cs+[t]))==len(cs)+1
    n=len(cs)
    if n<=2:
        yield gate(['X','CX','CCX'][n],*cs,t)
        return
    dirty=[q for q in range(36) if q not in cs and q!=t][:n-2]
    assert len(dirty)==n-2
    v=dirty+[t]
    first=gate('CCX',cs[0],cs[1],v[0])
    tail=[gate('CCX',cs[i],v[i-2],v[i-1]) for i in range(2,n)]
    yield from reversed(tail)
    yield first
    yield from tail
    yield from reversed(tail[:-1])
    yield first
    yield from tail[:-1]

def transpositions(fn,bits=15):
    # Close every path in the partial injection by an edge from end back to start.
    f={}; inv={}
    for a,b in csv.reader(Path(fn).read_text().splitlines()):
        a,b=int(a),int(b)
        assert a not in f and b not in inv
        f[a]=b;inv[b]=a
    edges=f.copy()
    for a in sorted(set(f)-set(inv)):
        b=a
        while b in f:b=f[b]
        f[b]=a
    out=[]
    while f:
        start=next(iter(f))
        curr=f.pop(start)
        while curr!=start:
            out.append((start,curr))
            curr=f.pop(curr)
    # Verify destination permutations independently.
    values=list(range(1<<bits))
    for a,b in out:values[a],values[b]=values[b],values[a]
    assert all(values[b]==a for a,b in edges.items())
    return out

def swap_basis(A,a,b):
    # Change coordinates so the exchanged words differ only at the pivot.
    diff=a^b
    j=(diff&-diff).bit_length()-1
    p=A[j]
    if a>>j&1:a,b=b,a
    pre=[gate('CX',p,v) for i,v in enumerate(A) if i!=j and diff>>i&1]
    ctrl=[v for i,v in enumerate(A) if i!=j]
    pre.extend(gate('X',v) for i,v in enumerate(A) if i!=j and not (a>>i)&1)
    yield from pre
    yield from mcx(ctrl,p)
    yield from reversed(pre)

def add(D,B,neg):
    # Add an odd D or a rounded right-shift of D to B modulo its field.
    # D[0] is the placeholder for the known low one. sign -1 means no negation.
    off,divisor,sp=D
    if not B:return
    def digit(j):
        i=j-off
        if i<0 or i>12:return None
        return divisor[i-1] if i>0 else -2
    def toggle(v,t):
        if v==None:return
        yield gate('X',t) if v==-2 else gate('CX',v,t)
    if neg is not None:
        for x in B:yield from toggle(neg,x)
    start=max(off,0)
    if off>=0:
        c=B[start]
        i=start+1
    else:
        c=digit(-1)
        if c==-2:
            yield gate('X',sp)
            c=sp
        i=0
    history=[]
    for j in range(i,len(B)-1):
        a,b=digit(j),B[j]
        assert a is not None and a>=0
        yield gate('CX',a,c)
        yield gate('CX',a,b)
        yield gate('CCX',c,b,a)
        history.append((a,b,c))
        c=a
    if i<len(B):
        yield from toggle(digit(len(B)-1),B[-1])
        yield gate('CX',c,B[-1])
    for a,b,c in reversed(history):
        yield gate('CCX',c,b,a)
        yield gate('CX',a,c)
        yield gate('CX',c,b)
    if off>=0:yield gate('X',B[start])
    elif digit(-1)==-2:yield gate('X',sp)
    if neg is not None:
        for x in B:yield from toggle(neg,x)

def covering(bits,table):
    # Each item is (mask of high bits, value) on a prefix. Absent keys are don't-cares.
    n=1<<bits
    vals=[table.get(i,-1) for i in range(n)]
    def walk(a,b):
        states=set(vals[a:b])-{-1}
        if len(states)<2:
            if 1 in states:yield (a,(b-a).bit_length()-1)
            return
        m=(a+b)//2
        yield from walk(a,m)
        yield from walk(m,b)
    return list(walk(0,n))
def lookup(A,table,t):
    # A and table are both little-endian. CNOTs and negative-control X are free.
    u=covering(len(A),table)
    for a,j in u:
        ctrl=A[j:]
        flips=[gate('X',v) for i,v in enumerate(A) if i>=j and not (a>>i)&1]
        yield from flips
        yield from mcx(ctrl,t)
        yield from reversed(flips)

def direct(K,Y,aux,fit):
    centers,masks=rnet()
    for center,(inv,mask) in zip(centers,masks):
        ctrl=[v for j,v in enumerate(K) if mask>>j&1]
        p=ctrl[0]
        pre=[gate('CX',v,p) for v in ctrl[1:]]
        if inv:pre.append(gate('X',p))
        yield from pre
        for a in range(26):
            b=(center-a)%26
            if a<b:yield gate('CSWAP',p,Y[a],Y[b])
        yield from reversed(pre)

def phases(K,Y,aux,fit):
    ss=[line.split()[1] for line in angles(fit['angles']).splitlines()]
    for i in range(26):
        v=Y[(i-5)%26]
        if i>=10:
            yield 'Z_POW q%d %s\n'%(v,ss[i])
        else:
            expr={2*k+u:int(k>i and u) for k in range(11) for u in (0,1)}
            body=list(lookup([v]+K,expr,aux))+[gate('CX',aux,v)]
            yield from body
            yield 'Z_POW q%d %s\n'%(v,ss[i])
            yield 'Z_POW q%d %s\n'%(aux,ss[i+26])
            yield from reversed(body)

def render(qwidth=36):
    assert qwidth in (35,36)
    small=qwidth==35
    stem=f"q{qwidth}"
    fit=json.loads(Path('n9_6_26_1_25_18_-1_0_0_0_33.json').read_text())
    c=Compact(qwidth)
    c.narrow=True
    K=norm(c)
    fixed,W=start(c,18,0,True)
    q=runroot(c,fixed,W,26,1,0)
    c.dump(f'root{qwidth}.kmx',[])
    raw=Path(f'root{qwidth}.kmx').read_text().splitlines(True)
    pos=23+sum(len(f.ops) for _,f,r in c.layers)
    stats=c.stats()
    K=list(map(idx,K))
    Q=list(map(idx,W+q[:-1]))
    L=list(map(idx,fixed[1:]))
    F=list(map(idx,c.free))
    assert len(Q)==27 and len(F)==3
    A=Q[15:]+L+F if small else Q[16:]+L+F[:2]
    R=Q[:19]
    D=A[4:] if small else A[3:]
    t=None if small else F[-1]
    assert sorted(K+R+D+([] if small else [t]))==list(range(qwidth))
    groups=[{k:int(v) for k,v in row.items()} for row in csv.DictReader(Path('centers36.csv').open())]
    assert len(groups)==3072 and len(A)==(16 if small else 15)
    H={row['address']:row['M'] for row in groups}
    perm1=transpositions('root_to_d35.csv',16) if small else transpositions('root_to_d.csv')
    perm2=transpositions('d_to_phase35.csv',16) if small else transpositions('d_to_phase.csv')
    def shift(offset,sgn):return add((offset,D,t),R,sgn)
    def before():
        for a,b in perm1:yield from swap_basis(A,a,b)
    def fan(A,table,targets):
        x=targets[0]
        pre=[gate('CX',x,r) for r in targets[1:]]
        yield from pre
        yield from lookup(A,table,x)
        yield from reversed(pre)
    def fold():
        # q -= M * D * 64. Use 2M = 1535 + sum (2 bit_i - 1) * 2^i.
        yield from shift(15,-2)
        yield from shift(14,-2)
        yield from shift(5,None)
        for i in range(9):
            terms={a:(h>>i)&1 for a,h in H.items()}
            if small:
                expr=list(fan(D,terms,R[5+i:]))
                yield from expr
                yield from shift(5+i,None)
                yield from reversed(expr)
            else:
                expr=list(lookup(D,terms,t))
                yield from expr
                yield from shift(5+i,t)
                yield from reversed(expr)
        pre={}
        post={}
        for row in groups:
            a=row['address']
            for bit in (0,1):
                m=row['pre'+str(bit)]
                if m>=0:pre[2*a+bit]=m^bit
                m=row['post'+str(bit)]
                if m>=0:post[2*a+bit]=m
        # The pre index is the nonnegative bit, so XOR 1 with the sign wire.
        if small:
            # Only the lower 18 positions need a signed frame. The MSB
            # toggles on carry for addition and borrow for subtraction.
            # Its two values index different pre- and post-update formulas.
            for x in R[5:-1]:
                yield gate('X',x)
                yield gate('CX',R[-1],x)
            yield gate('X',R[-1])
            yield from fan([R[-1]]+D,pre,R[5:-1])
            yield gate('X',R[-1])
            yield from shift(5,None)
            yield from fan([R[-1]]+D,post,R[5:-1])
            return
        yield gate('X',R[-1])
        yield gate('CX',R[-1],t)
        yield from lookup([R[-1]]+D,pre,t)
        yield gate('X',R[-1])
        yield from shift(5,t)
        yield from lookup([R[-1]]+D,post,t)
    def low():
        for j in range(9,25):
            s=R[27-j]
            yield gate('X',s)
            if j==14 and small:
                # The only constant-one carry on an otherwise variable
                # operand. Decompose the integer into controlled increments.
                field=R[:27-j]
                for b in field:yield gate('CX',s,b)
                for pos,sel in [(0,[])]+[(i,[v]) for i,v in enumerate(D)]:
                    for high in range(len(field)-1,pos-1,-1):
                        yield from mcx(sel+field[pos:high],field[high])
                for b in field:yield gate('CX',s,b)
            elif j<24:yield from add((13-j,D,t),R[:27-j],s)
    tail=R[3:]
    T=D+tail[12:] if small else D+tail[13:]
    def recode():
        for a,b in perm2:yield from swap_basis(T,a,b)
    if small:
        Y=tail[:12]+T[:13]+[T[14]]
        aux=T[15]
        assert sorted(Y+[aux]+K+R[:3]+[T[13]])==list(range(35))
    else:
        Y=tail[:13]+T[:12]+[T[14]]
        aux=t
        assert sorted(Y+[t]+K+R[:3]+T[12:14])==list(range(36))
    def ring():
        yield gate('X',Y[-1])
        yield from direct(K,Y,t,fit)
    chunks=[('root_to_midpoint',before),('fold',fold),('tail',low),('midpoint_to_phase',recode),('ring',ring)]
    report={}
    with open(stem+'.kmx','w',encoding='ascii',newline='\n') as out:
        out.writelines(raw[:pos])
        def block(name,gen):
            c=Counter()
            for s in gen:
                out.write(s)
                c[s.split(' ',1)[0]]+=1
            report[name]=dict(ops=sum(c.values()),toffoli=c['CCX']+c['CSWAP'],counts=dict(c))
        for name,fn in chunks:block(name,fn())
        block('read',phases(K,Y,aux,fit))
        for name,fn in reversed(chunks):
            block('undo_'+name,reversed(list(fn())))
        out.writelines(raw[pos:])
    total=stats['toffoli']+sum(n['toffoli'] for n in report.values())
    result=dict(Q=qwidth,expected_toffoli=total,ops=stats['ops']+sum(n['ops'] for n in report.values()),
        routing_signals={'K':K,'root':Q,'first_swap':A,'D':D,'R':R,'last_swap':T,'Y':Y,'temp':t},
        prefix=stats,stages=report,partial_permutation_swaps=[len(perm1),len(perm2)],
        modeled_score=qwidth*(total+fit['charge']),angular_margin=fit['margin'])
    Path(stem+'.json').write_text(json.dumps(result,indent=2))
    print(result,flush=True)
if __name__=='__main__':render(int(sys.argv[1]) if len(sys.argv)>1 else 36)
