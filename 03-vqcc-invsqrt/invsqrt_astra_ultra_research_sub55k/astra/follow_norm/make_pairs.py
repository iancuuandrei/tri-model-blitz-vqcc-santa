from make_p3 import gen
from env_local import *
from make_p39 import descriptors,field_terms
from netbase import care
def readbanks():
    return [[(w>>14,(w>>10)&15,w&1023) for w in map(int,l.split())]for l in open('nets.txt')]
def unpack(line,bank):
    v=line.split()
    net=[bank[int(i)]for i in v[:2]]
    for n in net:care(n)
    spec=[]
    for z in v[3:]:
        t,l,r,m=map(int,z.split(','))
        pair=[]
        for p,f in enumerate([l,r]):
            raw=[i for i in range(11) if f>>i&1]
            taps=[i for i in range(17) if f>>(11+i)&1]
            ms=descriptors(net[p],[(p,taps,raw)])[0]
            assert all(v==0 for v in ms[t+1:]) and ms[t]==1<<(10-t)
            pair.append((taps,raw,ms[:t+1]))
        D=[i for i in range(1,t+1) if m>>i&1]
        assert t in D
        for i in range(t+1):
            a,b=[d[2][i] for d in pair]
            if i in D:assert a==b==1<<(10-i)
            elif i:assert a*b==0
            else:assert a*b==0 or a==b==1<<10
        spec.append((t,D,pair))
    return net,spec
def wt(v):
    edge,cost=v
    w=sum(2*len(field_terms(c)) for net in edge for _,_,c in net)
    for t,D,pair in cost:
        w+=len(D)*4
        for taps,raw,ms in pair:
            w+=len(taps)*2+len(raw)
            prev=0
            for i,z in enumerate(ms):
                w+=((prev^z)&((1<<(11-i))-1)).bit_count()
                prev=z
    return w
def body(net,spec):
    conf=[[(a,b,field_terms(s))for a,b,s in n] for n in net]
    code='''    # The inverse shift has six spare wires if the switch controls are
    # formed in place and P9 is retired via the P1 XOR P9 wire.
    # Record selected switch differences. Each record is a linear form
    # on the reachable data in that shift class. At a saved boundary t,
    # their product is the sum of leading products for classes in D.
    routes = (
'''
    for n in conf:code+='        '+repr(n)+',\n'
    code+='''    )
    # Each entry holds t, D and two lists (switch indices, raw taps, row masks).
    cert = (
'''
    for t,D,pair in spec:code+=f'        ({t}, {D}, {pair}),\n'
    code+='''    )
    aux = {t:c.alloc(2) for t,_,_ in cert}
    for lane,route in enumerate(routes):
        for i in range(len(route)-1,-1,-1):
            a,b,terms = route[i]
            q = P_u[terms[0]]
            for j in terms[1:]: c.cx(P_u[j],q)
            w = X[2*a+lane]
            for t,_,pair in cert:
                if i in pair[lane][0]: c.cx(w,aux[t][lane])
            c.cswap(q,w,X[2*b+lane])
            for t,_,pair in cert:
                if i in pair[lane][0]: c.cx(w,aux[t][lane])
            for j in terms[1:]: c.cx(P_u[j],q)
        for t,_,pair in cert:
            for j in pair[lane][1]: c.cx(X[2*j+lane],aux[t][lane])

    # HMR the P1 XOR P9 wire as P9 and then synthesize P1 for free.
    z = P_u[1]
    c.xor(z,"1",X[20],X[21])
    for t in range(8,0,-1):
        m = c.hmr(z if t==8 else P_u[t+1])
        if t==8: c.xor(z,"1",X[20],X[21])
        if t not in aux:
            # P[t+1] = P[t] AND ~x_even AND ~x_odd.
            a,b = X[20-2*t],X[21-2*t]
            c.x(a); c.x(b)
            c.ccz(P_u[t],a,b,m)
            c.x(b); c.x(a)
            continue
        _,D,pair = next(row for row in cert if row[0]==t)
        c.cz(*aux[t],m)
        for s in D:
            c.z(P_u[s],m)
            if s!=t: c.z(P_u[s+1],m)
            c.cz(P_u[s],X[20-2*s],m)
            c.cz(P_u[s],X[21-2*s],m)
        # Undo a snapshot by its Boolean derivative in the unary scale.
        # The final recorded row is just the leading bit, hence drops
        # out of support on higher classes without another threshold.
        for lane,q in enumerate(aux[t]):
            h = c.hmr(q)
            prev = 0
            for s,row in enumerate(pair[lane][2]):
                for i in range(11-s):
                    if (prev^row)>>i&1:
                        if s: c.cz(P_u[s],X[2*i+lane],h)
                        else: c.z(X[2*i+lane],h)
                prev = row
        c.free_(aux[t])
    c.xor(P_u[1],"1",X[20],X[21])
    c.free_(P_u[1:9])
'''
    return code
def assemble(net,spec):
    txt=(HERE/'clean/vendor/norm_root.py').read_text()
    txt=txt.replace('    p9 = c.alloc(1)[0]','    p9 = None')
    txt=txt.replace('    for j in range(9, 1, -1):\n        c.cx(P[j], P[1])','    for j in range(8, 1, -1):\n        c.cx(P[j], P[1])')
    txt=txt.replace('    # Keep p9 zero, so P[1] holds P1 XOR P9 for the shift network.', '    # Leave P[1] equal to P1 XOR P9. No separate P9 is needed.')
    start=txt.index('    s_u = c.alloc(1)[0]')
    end=txt.index('    c.blocks[bid] = c.ops',start)
    txt=txt[:start]+body(net,spec)+txt[end:]
    return txt.replace('# Reverse both lanes with the same 17-switch network.','# Reverse both lanes with independent 17-switch networks.')
if __name__=='__main__':
    bank=readbanks()
    v=min((unpack(l,bank) for l in open('rankpair.txt')),key=wt)
    print(v,wt(v));save('pair3x.json',dict(nets=v[0],spec=v[1]))
    gen('pair3x',assemble(*v))
