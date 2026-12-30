from make_pairs import *
def parameters():
    bank=readbanks()
    bank.extend([[(10-a,10-b,m)for a,b,m in net[::-1]] for net in bank])
    line=next(l for l in open('mirrorpair.txt') if l.startswith('4925 37477 '))
    nets,spec=unpack(line,bank)
    late=((4,), (5,6,7))
    reserve=[]
    for p,r in enumerate(nets):
        done=[i for i in range(17) if i not in late[p]]
        for j in done:
            for i in late[p]:
                assert i<j or not set(r[i][:2]).intersection(r[j][:2])
        for t,D,pair in spec:
            edges,raw,_=pair[p]
            if any(j in done for j in edges):
                reserve.append((t,p))
            if t==8:
                assert all(j in done for j in edges)
                assert all(v not in r[i][:2]for v in raw for i in late[p])
        for i in late[p]:
            assert (r[i][2]>>8&1)==(r[i][2]>>9&1) or p==0
    assert len(reserve)==6
    end=[(t,p)for t,_,_ in spec if t!=8 for p in (0,1) if (t,p) not in reserve]
    partial=[]
    for p in (0,1):
        m=[]
        for k,rawmask in enumerate(spec[-1][2][p][2]):
            pos=list(range(11))
            for i in late[p]:
                a,b,v=nets[p][i]
                if v>>k&1:pos[a],pos[b]=pos[b],pos[a]
            m.append(sum(((rawmask>>v)&1)<<i for i,v in enumerate(pos)))
        assert m[-1]==4
        partial.append(m)
    return dict(nets=nets,spec=spec,postponed=late,initial=reserve,after=end,partial=partial)
def make(d):
    # The helper from the three-pair variant assembles the static table header.
    s=assemble(d['nets'],d['spec'])
    a=s.index('    aux = {')
    b=s.index('    c.xor(P_u[1],"1",X[20],X[21])',a)
    block='''    # Six lines for four quadratic repairs. Delay disjoint switches
    # until the P9 repair releases its two accumulators.
    late = ((4,), (5,6,7))
    aux = {tp:c.alloc()[0] for tp in ((2,1),(6,0),(7,0),(7,1),(8,0),(8,1))}

    def switches(defer):
        for lane,route in enumerate(routes):
            for i in range(len(route)-1,-1,-1):
                if (i in late[lane]) != defer: continue
                a,b,terms = route[i]
                if defer and lane==0:
                    # After P9 is retired, (8,9) only sees k=0,1,2.
                    terms=[1,2]
                q=P_u[terms[0]]
                for j in terms[1:]: c.cx(P_u[j],q)
                w=X[2*a+lane]
                for t,_,pair in cert:
                    if i in pair[lane][0]: c.cx(w,aux[t,lane])
                c.cswap(q,w,X[2*b+lane])
                for t,_,pair in cert:
                    if i in pair[lane][0]: c.cx(w,aux[t,lane])
                for j in terms[1:]: c.cx(P_u[j],q)
            for t,_,pair in cert:
                if defer != (t!=8): continue
                for j in pair[lane][1]: c.cx(X[2*j+lane],aux[t,lane])

    def pay(t,m,rows=None):
        # The saved product is the sum of the two-bit leading products
        # on D. On these classes each saved bit is exactly the leading bit.
        # Only classes <t can have an extra nonzero single factor.
        _,D,pair=next(x for x in cert if x[0]==t)
        a,b=aux[t,0],aux[t,1]
        c.cz(a,b,m)
        for s in D:
            c.z(P_u[s],m)
            if s!=t: c.z(P_u[s+1],m)
            for z in (a,b):
                c.cz(P_u[s],z,m)
                if s!=t: c.cz(P_u[s+1],z,m)
        for lane,q in enumerate((a,b)):
            tag=c.hmr(q)
            prev=0
            for s,row in enumerate(pair[lane][2] if rows is None else rows[lane]):
                for i in range(11):
                    if (prev^row)>>i&1:
                        if s: c.cz(P_u[s],X[2*i+lane],tag)
                        else: c.z(X[2*i+lane],tag)
                prev=row
        c.free_([a,b])

    switches(False)
    z=P_u[1]
    c.xor(z,"1",X[20],X[21])
    m=c.hmr(z)
    c.xor(z,"1",X[20],X[21])
    # Masks now refer to positions at the delayed-switch boundary.
    pay(8,m,''' + repr(d['partial'])+''')
    for tp in ((2,0),(6,1)): aux[tp]=c.alloc()[0]
    switches(True)
    for t in range(7,0,-1):
        m=c.hmr(P_u[t+1])
        if (t,0) in aux:
            pay(t,m)
        else:
            a,b=X[20-2*t],X[21-2*t]
            c.x(a); c.x(b)
            c.ccz(P_u[t],a,b,m)
            c.x(b); c.x(a)
'''
    return s[:a]+block+s[b:]
if __name__=='__main__':
    d=parameters()
    print(d)
    save('pair4x.json',d)
    gen('pair4x',make(d))
