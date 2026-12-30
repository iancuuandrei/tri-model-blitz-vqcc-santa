from make_p3 import gen
from env_local import *
NET=[(0,7,682), (2,3,682), (4,5,682), (6,1,682), (8,9,682),
 (0,6,204), (0,8,414), (0,10,518), (2,4,614), (2,6,542), (2,10,1016), (4,8,120),
 (1,7,614), (1,9,828), (3,5,204), (3,7,60), (5,9,240)]
GROUPS=[(0,[1,3,5,8,9],[2,6]),(0,[2,3,5,9],[4,6]),(1,[9,10,11],[]),(1,[8],[]),(0,[7],[]),(1,[7],[])]
def descriptors(net,groups):
    masks=[]
    for lane,idx,raw in groups:
        q=[]
        for k in range(10):
            st=[1<<i if i<11-k else 0 for i in range(11)]
            v=sum(st[i]for i in raw)
            for i,(a,b,m) in enumerate(net):
                if (m>>k)&1:
                    if i in idx:v^=st[a]^st[b]
                    st[a],st[b]=st[b],st[a]
            assert st==[0]*k+[1<<i for i in range(11-k)]
            q.append(v)
        masks.append(q)
    return masks
def field_terms(m):
    terms=[i for i in range(1,10)if (m>>i^m>>(i-1))&1]
    assert (1 in terms)==(9 in terms) and not m&1
    return [i for i in terms if i!=9]
def generate():
    mask=descriptors(NET,GROUPS)
    print(mask)
    for k in range(10):
        a,b,d,e,u,v=[w[k]for w in mask]
        assert u==v==((1<<(10-k)) if k in (1,2) else 0)
        assert all(((a>>i)&(d>>j)&1)^((b>>i)&(e>>j)&1)==int(i==j==10-k and k in (7,8))for i in range(11)for j in range(11))
    return assemble(NET,GROUPS,mask)
def assemble(net,groups,masks):
    txt=(HERE/'clean/vendor/norm_root.py').read_text()
    txt=txt.replace('    p9 = c.alloc(1)[0]','    p9 = None')
    txt=txt.replace('    for j in range(9, 1, -1):\n        c.cx(P[j], P[1])','    for j in range(8, 1, -1):\n        c.cx(P[j], P[1])')
    txt=txt.replace('    # Keep p9 zero, so P[1] holds P1 XOR P9 for the shift network.', '    # Leave P[1] equal to P1 XOR P9. No separate P9 is needed.')
    start=txt.index('    s_u = c.alloc(1)[0]')
    end=txt.index('    for w in top:',start)
    head='''    # Six snapshots of linear changes across the inverse switches.
    # A,C are in the even lane, B,D in the odd lane. E,O are the leading
    # pair restricted to k=1,2. A B XOR C D is the leading product on k=7,8.
    keep = c.alloc(6)
    A,C,B,D,E,O = keep
    layout = ''' +repr(groups)+'''
    network = '''+repr([(a,b,field_terms(s))for a,b,s in net])+'''
    for i in range(16,-1,-1):
        a,b,terms = network[i]
        # Form a control in an existing degree of freedom, then restore it.
        q = P_u[terms[0]]
        for j in terms[1:]: c.cx(P_u[j],q)
        for lane in (0,1):
            t=X[2*a+lane]
            for z,(parity,taps,_) in zip(keep,layout):
                if parity==lane and i in taps:c.cx(t,z)
            c.cswap(q,t,X[2*b+lane])
            for z,(parity,taps,_) in zip(keep,layout):
                if parity==lane and i in taps:c.cx(t,z)
        for j in terms[1:]: c.cx(P_u[j],q)
    for z,(parity,_,raw) in zip(keep,layout):
        for j in raw:c.cx(X[2*j+parity],z)

    def pay_mask(z,parity,rows):
        # A mask change between adjacent k classes contributes P[k]*x.
        m=c.hmr(z)
        prev=0
        for k,mask in enumerate(rows):
            for j in range(11-k):
                if (prev^mask)>>j&1:
                    q=X[2*j+parity]
                    if k:c.cz(P_u[k],q,m)
                    else:c.z(q,m)
            prev=mask

    # HMR the P1 XOR P9 wire as P9, then use it to reconstruct P1.
    z=P_u[1]
    c.xor(z,"1",X[20],X[21])
    m=c.hmr(z)
    c.z(P_u[7],m)
    for j in (7,8):
        for q in (20-2*j,21-2*j):c.cz(P_u[j],X[q],m)
    c.cz(A,B,m)
    c.cz(C,D,m)
    c.xor(z,"1",X[20],X[21])
    masks = '''+repr([x[:9] for x in masks[:4]])+'''
    for z,(parity,_,_),rows in zip(keep,layout,masks):pay_mask(z,parity,rows)
    c.free_(keep[:4])

'''
    assert all((m[8]^m[9])&3==0 for m in masks[:4])
    txt=txt[:start]+head+txt[end:]
    txt=txt.replace('    for j in range(9, 1, -1):','    for j in range(8, 1, -1):')
    txt=txt.replace('        c.cand_compute(a, b, u_tmp, m)','''        if j==3:
            c.z(P_u[1],m); c.z(E,m); c.z(O,m); c.cz(E,O,m)
            for lane,z in enumerate((E,O)):
                t=c.hmr(z)
                for k,bit in ((1,18+lane),(2,16+lane)):
                    c.z(P_u[k],t)
                    c.cz(P_u[k],X[bit],t)
            c.free_([E,O])
            continue
        c.cand_compute(a, b, u_tmp, m)''')
    return txt.replace('c.free_([P_u[j] for j in range(1, 10)])','c.free_([P_u[j] for j in range(1, 9)])').replace('# Reverse both lanes with the same 17-switch network.','# Reverse both lanes with a 17-switch network exposing extra linear forms.')
if __name__=='__main__':gen('pair39',generate())
