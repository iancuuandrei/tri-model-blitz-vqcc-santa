# SPDX-License-Identifier: Apache-2.0
"""2+2+7 cascade with two disjoint high ANF blocks and rolling output tiles."""
from tri169 import *
def tri227(x,y):
    H=(len(y)+15)//16
    assert 65<=H<=96
    a=np.zeros((16*H,35),np.uint8)
    a[:len(x)]=unpack_bits_35(x^y)
    grid=anf(a).reshape(H,4,4,35)
    assert np.array_equal(grid[:,:,:,5::7],grid[:,:,:,6::7])
    e=Emit153()
    atoms=[1<<i for i in range(11)]
    base=[e.scratch(atoms[i],atoms[i+1],'low') for i in [0,2]]
    L=[1<<128,1,2,1<<base[0]]
    M=[1<<128,4,8,1<<base[1]]
    cols=[j for j in range(35) if j%7!=6]
    for lo,hi in [(0,64),(64,H)]:
        Q=[];stack=[]
        for i in range(lo,hi):
            b=i&-i
            if i==0:Q.append(1<<128)
            elif i==b:Q.append(atoms[3+i.bit_length()])
            else:
                u=atoms[3+b.bit_length()]
                v=Q[(i^b)-lo]
                t=e.scratch(u,v,'high')
                Q.append(1<<t);stack.append((t,u,v))
        def signal(u):return dot(pack(u),Q)
        for l in range(4):
            for start in range(0,30,14):
                taps=[]
                for i in range(start,min(30,start+14),2):
                    p,q=cols[i:i+2]
                    def row(c):return grid[lo:hi,:,l,c].T
                    x0,a,b,c=row(p);y0,d0,f,g0=row(q)
                    def mixed(u,v,j,k):
                        U=signal(u)^M[k];V=signal(v)^M[j]
                        t=e.scratch(U,V,'mixed')
                        taps.append((t,U,V))
                        return (1<<t)^signal(anf(anf(u)&anf(v)))^M[j|k]
                    st=mixed(d0,c,1,3)
                    for target,wire in [(p,signal(x0)^mixed(a^d0,b,1,2)^st),(q,signal(y0)^mixed(f,g0^c,2,3)^st)]:
                        mask=(1<<target)*(3 if target%7==5 else 1)
                        if l:e.gate(wire,L[l],mask<<11,'writes')
                        else:e.lin(wire,mask)
                for t,U,V in taps[::-1]:e.undo(t,U,V)
        for t,u,v in stack[::-1]:e.undo(t,u,v)
    for i,t in enumerate(base):e.undo(t,atoms[2*i],atoms[2*i+1])
    assert len(e.free)==82
    return serialize_ops(e.ops),dict(engine='tri227',components=e.stats,**analyze_toffoli_expectation(e.ops)),'strict'
if __name__=='__main__':
    x,y=pair(load_candidate_input(Z)[0],1)
    out=tri227(x,y)
    print(out[1],flush=True)
    bench('tri227_B1',x,y,out)
