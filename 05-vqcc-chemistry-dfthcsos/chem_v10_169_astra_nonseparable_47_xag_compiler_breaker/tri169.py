# SPDX-License-Identifier: Apache-2.0
"""Shared inner-product LUT cascade for 3+2+6 and 2+3+6."""
from joint import *
from bench169 import bench
from batched_cczif_153 import Emit153
from verify153 import serialize_ops,analyze_toffoli_expectation
from global3slice_47_166 import solve_staged_output_cover_gen

def anf(a):
    a=a.copy()
    for b in range((len(a)-1).bit_length()):
        j=np.where(np.arange(len(a))&(1<<b))[0]
        a[j]^=a[j^(1<<b)]
    return a
def tri(x,y,l):
    h=(len(x)+31)//32
    L=1<<l;M=32//L
    e=Emit153()
    stack=[]
    def decoder(n,offset,drop=False):
        vals=[1<<128]
        for j in range(1,n):
            u=j&-j
            if j==u:
                vals.append(1<<(offset+j.bit_length()-1))
            else:
                a,b=vals[u],vals[j^u]
                if j==7 and drop:a,b=vals[3],vals[4]
                t=e.scratch(a,b,'decoder')
                vals.append(1<<t)
                stack.append((t,a,b,j if drop else 0))
        return vals
    Hq=decoder(h,5,True)
    Mq=decoder(M,l)
    Lq=decoder(L,0)
    # Share ANF high basis and middle-bank products between distinct outputs.
    table=np.zeros((h*32,35),np.uint8)
    table[:len(x)]=unpack_bits_35(x^y)
    grid=anf(table).reshape(h,M,L,35)
    def high(v):
        return dot(pack(anf(np.array([(v>>j)&1 for j in range(h)],np.uint8))),Hq)
    cols=[j for j in range(35) if j%7!=6]
    assert all(np.array_equal(grid[:,:,:,j],grid[:,:,:,j-1]) for j in range(6,35,7))
    reuse=0
    for lm in range(L):
        # 3-by-2-by-6 uses one 18-column block plus 12. 2-by-3-by-6 uses 3 blocks.
        for start,end in ([(0,18),(18,30)] if M==4 else [(0,10),(10,20),(20,30)]):
            idx=cols[start:end]
            ar=grid[:,:,lm,:][:,:,idx]
            xo=[[pack(anf(ar[:,mi,j])[1:]^ar[0,mi,j]) for mi in range(1,M)] for j in range(len(idx))]
            res=None
            if M==4:
                # The three pair planes ab, bc, ac have trivial common intersection.
                # Outputs i,j receive first+third and second+third.
                shared=[]
                for i in range(0,len(idx),2):
                    a,b,c=xo[i]
                    d0,f,g0=xo[i+1]
                    shared.extend([(1,2,a^d0,b,1<<i),(2,4,f,g0^c,2<<i),(1,4,d0,c,3<<i)])
                res=(None,shared)
            else:
                res=solve_staged_output_cover_gen(xo,h-1,M-1,[len(idx)],seed=169+lm)
            if not res:
                # A full rank block may need one zero-padded pair per odd column.
                ps=[(1<<a,(1<<(a+1)) if a+1<M-1 else 0,z[a],z[a+1] if a+1<M-1 else 0,1<<j)
                    for j,z in enumerate(xo) for a in range(0,M-1,2)]
            else:ps=res[1]
            assert len(ps)<=len(e.free),(len(ps),len(e.free))
            out=[dot(pack(ar[:,0,j]),Hq)^dot(pack(ar[0,1:,j]),Mq[1:]) for j in range(len(idx))]
            taps=[]
            for a,b,u,v,s in ps:
                # F*G and the product of low forms are absorbed into the pure terms.
                U=high(u<<1)^dot(b,Mq[1:]);V=high(v<<1)^dot(a,Mq[1:])
                t=e.scratch(U,V,'mixed')
                taps.append((t,U,V))
                low=0
                for i in each(a):
                    for j in each(b):low^=Mq[(i+1)|(j+1)]
                for j in each(s):out[j]^=high((u&v)<<1)^low^(1<<t)
                reuse+=s.bit_count()-1
            for j,c in enumerate(idx):
                o=(1<<c)*(3 if c%7==5 else 1)
                if lm:e.gate(out[j],Lq[lm],o<<11,'writes')
                else:e.lin(out[j],o)
            for t,U,V in reversed(taps):e.undo(t,U,V)
    # Release the quadratic before the cubic. Its remaining HMR phase is a single CCZ_IF.
    cubic=None
    for t,U,V,j in reversed(stack):
        if j==7:cubic=t;continue
        e.undo(t,U,V)
    e.measure(cubic,[(5,6,7)])
    assert len(e.free)==82
    st=analyze_toffoli_expectation(e.ops)
    return serialize_ops(e.ops),dict(engine=f'cascade_{l}_{5-l}_6',components=e.stats,shared_uses=reuse,**st),'strict'
if __name__=='__main__':
    for l in [3,2]:
        x,y=pair(load_candidate_input(Z)[0],1)
        out=tri(x,y,l)
        print(out[1],flush=True)
        bench(f'tri{l}_B1',x,y,out)


