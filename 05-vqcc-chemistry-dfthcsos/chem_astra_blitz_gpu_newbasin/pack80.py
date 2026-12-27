# SPDX-License-Identifier: Apache-2.0
"""A reversible 80 x 21 address layout for the 1,666-row ROM."""
from compile_xor import Emit,ones,anf,mobius
from rank import cols,reduce_basis
import numpy as np
import kickmix as km
def relabel(x):
    z=x>>6
    c=(x>>4)&3
    if z<21:return x&63,z
    y=(z&7)|(c<<3)
    if (y&22).bit_count()%2:y^=27
    y^=13
    if (y&11).bit_count()%2:y^=9
    return 64+(x&15),y
def rotation(a,b,g):
    # For b.a=0, apply x <- x + g a (b.x) with one CCX.
    assert not (a&b).bit_count()%2
    bit=next(ones(a))
    idx=[k for k in ones(b) if k!=bit]
    pre=[('CX',6+bit,6+k) for k in ones(a) if k!=bit]
    pre+=[('CX',6+k,6+idx[0]) for k in idx[1:]]
    return pre+[('CCX',g,6+idx[0],6+bit)]+pre[::-1]
def layout(g):
    # In the tail sector, z in 21..26 obeys z4=1, z3=1 xor z2.
    # Clear z3,z4 and swap both bits with c before the affine transform.
    seq=[('CX',g,9),('CCX',g,8,9),('CX',g,10)]
    for x,y in [(4,9),(5,10)]:seq.extend([('CX',x,y),('CCX',g,y,x),('CX',x,y)])
    seq+=rotation(27,22,g)+[('CX',g,6+j) for j in ones(13)]+rotation(9,11,g)
    return seq
class Pack80(Emit):
    def flag(self,undo=False):
        # z4 and (z3 or (z2 and (z1 or z0))). The temporary labels
        # are erased before the high algebra is generated.
        if not undo:self.g=self.spare.pop()
        u,v,w=[self.spare.pop() for _ in range(3)]
        if not undo:
            self.gate('X',6);self.gate('X',7)
            self.gate('CCX',6,7,u)
            self.gate('X',6);self.gate('X',7)
            self.gate('X',u)
            self.gate('CCX',8,u,v)
            self.gate('X',9);self.gate('X',v)
            self.gate('CCX',9,v,w)
            self.gate('X',9);self.gate('X',v)
            self.gate('X',w)
            self.gate('CCX',10,w,self.g)
            # The flag survives the erasure of this three-wire path.
            self.boundary=(u,v,w)
        else:
            raise ValueError('unused')
    def unflag(self):
        u,v,w=self.boundary
        self.clear(self.g,10,w)
        self.gate('X',w)
        self.gate('X',9);self.gate('X',v)
        self.clear(w,9,v)
        self.gate('X',9);self.gate('X',v)
        self.clear(v,8,u)
        self.gate('X',u)
        self.gate('X',6);self.gate('X',7)
        self.clear(u,6,7)
        self.gate('X',6);self.gate('X',7)
        self.spare.extend([w,v,u,self.g])
    def solve(self,d):
        assert len(d)==1666 and self.b==8
        mapping=[relabel(i) for i in range(len(d))]
        assert len(set(mapping))==len(mapping)
        assert all(0<=h<80 and 0<=l<21 for h,l in mapping)
        full=np.zeros((21,80,5),dtype=np.int64)
        for j,(h,l) in enumerate(mapping):full[l,h]=d[j]
        truth=cols(full.reshape(-1,5),self.b)
        H=[];L=[];mix=[]
        mask=(1<<80)-1
        for x in truth:
            co=mobius([(x>>(80*j))&mask for j in range(21)],5)
            H.append(co[0])
            L.append([int(r&1) if j else 0 for j,r in enumerate(co)])
            mix.append([int(r^(mask if r&1 else 0)) if j else 0 for j,r in enumerate(co)])
        basis,fans=reduce_basis([sum(x<<(80*j) for j,x in enumerate(row)) for row in mix])
        pairs=[(1,2),(3,4),(5,6),(7,8),(9,10),(11,16),(12,15),(13,14),(17,18),(19,20)]
        for i,j in pairs:
            for m,fan in zip(basis,fans):
                X,Y=mix[m][i],mix[m][j]
                if not(X or Y):continue
                for z in fan:
                    H[z]^=X&Y
                    if (i|j)<21:L[z][i|j]^=1
        self.flag()
        self.H[64]=self.g
        # Release three flag intermediates now and recompute them at the end.
        u,v,w=self.boundary
        self.gate('X',w)
        self.gate('X',9);self.gate('X',v)
        self.clear(w,9,v)
        self.gate('X',9);self.gate('X',v)
        self.clear(v,8,u)
        self.gate('X',u)
        self.gate('X',6);self.gate('X',7)
        self.clear(u,6,7)
        self.gate('X',6);self.gate('X',7)
        self.spare.extend([w,v,u])
        for op in layout(self.g):self.gate(*op)
        for k in range(1,80):self.build(self.H,k)
        assert len(self.spare)==3
        for z,h in enumerate(H):
            for k in anf(h,True):
                if k:self.gate('CX',self.H[k],11+z)
                else:self.gate('X',11+z)
        def create(k,l,r):
            t=self.spare.pop()
            self.gate('CCX',self.L[l],self.L[r],t)
            self.L[k]=t
            self.parents[t]=(self.L[l],self.L[r])
        def pair(i,j):
            for k in [i,j]:
                for z,s in enumerate(L):
                    if s[k]:self.gate('CX',self.L[k],11+z)
            for m,fan in zip(basis,fans):
                self.product(i,j,mix[m][i],mix[m][j],fan)
        def drop(*labels):
            for k in labels:self.erase(self.L,k)
        pair(1,2)
        create(3,1,2);pair(3,4)
        create(5,1,4);create(6,2,4);pair(5,6);drop(6,5)
        create(7,3,4);pair(7,8);drop(7)
        create(9,1,8);create(10,2,8);pair(9,10);drop(10,9)
        create(11,3,8);pair(11,16);drop(11)
        create(12,4,8);create(15,3,12);pair(12,15);drop(15,3)
        create(13,1,12);create(14,2,12);pair(13,14);drop(14,13,12)
        create(17,1,16);create(18,2,16);pair(17,18);drop(18)
        create(19,2,17);create(20,4,16);pair(19,20);drop(20,19,17)
        for k in reversed(range(1,80)):self.erase(self.H,k)
        for op in reversed(layout(self.g)):self.gate(*op)
        u,v,w=[self.spare.pop() for _ in range(3)]
        self.gate('X',6);self.gate('X',7)
        self.gate('CCX',6,7,u)
        self.gate('X',6);self.gate('X',7)
        self.gate('X',u)
        self.gate('CCX',8,u,v)
        self.gate('X',9);self.gate('X',v)
        self.gate('CCX',9,v,w)
        self.gate('X',9);self.gate('X',v)
        self.gate('X',w)
        self.boundary=(u,v,w)
        self.unflag()
        assert not self.parents and len(self.spare)==76
        return km.Circuit('\n'.join(self.lines)),len(basis)
