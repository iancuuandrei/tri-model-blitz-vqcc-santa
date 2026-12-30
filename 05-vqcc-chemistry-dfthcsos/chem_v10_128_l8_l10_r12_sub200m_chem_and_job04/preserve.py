# SPDX-License-Identifier: Apache-2.0
"""Retain the original B14 subspace. Optimize joint B13/B14 pairs."""
from campaign import *

def basis_rows(t):
    basis={}
    a=[np.zeros(5,'u1')]
    for row in t:
        y=int.from_bytes(row.tobytes(),'little')
        while y:
            i=y.bit_length()
            if i not in basis:
                basis[i]=y
                a.append(row.copy())
                break
            y^=basis[i]
    mat=a[0][None]
    for v in a[1:]:mat=np.vstack((mat,mat^v))
    return mat

def table(q,m):
    delta=np.arange(64)[:,None]
    options=np.arange(64)
    signed=(options+32)%64-32
    # jointly optimize the previous and current word, preserving the carrier
    tab=np.empty((len(q),5,64))
    root=np.empty(tab.shape,'u1')
    for j in range(5):
        a,b=q[:,65+j],q[:,70+j]
        for s in range(0,len(q),64):
            ix=slice(s,s+64)
            da=signed-signed[a[ix,None]&63]
            db=signed[delta^options]-signed[b[ix,None,None]&63]
            p=m[ix,65+j,None,None]*da[:,None,:]**2+m[ix,70+j,None,None]*db**2
            tab[ix,j]=p.min(2)
            root[ix,j]=p.argmin(2)
    return tab,root

def fix(q,m,level):
    z=q[:,-5:]^q[:,-10:-5]
    i=np.arange(len(q))
    t=z^z[i%16]^z[i//16*16]^z[0]
    codes=basis_rows(t)
    assert len(codes)==65536
    tab,root=table(q,m)
    corrected=z.copy()
    # Canonical ANF elimination. A check at m cannot break a lower check.
    for mask in sorted(MASKS[level]):
        ix=np.arange(0,len(z)-mask,16)[:,None]+[j for j in range(16) if j&mask==j]
        err=np.bitwise_xor.reduce(corrected[ix],axis=1)
        corrected[ix[:,-1]]^=err
    # Exact minimization along each null generator with the 16-bit code
    # alphabet. Checks unchanged even on the short last bank.
    def price(a,ids):
        val=0.
        for j in ids:
            b=corrected[j]
            for k in range(5):val=val+tab[j,k,(a[:,k]^b[k])&63]
        return val
    for start in range(0,len(q),16):
        ix=np.arange(start,min(start+16,len(q)))
        if np.array_equal(corrected[ix],z[ix]):continue
        gens=[ix[np.flatnonzero((ix%16)&i==i)] for i in reversed(range(len(ix))) if i not in MASKS[level]]
        # Include all weight-two paths, including those outside the monomial basis.
        s=syndrome(MASKS[level])[:len(ix)]
        gens=[ix[[a,b]] for a in range(len(ix)) for b in range(a) if s[a]==s[b]]+gens
        for _ in range(2):
            changed=False
            for ids in gens:
                if not np.any(corrected[ids]^z[ids]):continue
                k=price(codes,ids).argmin()
                if k:corrected[ids]^=codes[k];changed=True
            if not changed:break
    b=q.copy()
    for j in range(5):
        a=root[i,j,corrected[:,j]&63]
        b[:,65+j]=((a.astype(int)+32)%64-32+64*carrier(q[:,65+j]).astype(int))%128
        b[:,70+j]=b[:,65+j]^corrected[:,j]
    return b

def run(name,level):
    x,q,e,w,o=read(name)
    m=stiffness(x,e,w)
    z=fix(q,m,level)
    a=audit(z,{14:(16,MASKS[level])})
    st,v,b=measure(z.astype(float),e,w,o,7,5,allow_off_gap=name!='100')
    label=f'preserve_{name}_{level}'
    if max(st['e1'],st['e2'])<=20:
        np.savez(label+'.npz',angle_words=z,W=v,o=b,tree_edges=e)
    emit(label,dict(**st,audit=a,diff=int(np.sum(z!=q))))
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]))
