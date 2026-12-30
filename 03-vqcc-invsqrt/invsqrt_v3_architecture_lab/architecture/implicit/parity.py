"""Force (K/2) mod 2 = 1 XOR d[4]. The inverse then needs six CCXs
for bit one, irrespective of how the high correction is synthesized.
"""
from packed import *
from overlap import envelope9

def make_table(M,margin=47000000):
    # For |z|=257 use the same bin as 255. Their rounded square
    # indices differ by 24, so their parities agree.
    mag=2*np.arange(128)+1
    sq=(3*mag*mag+64)>>7
    parity=1^(np.arange(16)&1)^(sq[:,None]&1)
    good=(M>=margin)&(((np.arange(45)&1)==parity[:,None,:,None]))
    lo=good.argmax(axis=3)-22
    hi=22-good[:,:,:,::-1].argmax(axis=3)
    assert np.all(good.any(axis=3))
    # Impose a jump of at most two between adjacent residual cells.
    # Propagate lower bounds in both directions. All changes are even.
    table=np.where(parity[:,None,:],-19,-20)
    table=np.maximum(lo,table)
    for i in range(1,64):table[:,i]=np.maximum(table[:,i],table[:,i-1]-2)
    for i in range(62,-1,-1):table[:,i]=np.maximum(table[:,i],table[:,i+1]-2)
    assert np.all(table<=hi)
    # Choose the closest value to zero in the remaining intervals.
    for i in range(1,64):hi[:,i]=np.minimum(hi[:,i],hi[:,i-1]+2)
    for i in range(62,-1,-1):hi[:,i]=np.minimum(hi[:,i],hi[:,i+1]+2)
    table=np.maximum(table,np.minimum(hi,parity[:,None,:]))
    # At z=1, g=0 the short join is allowed only if R>=0.
    # Then a=-d, hence its cell index is at most 15. Use -1 rather than
    # +1 wherever the parity constraint selects an odd coefficient.
    table[0,:16,(np.arange(16)&1)==0]=-1
    assert (np.abs(np.diff(table,axis=1))<=2).all()
    assert np.take_along_axis(good,(table+22)[:,:,:,None],axis=3).all()
    return table.astype(np.int8)

@lru_cache(None)
def rule17():
    return np.load(ROOT/'parity_rule.npy').astype(np.int64)

def contribution(z,a,d,tbl=None):
    if tbl is None:tbl=rule17()
    return tbl[np.minimum(np.abs(z)>>1,127),(a+512)>>4,(d-256)>>4]

def inverse_parity_shift(R,z,d):
    # Adjacent offset levels differ by <= 2. Since |t|<=20 is less
    # than 64, one tentative 16-wide cell look-up suffices.
    v=(R>>1)+((3*z*z+64)>>7)-4*d
    a0=np.clip(v>>2,-512,511)
    approx=contribution(z,a0,d)
    return 2*((v+np.sign(z)*approx)>>3)+1

def bit1(c,D,V,dst):
    # E=~D. Round(d/2^i) has low bit d_i XOR d_(i-1).
    # All products E[j+1]*I_j for j >= 7 vanish mod 2.
    # j=6 contributes E[7], j<6 takes six products.
    c.xor(dst,V[3],V[5],V[6],D[7])
    for j in range(6):
        w=V[5-j]
        if j==5:c.x(w)
        else:c.cx(V[4-j],w)
        c.x(D[1+j])
        c.ccx(D[1+j],w,dst)
        c.x(D[1+j])
        if j==5:c.x(w)
        else:c.cx(V[4-j],w)

def create():
    p=ROOT/'slack_parity.npy'
    M=np.load(p,mmap_mode='r') if p.exists() else envelope9(2,mb=7,rb=6,db=4)
    table=make_table(M)
    print(table.shape,table.min(),table.max(),np.abs(np.diff(table,axis=1)).max())
    np.save(ROOT/'parity_rule.npy',table)
if __name__=='__main__':create()

