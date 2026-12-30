# SPDX-License-Identifier: Apache-2.0
# #74 V5-APEX geometry excerpt adapted for single-threaded CPU by #79.
from common import np,N,dm,angles,step as STEP,stiffness as row_mass
def sample_price(h):
    return h/(1+(h/2.6e-8)**.385)

def leaf_order(edges):
    # Reverse the rotations to recover the binary tree and its leaf seriation.
    seq=[[j] for j in range(N)]
    for p,c in edges[::-1]:
        assert seq[p] and seq[c]
        seq[p]+=seq[c]
        seq[c]=[]
    assert sorted(seq[0])==list(range(N))
    return np.asarray(seq[0])

def skew_tree(u,w,balanced,discount=.35):
    """Minimize a sensitivity and grid-alignment surrogate over contiguous subtrees.

    Restrict the split ratio to avoid a long chain. Each split's local angular
    sensitivity depends on its descendants, independent of all ancestor signs.
    Absolute components give the same grid distance under sign changes.
    """
    order=leaf_order(balanced)
    strength=row_mass(u,w)
    sums=np.c_[np.zeros(len(u)),np.cumsum(u[:,order]**2,axis=1)]
    dp=np.zeros((N,N+1))
    cuts={}
    for length in range(2,N+1):
        gap=max(1,int(np.ceil(.25*length)))
        for i in range(N+1-length):
            j=i+length
            cut=np.arange(i+gap,j-gap+1)
            parent=np.maximum(0.,sums[:,j]-sums[:,i])
            h=4.*strength*parent
            p=sample_price(h)
            # Charge a fraction of the current rounding distance. The remaining
            # price models free-angle readjustment before the actual hard lock.
            ix=np.flatnonzero(p>1e-14)
            xa=sums[ix,i,None]; xb=sums[ix,j,None]
            m=sums[ix[:,None],cut]
            x=np.arctan2(np.sqrt(np.maximum(0.,xb-m)),np.sqrt(np.maximum(0.,m-xa)))/STEP
            penalty=(p[ix,None]*(12*(x-np.rint(x))**2-1)).sum(0)
            z=dp[i,cut]+dp[cut,j]+p.sum()+discount*penalty
            choice=z.argmin()
            cuts[i,j]=int(cut[choice]);dp[i,j]=z[choice]
    out=[]
    def visit(i,j,depth):
        if j==i+1: return int(order[i])
        k=cuts[i,j]
        a,b=sorted([visit(i,k,depth+1),visit(k,j,depth+1)])
        out.append((depth,a,b))
        return a
    assert visit(0,N,0)==0
    tree=np.array(sorted(out),dtype='<i8')[:,1:].copy()
    assert np.max(abs(dm.reconstruct_u_vectors(angles(u,tree)/np.pi,tree)-u))<1e-11
    return tree

