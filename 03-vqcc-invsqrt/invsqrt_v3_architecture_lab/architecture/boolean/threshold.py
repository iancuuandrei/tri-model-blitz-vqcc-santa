"""Fitted integer Boolean law for the top carry of the inverse.
All 1024 address intervals are checked. The fit only has to choose the
right cell and sign, not reproduce the original rounded square.
"""
from selected import *
from fastsquare import small_lookup,conditional_step,add_constant,cond_add
LOW=np.array([0,0,1,1,1,1,1,1,2,2,3,3,4,5,5,6,7,7,8,9,10,11,12,13,14,16,17,18,20,21,22,23],np.int64)
HIGH=np.array([0,2,3,4,2],np.int64)
def verify_law():
    data=np.load(HOME/'selected_limits.npz')
    lo,hi=data['lo'].ravel(),data['hi'].ravel()
    b=wrap(np.arange(1024)//2,9)
    e=np.arange(1024)&1
    a=np.where(b<0,~b,b)
    idx=lo>-500
    high=np.minimum(a>>5,4)
    low=a&31
    value=48*high**2+3*high*low+HIGH[high]+2*LOW[low]+e*(3-8*(b<0))
    assert np.all((value[idx]>=lo[idx])&(value[idx]<=hi[idx]))
    return int(idx.sum())

def refit():
    from scipy.optimize import milp,Bounds,LinearConstraint
    data=np.load(HOME/'selected_limits.npz')
    lo,hi=data['lo'].ravel(),data['hi'].ravel()
    b=wrap(np.arange(1024)//2,9);e=np.arange(1024)&1
    h=b<0;a=np.where(h,~b,b);high=a>>5;low=a&31
    base=48*high*high+3*high*low
    A=np.stack([2*(low==i)for i in range(32)]+[(high==i).astype(int)for i in range(5)]+[e,e*h],axis=1)
    co=LinearConstraint(A,lo-base,hi-base)
    ans=milp(np.zeros(39),integrality=1,bounds=Bounds([0]*32+[-8]*5+[0,-12],[24]*32+[12]*5+[6,-4]),constraints=co,options={'threads':1})
    assert ans.success
    return np.rint(ans.x).astype(np.int64).tolist()

def evaluate(c,m,e9,Y):
    from emit import folded,flipby
    folded(c,m)
    h0,h1,h2=m[5:8]
    small_lookup(c,m[:5],Y[1:],LOW,1)
    for i,control in enumerate([h0,h1]):
        cond_add(c,control,m[:5],Y[i:])
        cond_add(c,control,m[:5],Y[i+1:])
    add_constant(c,Y,50,h0)
    add_constant(c,Y,195,h1)
    conditional_step(c,[h0,h1],3,Y,191)
    add_constant(c,Y,770,h2)
    folded(c,m)
    add_constant(c,Y,3,e9)
    conditional_step(c,[e9,m[-1]],3,Y,-8)
    diff(c,V,Y[2:])
    add_constant(c,Y,-514+8)
    c.x(m[0]);c.x(m[1])
    c.ccx(m[0],V[0],m[1])
    diff(c,m[:2],Y[2:])
    c.ccx(m[0],V[0],m[1])
    c.x(m[0]);c.x(m[1])

def fitted_inverse(cap):
    old=decode.biased
    try:
        verify_law()
        decode.biased=evaluate
        return inverse(cap)
    finally:decode.biased=old

if __name__=='__main__':
    print('admissible',verify_law(),flush=True)
    if '--refit' in sys.argv:print(refit())
    with selected():
        c=fitted_inverse(36)
        print(c.summary(),price(c))
        decode.check_decoder(c,next(test_batches(False)))

