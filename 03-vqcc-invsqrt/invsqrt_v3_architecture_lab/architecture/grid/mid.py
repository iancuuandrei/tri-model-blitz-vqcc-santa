"""Midpoint-biased cells. The low quotient bits give U=8*h+5.
A +1/2 translation of the old p boundaries centers these cells and
turns the starting residue into the bitwise complement of g.
"""
from pipeline import *
def theta(p,d):
    # p_actual=p+1/2. Keep 31 fractional bits, using a staged
    # cubic to avoid any overflow in signed int64.
    w=2*p+1
    h=w*d*d
    t=-(h<<9)+((3*h*w)>>19)-(((h*w>>20)*w)>>24)
    return t>>31

def midpoint(g,d,trace=False):
    p=np.zeros_like(g)
    t=-np.ones_like(g)
    r=~g
    history=[]
    for j in range(17,1,-1):
        a=np.where(r>=0,1,-1)
        p=p+(a<<j)
        tn=theta(p,d)
        r=r+tn-t
        if trace:history.append((a,p,tn,r,tn-t))
        t=tn
    out=(p>>2)-(r<0)
    if trace:return out,r,history
    return out

def reverse(h,d,drop=2):
    assert drop==2
    r=(h&1)-1
    p=(h-r)<<2
    t=theta(p,d)
    v=h+(1<<16)
    for j in range(2,18):
        a=2*((v>>(j-1))&1)-1
        p=p-(a<<j)
        tn=theta(p,d)
        r=r+tn-t
        assert np.array_equal(a>0,r>=0)
        t=tn
    assert not p.any() and np.all(t==-1)
    return ~r

def select(x,k,q,d,g):
    h,r,_=midpoint(g,d,True)
    assert r.min()>=-1 and r.max()<=0
    assert np.array_equal(reverse(h,d),g)
    return h*4+2
if __name__=='__main__':
    out=phase(select)
    save('mid.json',dict(inverse_failures=0,**out))
