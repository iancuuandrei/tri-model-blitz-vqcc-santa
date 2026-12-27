# SPDX-License-Identifier: Apache-2.0
"""Nested six-column parity codes. Preserve free high-amplitude decisions."""
from raw import *
from functools import lru_cache

@lru_cache(None)
def alphabet(count,length):
    checks=[63,0b000111,0b011001,0b101010,0b110000,0b000001]
    if count==2:checks=[0b011011,0b110110]
    if count==3:checks=[0b101010,0b110011,0b111100]
    if count==4:checks=[0b101010,0b110011,0b111100,0b010011]
    if count==5:checks=[1<<k|1 for k in range(1,6)]
    vals=np.arange(1<<length)
    for m in checks[:count]:
        vals=vals[np.array([(int(u)&m).bit_count()%2==0 for u in vals],bool)]
    return ((vals[:,None]>>np.arange(length))&1).astype(int)

def allocation(scheme):
    p=scheme[1:].split('-')
    counts=[int(p[0])]*13
    for at,v in zip(p[1::2],p[2::2]):counts[int(at):]=[int(v)]*(13-int(at))
    return counts

def allowed(a,amplitude,counts,lock=None):
    """Minimum squared angular displacement in each active code.
    Costs are measured in units of one rotation word. During QAT only
    committed and currently selected positions vote on the next coset."""
    z=np.zeros_like(a,dtype=int)
    for k,count in enumerate(counts):
        if not count:continue
        sl=slice(6*k,6*k+6)
        v=a[...,sl]
        C=alphabet(count,v.shape[-1])
        diff=1.-4*abs(v/2-np.rint(v/2))
        cost=diff*amplitude[...,sl]**2
        if lock is not None:
            force,now=lock
            cost=np.where(force[...,sl],np.sign(diff)*1.e6,np.where(now[...,sl],cost,0.))
        ch=np.argmin(cost@C.T,axis=-1)
        z[...,sl]=C[ch]
    return z
def check(q,counts):
    for k,count in enumerate(counts):
        if not count:continue
        a=q[...,6*k:6*k+6]&1
        C=alphabet(count,a.shape[-1])
        assert (a[...,None,:]==C).all(-1).any(-1).all()
def active_strides(counts):
    return np.repeat(np.where(np.asarray(counts)>0,2,1),6)[:75]

