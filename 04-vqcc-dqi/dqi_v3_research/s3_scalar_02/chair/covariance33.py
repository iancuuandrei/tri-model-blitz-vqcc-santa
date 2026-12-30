# SPDX-License-Identifier: Apache-2.0
"""All ordered pairs of basis polynomials for the Bézoutian congruence."""
from chart33 import *
def bez(a,b):
    # One column per pair of input polynomials in descending quotient loop.
    n=len(a)-1
    prod=mul(a[:,None,:],b[None,:,:])^mul(b[:,None,:],a[None,:,:])
    R=prod.copy();H=zeros(n,n,a.shape[1])
    for h in range(n-1,-1,-1):
        H[h]=R[h+1,:n]
        R[h+1,:n]^=H[h];R[h,1:]^=H[h]
    assert not R.any()
    eq(H,H.transpose(1,0,2))
    return H
def transform(P,H):
    n=len(P)
    def action(x):return F.lin(P,x.reshape(n,-1)).reshape(x.shape)
    return action(action(H).transpose(1,0,2)).transpose(1,0,2)
def main():
    eye=np.eye(18,dtype=F.Z)
    a=np.repeat(eye,18,axis=1);b=np.tile(eye,(1,18))
    H=bez(a,b)
    tests=[]
    for rev in (False,True):
        T=shift(17);P=shift(16)
        if rev:T=T[::-1];P=P[::-1]
        Q=bez(F.lin(T,a),F.lin(T,b))
        eq(Q,transform(P,H))
        tests.append(dict(swapped=rev,pairs=a.shape[1],values=Q.size,sha=sha(Q)))
    # Source and target have independent 18,18,17,17-word blocks.
    exchanges=18//2*2+17//2*2
    assert exchanges==34
    v=dict(checks=tests,field_entries=sum(x['values'] for x in tests),matrix_failures=0,
           conditional_swaps=exchanges,per_call_T=exchanges*12+2*11)
    print('VERIFIED',v)
    write_result('covariance',v,scope='Bilinear identity for each branch. The singularity frequency is measured separately.')
if __name__=='__main__':main()
