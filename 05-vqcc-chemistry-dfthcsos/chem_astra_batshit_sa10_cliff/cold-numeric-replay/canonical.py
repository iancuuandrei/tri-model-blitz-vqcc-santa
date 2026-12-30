# SPDX-License-Identifier: Apache-2.0
"""Exact signed interval chart for a discrete Givens tree."""
from metrics import *
def canonical(words,edges,b):
    s=np.zeros((len(words),n),bool)
    w=words.copy()
    for k in reversed(range(n-1)):
        p,c=edges[k]
        v=(s[:,p].astype(np.int64)*(1<<(b-1))+np.where(s[:,p]^s[:,c],-w[:,k],w[:,k]))%(1<<b)
        q=1<<(b-2)
        s[:,p]=(v>=q)&(v<3*q)
        w[:,k]=(v+s[:,p]*(1<<(b-1)))%(1<<b)
    assert np.all((w>>(b-1))==((w>>(b-2))&1))
    return w
def run(path,b,out):
    z=dict(np.load(path+'.npz'))
    before=diagnose(z,b)
    v,u=unpack_words(z,b)
    z['angle_words']=canonical(z['angle_words'],z['tree_edges'],b)
    a,c=unpack_words(z,b)
    gap=np.max(abs(1.-abs((u*c).sum(2))))
    assert gap<1.e-12
    z.update(U=c)
    after=diagnose(z,b)
    for k in ('lambda_eff','error_1','error_2','E_gap'):assert abs(before[k]-after[k])<1.e-8
    assert after['passed_screen']
    np.savez(out,**z)
    write(out+'.json',after)
    print(out,after,'projector deviation',gap,flush=True)
if __name__=='__main__':run(sys.argv[1],int(sys.argv[2]),sys.argv[3])
