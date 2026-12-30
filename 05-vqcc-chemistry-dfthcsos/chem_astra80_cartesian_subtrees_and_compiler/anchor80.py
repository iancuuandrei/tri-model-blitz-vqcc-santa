# SPDX-License-Identifier: Apache-2.0
"""A complete connected experiment on the actual first 4 strict11 batches. Fixed-weight diagnostic."""
from chains80 import narrow
from frontier import *
from measure import strict,metrics,rawref
from v7_tools80 import low_features
from cost80 import costs
from trace80 import recheck
def nearest(delta,m):
    """Minimum Hamming distance per active bit to the 128 codewords on each full bank."""
    n=len(delta);assert n%16==1
    cols=[6*i+j for j in reversed(range(6)) for i in range(5)]
    code=np.c_[np.ones(16,dtype=np.int16),low_features()]
    book=(((np.arange(128)[:,None]>>np.arange(7))&1)@code.T)&1
    vals=((delta[:-1,None]>>np.arange(30,dtype='u8'))&1).reshape(-1,16,30)
    a=vals.transpose(0,2,1).astype('i2')*2-1
    dots=a@(book.T.astype('i2')*2-1)
    chosen=dots.argmax(2)
    chosen[:,cols[m:]]=dots[:,:,:2].argmax(2)[:,cols[m:]]
    v=book[chosen].transpose(0,2,1).reshape(-1,30).astype('u8')@(np.uint64(1)<<np.arange(30,dtype='u8'))
    return np.r_[v,delta[-1]]
def run(m,raw):
    z,c,q,e,w,o,y=strict()
    n=len(y);g=(y[:,:5]>>6)^((y[:,:5]>>5)&1)
    new=y.copy();rows=[]
    for k in range(4,15):
        prev=new[:,k*5-5:k*5];orig=y[:,k*5:k*5+5]
        d=nearest(payload(prev)^payload(orig),m)
        post=words(d^payload(prev),5,g)
        new[:,k*5:k*5+5]=post
        ops,s=narrow(prev,post,g[::16],80+k,use_gauge=False)
        assert s['m']==m
        r=record(f'anchor_{m}_{k}',ops,prev,post,dict(s,k=k))
        assert recheck(r['trace'])['ccx']==r['ccx']
        rows.append(r)
    leaders=json.load(open('results/strict_leaders.json'))
    assert np.array_equal(new[:,:20],y[:,:20])
    cc=sum(r['ccx'] for r in leaders+rows)
    p=costs((11,127,42))
    v=metrics(new,e,w,o,raw)
    rec=dict(m=m,L=6,ccx=cc,counts=[r['ccx'] for r in leaders+rows],conditional_M=(p['T_nl']+2*cc)*p['Q']*46.94/1e6,
        changed=int(np.count_nonzero(new!=y)),quantized=v,peak=check())
    print(rec,flush=True)
    save('results/anchor_'+str(m)+'.json',dict(summary=rec,loaders=rows))
if __name__=='__main__':
    raw=rawref()
    for m in [24,22,20,18]:run(m,raw)
