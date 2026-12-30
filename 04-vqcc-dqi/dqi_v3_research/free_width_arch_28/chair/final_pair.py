# SPDX-License-Identifier: Apache-2.0
"""All gates including scan and deferred signs for the frozen double swap.
Full original cohort, plus a separate challenge batch of twelve witnesses."""
from linked4 import *
from fixed_order import chosen
from reorder import examples
from singular import j,tw,moments
def witnesses(q,tape):
    assert not tape
    x,raw,oracle,lab=examples()
    exp=load(ROOT/'receipts'/'order_samples.json')['VERIFIED']['cohorts']['blind']['examples']
    assert len(exp)==1
    r=exp[0];roots=np.array(r['roots'],np.int32)[:,None]
    e=np.arange(1,len(roots)+1,dtype=np.int32)[:,None]
    s=moments(roots,e)
    d=tw.locator(I[roots]);p=j.series(d[::-1],s[::-1],70);assert not p[35:].any()
    x=np.vstack((x,np.vstack((d,p[:35][::-1])).T)).astype(np.uint16)
    raw=np.vstack((raw,s.T)).astype(np.uint16)
    cells,count,n,_=oracle
    out=np.zeros((len(count),n+1),np.uint32);out[:,:n]=cells
    for z,b in zip(roots[:,0],e[:,0]):
        out[z,count[z]]=(n<<12)|int(b);count[z]+=1
    h=hashlib.sha256()
    for k in range(1,len(count)):
        h.update(int(count[k]).to_bytes(4,'little'));h.update(out[k,:count[k]].tobytes())
    return x,x,raw,(out,count,n+1,h.hexdigest()),dict(numerator='P',domain='12 known witnesses on supplied DP')
def main():
    a,solver=chosen();op=joined(solver)
    short=quick_regression(op,solver)
    if '--fast' in sys.argv:return
    opts=dict(kernel=op,word_oracle=lambda x:word(solver,x))
    extra=integrated(False,False,876,make_input=witnesses,**opts)
    normal=integrated(False,False,876,**opts)
    prior=load(ROOT/'receipts'/'pair_scan.json')['VERIFIED']
    for k in ('raw_sha','source_sha','padded_sha','scan_sha','scan','opening'):
        assert normal[k]==prior[k],k
    assert prior['total_T']-normal['total_T']==2446 and normal['total_T']==extra['total_T']==143237
    finish('final_pair',dict(order=list(solver.D),physical=normal,extra=extra),
           scope='Reversible from DP for two separate batches. The 12 cases were used to select the public order. No input gate or global correctness claim.')
if __name__=='__main__':main()
