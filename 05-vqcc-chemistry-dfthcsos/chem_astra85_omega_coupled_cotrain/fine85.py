# SPDX-License-Identifier: Apache-2.0
"""A low one-body penalty continuation with explicit W and offset refresh."""
from trust85 import *
from emit85 import make


def fit(source,count):
    name='Z'+source
    meta=json.loads(Path('results/'+source+'.json').read_text())
    x=load(meta['c'])
    z=np.load('tables/'+source+'.npz');x.e=z['tree_edges']
    q=z['angle_words'];w=z['W'];o=z['H2_I']-w.sum(1)
    n=meta['n'];P=bank.output_basis(meta['m'],meta['rankseed']);head=5*(14-n)
    t=time.time();trace=[];updates=[];reopens=[]
    for it in range(count):
        if it in (0,count//2):
            q,w,o,fit=stable(x,q,w,o,head,its=130,alpha=.11,frac=.001,eta=9.e-7,rounds=8)
            updates.append(fit)
            print('W',it,fit,rss(),flush=True)
        if it==1:
            # One fresh structured sweep in the improved physical chart.
            q,w,o,stat=conditional(x,q,w,o,n,meta['L'],P,.020,4)
            reopens.append(stat);print('reopen',stat,flush=True)
        alpha=.018 if it<count//2 else .012
        q,loc,take=propose(x,q,w,o,head//5,P,alpha,False,170)
        w,o=gap_retract(x,tensor(decode(q[N:],x.e),w),w,o)
        q=polish_one_shared(x,q,w,o,head//5)
        trace.append((loc,take))
    verify(x,q,P,meta['L'],n)
    path='tables/'+name+'.npz'
    store_table(path,q,x.e,w,o)
    meta.update(mode=name.split('_')[0],source=source,peak=check(),fit=updates[-1],weight_updates=updates,
                trace=trace,delta_reopened=reopens,elapsed_recovery=time.time()-t,pid=os.getpid())
    save('results/'+name+'.json',meta)
    return name

if __name__=='__main__':
    for s in sys.argv[1:]:
        key,count=s.split(',')
        name=fit(key,int(count))
        readback(['tables/'+name+'.npz'])
        make(name,'beam')
        if json.loads(Path('receipts/'+name+'.json').read_text())['passed']:make(name,'full')
