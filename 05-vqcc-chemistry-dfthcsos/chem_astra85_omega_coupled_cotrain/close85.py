# SPDX-License-Identifier: Apache-2.0
"""Final coupled (16,12) feasibility attempt, including the last W-only step."""
from trust85 import *
from emit85 import make


def close(name,src,rounds,alpha,eta):
    x=load()
    path='tables/'+name+'.npz'
    z=np.load('tables/'+src+'.npz')
    x.e=z['tree_edges'];q=z['angle_words'];w=z['W'];o=z['H2_I']-w.sum(1)
    meta=json.loads(Path('results/'+src+'.json').read_text())
    P=bank.output_basis(16,meta['rankseed']);trace=[];updates=[];start=time.time()
    for i in range(rounds+1):
        if i in (0,rounds//2,rounds):
            wt=.10 if i!=rounds else .58
            q,w,o,fit=stable(x,q,w,o,60,its=135 if i<rounds else 170,alpha=wt,frac=0.,
                             eta=eta,rounds=10,psd=False)
            updates.append(fit)
            print(name,'W',i,fit,rss(),flush=True)
        if i==rounds:break
        q,loc,take=propose(x,q,w,o,12,P,alpha,False,170)
        w,o=gap_retract(x,tensor(decode(q[N:],x.e),w),w,o)
        q=polish_one_shared(x,q,w,o,12)
        trace.append((loc,take))
    verify(x,q,P,12,2)
    store_table(path,q,x.e,w,o)
    meta.update(mode=name.split('_')[0],source=src,peak=check(),fit=updates[-1],weight_updates=updates,
                trace=trace,alpha_residual=alpha,delta_reopened=[],elapsed_recovery=time.time()-start,pid=os.getpid())
    save('results/'+name+'.json',meta)
    readback([path])
    make(name,'beam')
    if json.loads(Path('receipts/'+name+'.json').read_text())['passed']:make(name,'full')

if __name__=='__main__':
    dst,src,n,alpha,eta=sys.argv[1:]
    close(dst+'_42_2_16_12',src+'_42_2_16_12',int(n),float(alpha),float(eta))
