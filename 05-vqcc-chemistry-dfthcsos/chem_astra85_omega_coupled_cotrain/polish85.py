# SPDX-License-Identifier: Apache-2.0
"""Continue m=16 from a feasible word code, with stricter weight recovery."""
from trust85 import *
from emit85 import make


def main(src,label,rounds):
    source=f'{src}_42_2_16_12'
    name=f'{label}_42_2_16_12'
    meta=json.loads(Path('results/'+source+'.json').read_text())
    x=load()
    zp=np.load('tables/'+source+'.npz');x.e=zp['tree_edges']
    q=zp['angle_words'];w=zp['W'];o=zp['H2_I']-w.sum(1)
    P=bank.output_basis(16,meta['rankseed']);trace=[];updates=[];reopen=[];t=time.time()
    for i in range(rounds):
        if i in (0,rounds//2):
            q,w,o,stat=conditional(x,q,w,o,2,12,P,.009,5)
            reopen.append(stat)
            print('reopen',stat,flush=True)
        a=.009 if i<rounds//2 else .013
        q,loc,take=propose(x,q,w,o,12,P,a,False,200)
        w,o=gap_retract(x,tensor(decode(q[N:],x.e),w),w,o)
        q=polish_one_shared(x,q,w,o,12)
        trace.append((loc,take))
        if i in (rounds//2-1,rounds-1):
            q,w,o,f=stable(x,q,w,o,60,its=160,alpha=.19,frac=0.,eta=9e-7,rounds=10,psd=False)
            updates.append(f)
            print('weights',f,flush=True)
    # Copy rotations preserve the reconstruction and gap but can reduce Lambda.
    w,o=rotate(w,o,iters=350)
    verify(x,q,P,12,2)
    path='tables/'+name+'.npz'
    store_table(path,q,x.e,w,o)
    meta.update(mode=label,source=source,peak=check(),fit=updates[-1],weight_updates=updates,
                trace=trace,delta_reopened=reopen,elapsed_recovery=time.time()-t,pid=os.getpid())
    save('results/'+name+'.json',meta)
    readback([path])
    make(name,'beam')
    if json.loads(Path('receipts/'+name+'.json').read_text())['passed']:make(name,'full')
if __name__=='__main__':main(sys.argv[1],sys.argv[2],int(sys.argv[3]))
