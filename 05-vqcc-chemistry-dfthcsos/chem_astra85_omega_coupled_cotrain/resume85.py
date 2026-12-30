# SPDX-License-Identifier: Apache-2.0
"""Continue a scored integer table with its exact frozen delta set and gauge."""
from run85 import *
from emit85 import make


def extra(src,steps,alpha):
    name='E'+src
    x=load(int(src.split('_')[1]))
    z=np.load('tables/'+src+'.npz')
    x.e=z['tree_edges'];q=z['angle_words'];w=z['W'];o=z['H2_I']-w.sum(1)
    data=json.loads(Path('results/'+src+'.json').read_text())
    P=bank.output_basis(data['m'],data['rankseed']);n=data['n']
    head=14-n;trace=[];start=time.time()
    old=q.reshape(A,15,5)[:,head:].copy()
    for i in range(steps):
        q,loc,take=propose(x,q,w,o,head,P,alpha,False,180)
        w,o=gap_retract(x,tensor(decode(q[N:],x.e),w),w,o)
        q=polish_one_shared(x,q,w,o,head)
        trace.append((loc,take))
    verify(x,q,P,data['L'],n)
    new=q.reshape(A,15,5)[:,head:]
    assert np.array_equal(old[:,1:]^old[:,:-1],new[:,1:]^new[:,:-1])
    path='tables/'+name+'.npz'
    store_table(path,q,x.e,w,o)
    data.update(peak=check(),trace=trace,mode=name.split('_')[0],source=src,elapsed_recovery=time.time()-start,
                residual_alpha=alpha,pid=os.getpid())
    save('results/'+name+'.json',data)
    return name

if __name__=='__main__':
    for cli in sys.argv[1:]:
        src,count,weight=cli.split(',')
        name=extra(src,int(count),float(weight))
        readback(['tables/'+name+'.npz'])
        make(name,'full')
