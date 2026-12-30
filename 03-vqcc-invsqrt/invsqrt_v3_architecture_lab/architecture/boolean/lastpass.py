"""One closed-loop refit with the measured phase angles. Keep the low digits.
The decoder is not required on this separate path."""
from finalize import *
from opt_tree import kernel,best
from joint_search import aligned,shifts
from narrow import column_shift
from fastlogic import blank

def search():
    A=np.load(HOME/'legal.npz')['B']
    fn=kernel()
    opt=[]
    # Only the carry-preserving versions may use these enlarged masks.
    for cutoff in [1,1000000,5000000,10000000,20000000,30000000,40000000]:
        mask=np.zeros(A.shape[:3],np.uint32)
        for t in range(-19,8):
            mask|=(A[:,:,:,t+22]>=cutoff).astype(np.uint32)<<(12-t)
        mask[0,:8,:]&=np.uint32(0xfffff000)
        assert np.all(mask)
        for method in ('all','upper','mixed','curve'):
            tree=best(fn,aligned(mask.ravel(),shifts(method)))
            net=dict(binary_tree=tree,method=method)
            tbl,n=unpack(net)
            slack=int(np.take_along_axis(A,tbl[:,:,:,None]+22,axis=3).min())
            assert slack>=cutoff
            phase=33/4*(.56*math.log2(2**64*33/(math.pi*slack))+5.3)+.25
            rows=[]
            for cap in (42,43,44,45):
                c=blank(cap,list(range(32,cap)),'NET')
                from joint_search import vector_for
                vector_for(net)(c,list(range(14)),list(range(14,19)),lambda t,_:12-t)
                rows.append([cap,price(c)+price(c,c.rev(c.ops))])
            net.update(leaves=n,cell_floor=cutoff,margin=slack,phase=phase,rows=rows)
            opt.append(net)
    fixed={}
    for q in (42,43,44,45):
        c=column_shift(q)
        fixed[q]=price(c)+price(c,c.rev(c.ops))-sum(x[3]+x[4] for x in c.summary() if x[0]=='LOW_AND_CARRY')
    candidates=sorted((q*(987+313.25+fixed[q]+v+net['phase']),num,q)
        for num,net in enumerate(opt) for q,v in net['rows'])
    score,num,cap=candidates[0]
    net=opt[num]
    print(score,cap,net['method'],net['leaves'],net['margin'],flush=True)
    save('last.json',dict(net=net,cap=cap,screened=sorted(candidates)))
    return net,cap

def fit_last(net):
    # The numeric phase fit has no impact on the selected row transitions.
    tab,_=unpack(net)
    w=np.empty(N,np.int64);e=np.empty(N,np.int64);tol=np.empty(N,np.int64)
    for x in test_batches():
        k,n,q,d,g=inputx(x)
        out,z,a,K,R,T,r,_,_=first9(g,d,True,tab)
        assert np.all((-16*d<=R)&(R<16*d)) and not ((z==1)&(R<0)).any()
        word=finish(x,out)
        target,tm=reference(x)
        ix=slice(int(x[0]-1),int(x[-1]))
        w[ix]=word
        e[ix]=((word.astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)-target).view(np.int64)
        tol[ix]=tm
    sol=ft.fit(w,e,tol)
    assert sol['min_slack']>0 and sol['actual_failed']==0
    sol['inputs']=N
    sol['observable_sha256']=hashlib.sha256(w.astype('<i8').tobytes()).hexdigest()
    save('last_angles.json',sol)
    print(sol['min_slack'],sol['charge'],flush=True)
@contextmanager
def last_rule():
    data=read(HOME/'last.json')
    net=data['net']
    tbl,_=unpack(net)
    old=assemble.rule
    rd=assemble.read
    try:
        assemble.rule=shift.rule=lambda:tbl
        assemble.read=lambda p: rd(HOME/'last_angles.json' if p==HOME/'phase.json' else p)
        yield net,data['cap']
    finally:
        assemble.rule=shift.rule=old
        assemble.read=rd
def build_last():
    with last_rule() as (net,cap):
        return assemble.build(cap,True,lambda q:adapt(q,net))
if __name__=='__main__':
    if '--search' in sys.argv:
        net,cap=search()
        fit_last(net)
    if '--emit' in sys.argv:
        with last_rule() as (net,cap):
            c=adapt(cap,net)
            shift.check_shift(c,next(test_batches(False)))
            assemble.publish('best',cap,True,lambda q:c)

