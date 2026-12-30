"""Reselect the residual bits together with a cheap affine or conditional
address offset. Optimize *all* variable orders, not just leading prefixes.
"""
from opt_tree import *
from narrow import column_shift
import narrow
from fastsquare import cond_add

def shifts(method):
    i,j,d=np.indices((32,32,16))
    j=j-16
    return {'flat':0*i,'all':j,'upper':j*(i>>4),'half':(j>>1)+(j>>1)*(i>>4),
            'mixed':j*(i>>4)+(j>>2)*((i>>3)&1),'curve':j*(i>>4)-(j>>2)*(d>>3)}[method]
def aligned(allowed,off):
    x=(off.ravel()%32).astype(np.uint64);m=allowed.astype(np.uint64)
    return ((m<<x)|(m>>(32-x))).astype(np.uint32)
def unpack(net):
    index,n=expand(net['binary_tree'])
    t=12-((12-index-shifts(net['method']))%32)
    assert t.min()>=-19 and t.max()<=7
    return t,n
def apply_offset(c,controls,targets,method):
    # controls[4:9] contains biased j. Convert to signed j-16.
    a=controls[4:9]
    c.x(a[-1])
    c.flip(targets)
    if method=='all':
        plus(c,a,targets)
    if method in ('upper','mixed','curve'):
        cond_add(c,controls[13],a,targets)
    if method=='half':
        src=a[1:]+[a[-1]]
        plus(c,src,targets)
        t=c.alloc()[0];c.cx(a[-1],t)
        cond_add(c,controls[13],a[1:]+[t],targets)
        c.cx(a[-1],t);c.free_([t])
    if method=='mixed':
        top=c.alloc(2)
        for t in top:c.cx(a[-1],t)
        cond_add(c,controls[12],a[2:]+top,targets)
        for t in top:c.cx(a[-1],t)
        c.free_(top)
    c.flip(targets)
    if method=='curve':
        top=c.alloc(2)
        for t in top:c.cx(a[-1],t)
        cond_add(c,controls[3],a[2:]+top,targets)
        for t in top:c.cx(a[-1],t)
        c.free_(top)
    c.x(a[-1])

def vector_for(net):
    def emit(c,controls,targets,fn,*args,**kw):
        assert len(targets)==5
        from fastlogic import vector_fast
        vector_fast(c,controls,targets,fn,root=net['binary_tree'])
        apply_offset(c,controls,targets,net['method'])
    return emit

def adapt(cap,net):
    old=narrow.vector_fast
    try:
        narrow.vector_fast=vector_for(net)
        return column_shift(cap)
    finally:narrow.vector_fast=old

def sweep():
    fn=kernel()
    out=[]
    for threshold in [1,3000000,10000000,15000000,20000000]:
        m,score=masks_for(threshold)
        for method in ('all','upper','mixed','curve','half'):
            tree=best(fn,aligned(m,shifts(method)))
            net=dict(binary_tree=tree,method=method)
            tab,n=unpack(net)
            margin=int(np.take_along_axis(score,tab[:,:,:,None]+22,axis=3).min())
            assert margin>=threshold
            fee=33/4*(.56*math.log2(2**64*33/(math.pi*margin))+5.3)+.25
            rows=[]
            for cap in [42,43,44,45,46]:
                from fastlogic import blank
                c=blank(cap,list(range(32,cap)),'FREE')
                vector_for(net)(c,list(range(14)),list(range(14,19)),lambda t,_:12-t)
                rows.append([cap,price(c)+price(c,c.rev(c.ops))])
            net.update(leaves=n,cell_floor=threshold,margin=margin,phase=fee,rows=rows)
            print(method,n,margin,round(fee,2),rows[1],rows[2],flush=True)
            out.append(net)
    save('candidates.json',out)

if __name__=='__main__':sweep()

