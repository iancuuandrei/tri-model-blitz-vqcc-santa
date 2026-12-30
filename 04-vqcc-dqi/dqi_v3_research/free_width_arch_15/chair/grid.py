# SPDX-License-Identifier: Apache-2.0
"""Keep the whole central fold in the Q basis. The four visits use the
same bilinear plans. The adjoint masks are applied once per coefficient,
with HMR paid by the two-term field product formula.
"""
from merged import *

@cache
def chunks(n,high,first,slots):
    # A full product is the Q quotient of Q times the same product.
    # An upper window is just a Q quotient of the unshifted product.
    length=n-1 if high else n+1
    shift=0 if high else 2
    best={n:(0,())}
    for lo in range(n-1,int(high)-1,-1):
        choices=[]
        for hi in range(lo+1,min(n,max(lo,first)+slots)+1):
            off,width,plan=nr.qtail_slice_plan(length,lo+shift,hi+shift)
            price,path=best[hi]
            choices.append((len(plan)+price,((lo,hi,off,width,tuple(plan)),)+path))
        best[lo]=min(choices,key=lambda a:(a[0],len(a[1]),-a[1][0][1]))
    return best[int(high)][1]

def pay_coordinate(s,digit,dst,index,high,ms):
    # Column j of multiplication by a+bX in basis 1,X,Q,XQ,...
    # X Q^i maps to X Q^i, and X*(X Q^i)=Q^(i+1)+(X+2048) Q^i.
    j=index-2*int(high)
    a,b=digit
    if j>=0:nr.payprod(s,a,dst[j],ms)
    nr.payprod(s,b,dst[j+1],ms)
    if index%2 and j>=0:
        assert j>=1
        nr.payprod(s,b,dst[j],ms)
        s.apply_linear(b,nr.linear_ops(2048))
        nr.payprod(s,b,dst[j-1],ms)
        s.apply_linear(b,nr.linear_ops(nr.I[2048]))
    s.settle(ms)

def grid_conv(s,m,tag,q_wire,V_prev,dst,nf,u,trans,*,slots=3):
    high=tag=='high';n=len(V_prev);L=n-1
    assert len(dst)==n+1-2*int(high)
    rn=max(0,16-m) if high else nr.r_cap(m-1)
    first=max(int(high),L-rn) if nf is not None else n
    for lo,hi,off,width,plan in chunks(n,high,first,slots):
        active=list(V_prev[lo:hi]);done=[]
        for i in range(max(first,lo),hi):
            if i==L:ctrl,close=nf,None
            else:ctrl,close=nr.and_bit(s,nf,u[L-1-i])
            if not trans:
                s.x(ctrl);reg,clear=nr.mask(s,ctrl,V_prev[i]);s.x(ctrl)
            else:
                reg=s.alloc(12);clear=None
            active[i-lo]=reg;done.append((i,ctrl,close,reg,clear))
        result=dst[off:off+width]
        for x,y,z in plan:
            a,ca=nr.hold(s,q_wire,x)
            if trans:
                b,cb=nr.hold(s,result,z)
                nr.ag.spread(s,a,b,active,y)
            else:
                b,cb=nr.hold(s,active,y)
                nr.ag.spread(s,a,b,result,z)
            cb();ca()
        for i,ctrl,close,reg,clear in reversed(done):
            s.x(ctrl)
            if trans:
                nr.cadd(s,ctrl,reg,V_prev[i])
                pay_coordinate(s,q_wire,dst,i,high,s.hmr(reg))
            else:clear()
            s.x(ctrl)
            if close is not None:close()

def grid_solver(s,w,reverse,*,slots=3,tail=nr.common_ext):
    fold=partial(middle,fuse=True,grid=True,conv=partial(grid_conv,slots=slots))
    return compact(s,w,reverse,fold=fold,fuse=True,tail=tail)

def main():
    check7()
    q='--fast' in sys.argv
    res=study(grid_solver,q,65)
    a=res['reference_gates']
    if q:return
    b=read(ROOT15/'receipts'/'merged.json')['VERIFIED']['reference_gates']
    for k in ('input_sha','output_sha','peak_Q','rows'):assert a[k]==b[k],k
    drop=0
    for k in ('forward','return'):
        p=b[k+'_ledger'];t=a[k+'_ledger']
        x=p['fold']-t['fold']
        assert b[k+'_T']-a[k+'_T']==x>0
        drop+=x
    res['removed_T']=drop
    finish15('grid',res)
if __name__=='__main__':main()
