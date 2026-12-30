# SPDX-License-Identifier: Apache-2.0
"""Push the branch mask one level down the norm tower. Update a supplied
reciprocal by an XOR increment, without erasing and reallocating its target."""
from local4 import *
from pivot import g,xorprod,inv_into,add
from pivot_scale import norm_on,norm_off,conjugate
from chart import pack,equal
from live import live
from astra_pivot import check as pa
oldmake,oldclear=pa.rcpt,pa.unrcpt
def partial(s,x,c):
    n=norm_on(s,x,12)
    b=norm_on(s,n,6)
    r,drop=inv_into(s,b)
    t=s.alloc(3)
    for a,h in zip(r,t):s.ccx(c,a,h)
    w=conjugate(s,n,t)
    def finish(keep):
        if not keep:conjugate(s,n,t,w)
        ms=s.hmr(t)
        for a,k in zip(r,ms):s.pay_cz(k,c,a)
        s.settle(ms)
        drop();norm_off(s,n,b);norm_off(s,x,n)
    return w,finish
def make(s,x,masked=True):
    if not masked:return oldmake(s,x,False)
    t=s.t_count()
    w,finish=partial(s,x,852);finish(True)
    y=conjugate(s,x,w);norm_off(s,y,w)
    assert s.t_count()-t==69
    return y
def clear(s,x,v,masked=True):
    if not masked:return oldclear(s,x,v,False)
    t=s.t_count()
    b=g.quad_basis(12);s.apply_linear(v,b['to_ops']);ms=s.hmr(v)
    w,finish=partial(s,x,852)
    s.apply_linear(x,b['to_ops']);a,h=x[:6],x[6:]
    add(s,h,a)
    pa.payprod(s,a,w,ms[:6]);pa.payprod(s,h,w,ms[6:])
    add(s,h,a);s.apply_linear(x,b['from_ops']);s.settle(ms)
    finish(False)
    assert s.t_count()-t==39
def flip(s,x,v,first,second):
    t=s.t_count();s.cx(first,second)
    w,finish=partial(s,x,second)
    b=g.quad_basis(12)
    for reg in (x,v):s.apply_linear(reg,b['to_ops'])
    a,h=x[:6],x[6:];add(s,h,a)
    xorprod(s,a,w,v[:6]);xorprod(s,h,w,v[6:])
    add(s,h,a)
    for reg in (x,v):s.apply_linear(reg,b['from_ops'])
    finish(False);s.cx(first,second)
    assert s.t_count()-t==69
def test(x,c,d):
    N=len(x)
    X=list(range(12));V=list(range(852,864))
    def bit(m):return int.from_bytes(np.packbits(m,bitorder='little').tobytes(),'little')
    # 71 occupied words plus 2 controls and the incoming live packet.
    # Other data are excluded from all indices used by the operations.
    orig=np.where(c,I[x],0).astype(np.uint16)
    expected=np.where(d,I[x],0).astype(np.uint16)
    payload=pack(x[None,:])+[0]*840
    s=g.ExactGateSim(payload+pack(orig[None,:])+[bit(c),bit(d)],N,23,866)
    before=s.v.copy()
    flip(s,X,V,864,865);s.check_clean()
    equal(s,[X,V],np.stack((x,expected)))
    assert s.v[864:866]==before[864:866]
    ops=s.ops.copy();m=s.next_mid;phase=ag.phase_probe(s,866);after=s.ops.copy()
    flip(s,X,V,865,864)
    hits=ag.measurement(s,before,phase,ops,m,N,69,69,after)
    # Worst case for building or dropping a new masked packet, with
    # another 12-bit reciprocal already parked. 24 clean wires available.
    s=g.ExactGateSim(payload+[bit(c)]+[0]*12,N,24,865)
    before=s.v.copy();v=make(s,X)
    equal(s,[X,v],np.stack((x,orig)))
    ops=s.ops.copy();m=s.next_mid;phase=ag.phase_probe(s,865);after=s.ops.copy()
    clear(s,X,v)
    life=ag.measurement(s,before,phase,ops,m,N,69,39,after)
    return dict(remask=hits,make_clear=life,flagged=pop(c!=d),x_sha=sha(x),out_sha=sha(expected))
def main():
    x=np.tile(np.arange(4096,dtype=np.uint16),4)
    c=np.repeat(np.array([0,0,1,1],np.uint16),4096)
    d=np.repeat(np.array([0,1,0,1],np.uint16),4096)
    tab={'truth_table':test(x,c,d)}
    for m in (18,28):
        x=live(m)[:,0]
        c=fixture(m)[:,0];d=fixture(46-m)[:,0]
        tab[str(m)]=test(x,c,d)
    n=sum(v[k]['sign_lane_pairs'] for v in tab.values() for k in ('remask','make_clear'))
    print('VERIFIED',n,tab['truth_table']['remask']['peak_Q'],tab['truth_table']['make_clear']['peak_Q'])
    screen=[]
    for joins in (0,1,8,15,16):
        t=88904-192+138*joins
        screen.append(dict(transitions=joins,T=t,projected_B=whole3(t),margin_300_T=budget3()-t))
    done4('mask3',dict(cases=tab,all_signs=n,scope='Independent c,d supplied, zero-inverse extended by zero. Two site tests exercise sample controls, not a physical router.'),
        dict(screen=screen,build=False,net_saving=None,new_score=None))
if __name__=='__main__':main()
