# SPDX-License-Identifier: Apache-2.0
"""Handle the root at infinity of c in the final quadratic level at 889 Q.
Adapts neon_leaf's hybrid c circuit and its R30 bit-plane simulator. The
input is the same level-7 interface, including seven earlier centre frames.
"""
from port33 import *
L=lib('leaf_local33',HERE/'neon_leaf/check.py','9a881f6bd68857c47c8f233e37f424efce898397b3aa28454b5151cf921b8a18')
B=L.B76
def zero(s,c,z):
    for i in c:s.x(i)
    p=c[0];book=[]
    for b in c[1:-1]:
        t=s.new();s.ccx(p,b,t);book.append((p,b,t));p=t
    s.ccx(p,c[-1],z)
    for a,b,w in reversed(book):s.pay(s.hmr([w]),[s.v[a]&s.v[b]])
    for i in c:s.x(i)
def marker(s,y):
    j=s.new();zero(s,y,j);return j
def close(s,y,j):
    zero(s,y,j);s.release([j])
def transform(s,r,c,b,Y0,Y1,outer,reverse,prior=None,drop_tag=''):
    Y=[Y0,Y1];x,y=c;start=s.T
    def map_3(flag):
        for row in [b,*Y]:s.cswap(flag,row[0],row[2])
    def map_2(flag):
        for row in Y:s.cswap(flag,row[1],row[2])
    def move_y():
        for row in Y:s.product(x,row[1],row[0])
        L.sim_sq12(s,x,False)
        for row in Y:s.product(x,row[2],row[0])
        L.sim_sq12(s,x,True)
    def pair():
        L.sim_outer2x2_154(s,b[1],b[2],Y0[0],Y1[0],Y0[1],Y1[1],Y0[2],Y1[2])
    def point():
        d=s.alloc(12);L.sim_add_reg(s,b[0],d)
        s.product(x,b[1],d)
        L.sim_sq12(s,x,False);s.product(x,b[2],d);L.sim_sq12(s,x,True)
        return d
    def form_d():
        # All values paid via linear and bilinear forms on live operands.
        x2=B.linear_cols(s.get(x),tuple(int(L.SQ[1<<i]) for i in range(12)))
        return [v^a^d for v,a,d in zip(s.get(b[0]),B.fields_mul(s.get(x),s.get(b[1])),
                                   B.fields_mul(x2,s.get(b[2])),strict=True)]
    def divide_x():
        # The zero value of inv0(y) is mapped to 1 only when y=0.
        v=L.sim_fresh64(s,y);zero(s,y,v[0])
        d=L.sim_mul_keep(s,v,x)
        return d,s.hmr(v)
    def pay_first(mask,v,z):
        # v = 1/effective slope. When z=1 the earlier inverse was 1.
        # Every changed term is an HMR-conditioned CZ with no paid T.
        f=s.v[z];vals=s.get(v)
        val=[q^(q&f) for q in vals];val[0]^=f
        s.pay(mask,val)
    def restore_x(z):
        s.cx(z,y[0]);d=L.sim_mul_keep(s,y,x);s.cx(z,y[0]);return d
    def centre(rev):
        sig=[s.alloc(12) for _ in Y]
        def self_part():
            for z,k in zip(sig,Y):L.sim_add_reg(s,k[2],z)
        def transfer():
            for z,k in zip(sig,Y):s.product(r,z,k[0])
        def suffix():
            for _,_,_,_,u,_,v in outer:L.sim_add_reg(s,u,sig[0]);L.sim_add_reg(s,v,sig[1])
        self_part()
        if rev:suffix()
        else:transfer()
        t=s.T;L.sim_centre_outer_frames(s,outer,[u[0] for u in Y],sig,rev)
        cost=s.T-t
        if rev:transfer()
        else:suffix()
        self_part()
        for u in reversed(sig):s.release(u)
        assert cost==1666
        return cost
    if not reverse:
        old_x,m_first=divide_x()
        z=marker(s,y);map_3(z);s.cswap(z,x,y)
        move_y();d=point()
        s.cswap(z,x,y);close(s,y,z)
        da,db=B.inv12_64(s,d)
        old_tau=[L.sim_mul_keep(s,d,row[0]) for row in Y]
        recip_d=s.hmr(d)
        pair()
        z=marker(s,y);s.cswap(z,x,y)
        dd=B.linear_cols(form_d(),B.tower(12)[0])
        s.pay(da,dd[:6]);s.pay(db,dd[6:])
        v=L.sim_fresh64(s,y);pay_first(m_first,v,z)
        s.cswap(z,x,y);close(s,y,z)
        heads=[L.sim_mul_keep(s,v,k) for row in Y for k in row[1:]]
        recip=s.hmr(v)
        z=marker(s,y);s.cswap(z,x,y)
        for row in Y:s.product(x,row[2],row[1])
        s.cswap(z,x,y);map_2(z);s.cswap(z,b[0],b[2])
        xi=restore_x(z);s.pay(old_x,s.get(x))
        close(s,y,z)
        outerT=centre(False)
        return dict(inner_T=s.T-start-outerT,outer_T=outerT,
                    debts=(xi,recip,heads,recip_d,old_tau))
    outerT=centre(True)
    xi,recip,heads,recip_d,old_tau=prior['debts']
    old_x,m_first=divide_x();s.pay(xi,s.get(x))
    z=marker(s,y);s.cswap(z,x,y);map_2(z);s.cswap(z,b[0],b[2])
    for row in Y:s.product(x,row[2],row[1])
    hs=[k for row in Y for k in row[1:]]
    measured=[L.sim_mul_keep(s,y,k) for k in hs]
    v=L.sim_fresh64(s,y);s.pay(recip,s.get(v));pay_first(m_first,v,z)
    for out,old,wire in zip(measured,heads,hs,strict=True):
        s.pay(old,s.get(wire));s.pay(out,B.fields_mul(s.get(wire),s.get(v)))
    inv_last=s.hmr(v)
    pair()
    d=point()
    s.cswap(z,x,y);close(s,y,z)
    saved=[L.sim_mul_keep(s,d,row[0]) for row in Y]
    for row,debt in zip(Y,old_tau,strict=True):s.pay(debt,s.get(row[0]))
    L.sim_qphase83(s,d,[(row[0],m) for row,m in zip(Y,saved,strict=True)],recip_d,drop_tag=drop_tag)
    pd=s.hmr(d)
    z=marker(s,y);s.cswap(z,x,y);s.pay(pd,form_d())
    move_y();s.cswap(z,x,y);map_3(z)
    rx=restore_x(z);s.pay(old_x,s.get(x))
    # Pay the exceptional x=c0 with z*c0. On this branch the numerator
    # of the ordinary quotient phase becomes 0 and the denominator c0.
    s.cswap(z,x,y)
    if drop_tag!='pole':
        for i,k in enumerate(y):rx[i]^=s.v[z]&s.v[k]
    L.sim_qphase83(s,y,[(x,rx)],inv_last)
    s.cswap(z,x,y);close(s,y,z)
    return dict(inner_T=s.T-start-outerT,outer_T=outerT)
# Only override the privately loaded module, never the source.
L.circuit_hybrid_scalar_c_L1=transform
def case(d,p):
    t=L.run_76_converter_reference(d,p)
    a,b,u,v=t['level_states'][7];r,q,c=t['frames'][7][2:5]
    assert c[0,c[1]==0].all() and b[2,c[1]==0].all()
    return (r[1],c,b,u,v,t['frames'][:7],t['hp'][7],t['tau_out'],t['hp'][:7])
def main():
    fast='--fast' in sys.argv
    groups={};status={};fault=False
    for name,i,x in chunks(fast):
        g=groups.setdefault(name,dict(loaded=0,passed=0,zero_slope=0,signed=0))
        errors,d,p,_,_=P.run_76_batch(x.T.astype(np.int32))
        ok=[r for r,z in enumerate(errors) if not z]
        g['loaded']+=len(x);g['passed']+=len(ok)
        if not ok:continue
        d=d[:,ok];p=p[:,ok];data=case(d,p);hits=np.flatnonzero(data[1][1]==0)
        g['zero_slope']+=len(hits)
        ledger=L.run_gate_batch_hybrid_c(*data)
        assert ledger['shots']==len(ok) and ledger['hmr_bit_lane_pairs']==ledger['shots']*ledger['total_hmr_bits']
        g['signed']+=ledger.pop('hmr_bit_lane_pairs');ledger.pop('shots')
        if not status:status=ledger
        assert status==ledger
        if len(hits) and not fault:
            r=int(hits[0]);sample=case(d[:,r:r+1],p[:,r:r+1])
            try:L.run_gate_batch_hybrid_c(*sample,drop_tag='pole')
            except AssertionError:fault=True
            assert fault
        if i%20480==0:print('VERIFIED',name,i,ledger,g,flush=True)
    assert status['peak_Q']==889
    if not fast:assert groups['weighted']['zero_slope']==28 and fault
    print('VERIFIED hybrid',status,groups,flush=True)
    write_result('pole',dict(groups=groups,ledger=status,negative=fault,
        displaced_T=2594,regular_hybrid_T=2242,guard_T=status['both_inner_T']-2242,
        delta_vs_76_T=status['both_inner_T']-2594),
        scope='Final hybrid cell and actual pending signs, assuming the same regular earlier quadratic pivots. No global width or saving.')
if __name__=='__main__':main()
