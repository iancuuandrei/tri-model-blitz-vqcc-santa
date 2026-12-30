# SPDX-License-Identifier: Apache-2.0
"""Isolated action on one pair in sample coordinates. The three shears
and their exceptional bit are externally supplied. Costing the source of
these values is separate, as is the cyclic correction."""
from common import *
from physical import first_block
from cyclic import transform,twiddles
from pivot import g,xorprod
from chart import pack,equal
def program(sim,w,c,back):
    X,Y,L,Z,R=w
    def mark():
        for i,j in zip(X,Y):sim.ccx(c,i,j)
    if back:mark()
    xorprod(sim,L if back else R,Y,X)
    xorprod(sim,Z,X,Y)
    xorprod(sim,R if back else L,Y,X)
    if not back:mark()
    sim.check_clean()
def run(z,flag,k,t):
    n=len(flag)
    a=np.vstack((flag,z[:t]))
    b=sh(z[t:2*t],1);c=sh(z[2*t:3*t],1);d=sh(z[3*t:4*t-1],2)
    x,y=transform(z[-2*k:-k],k),transform(z[-k:],k)
    val=twiddles(k,True)[:,t,None]
    a,b,c,d=[mul(transform(w,k),val) for w in (a,b,c,d)]
    assert np.all((mul(a,d)^mul(b,c))==1)
    f=(c==0)&(flag!=0)[None,:]
    Z=np.where(f,a,c)
    assert np.all(Z[:,flag>0])
    L=mul(a^1,I[Z]);R=mul(d^np.where(f,b,0)^1,I[Z])
    X=mul(a,x)^mul(b,y);Y=mul(c,x)^mul(d,y)
    assert not (Z[:,flag==0]|R[:,flag==0]|L[:,flag==0]).any()
    assert np.array_equal(X[:,flag==0],x[:,flag==0]) and np.array_equal(Y[:,flag==0],y[:,flag==0])
    regs=[list(range(12*i,12*(i+1))) for i in range(5)]
    ops=None
    for j in range(k):
        q=np.stack((x[j],y[j],L[j],Z[j],R[j]))
        bit=int.from_bytes(np.packbits(f[j],bitorder='little').tobytes(),'little')
        sim=g.ExactGateSim(pack(q)+[bit],n,0,877)
        before=sim.v.copy()
        program(sim,regs,60,False)
        equal(sim,regs[:2],np.stack((X[j],Y[j])))
        assert before[24:]==sim.v[24:]
        current=dict(sim.ops)
        if ops is not None:assert current==ops
        ops=current;phase=0
        for i in range(0,24,3):sim.z_ext(i,sim.one);phase^=sim.v[i]
        after=sim.ops.copy()
        program(sim,regs,60,True)
        assert sim.v==before and sim.phase==phase and dict(sim.ops-after)==current
        assert sim.next_mid==sim.hmr_checked_lanes==0 and sim.peak==877 and sim.t_count()==276
    return dict(rows=n,active=pop(flag>0),points=n*k,active_exceptional_points=pop(f),
       exception_rows=pop(f.any(axis=0)),T_each_point_each_direction=138,Q_one_point_supplied=877,
       Q_with_all_controls=840+37*k,ops_forward=ops,ops_return=ops,HMR_checks=0,
       phase_errors=0,value_errors=0,dirty_scratch=0,supplied_controls_sha=sha(np.vstack((L,Z,R,f)).T.astype('<u2')))
def main():
    src=source()
    table={};ref=rec3('physical')['VERIFIED']['cohorts']
    for name,x in [('designed',extras()),('historical',src[102400:]),('weighted',small(src[:102400]))]:
        z,_,flag,_,s=first_block(x)
        row=run(z,flag,9,4)
        assert row['active_exceptional_points']==s
        table[name]=row
        print('VERIFIED supplied point factors',name,row,flush=True)
        if '--fast' not in sys.argv:
            assert ref[name]['flag_sha']==sha(flag)
    if '--fast' in sys.argv:return
    done3('point',dict(source_hash=sha(src),weighted=102400,historical=14,cohorts=table,
        scope='Isolated one-point action. Repeated on all nine points of the opening. The factor and exception inputs come from a classical formula. The 877 count only applies with one supplied packet.'),
        dict(single_set_all_points_Q=1173,preparation_T=None,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
