# SPDX-License-Identifier: Apache-2.0
"""Physical in-place decoder of the first nine nonlinear chart coefficients.
Input order m=18, t=5, s=0 is supplied as a single active bit. All the
other rows are passed through as the identity. No promises on disabled data."""
from base import *
from unit import mask,scale,couple,triangle,schedule
from chart import pack,equal
from pivot import inv_into,g
from exchange import encode,group_head,unpack
def conditional_reciprocals(sim,c,x):
    # Recompute the raw reciprocal during HMR erasure to fit both sanitized
    # scale words and their targets. The argument x may vanish off branch.
    iv,erase=inv_into(sim,x)
    yi=sim.alloc(12)
    for a,b in zip(iv,yi):sim.ccx(c,a,b)
    erase()
    y,clear=mask(sim,c,x)
    def toggle():
        sim.x(c)
        for t in (y,yi):sim.cx(c,t[0])
        sim.x(c)
    toggle()
    def finish():
        toggle();clear()
        iv,erase=inv_into(sim,x)
        mids=sim.hmr(yi)
        for mid,a in zip(mids,iv):sim.pay_cz(mid,c,a)
        sim.settle(mids)
        erase()
    return y,yi,finish
def triangular_nonunit(sim,c,coeff,r,ri,dst,back):
    # dst *= r + coeff_1*z + ... when back, otherwise dst /= that series.
    # Off the selected branch the sanitized diagonal is 1 and cross terms vanish.
    n=len(dst)
    if n==1:
        scale(sim,r,ri,dst[0],not back);return
    _,i=schedule(n)
    low,high=dst[:i],dst[i:]
    triangular_nonunit(sim,c,coeff,r,ri,high if back else low,back)
    couple(sim,c,coeff,low,high)
    triangular_nonunit(sim,c,coeff,r,ri,low if back else high,back)
def run(sim,c,P,X,Y,back=False):
    # P initially holds U[1:5], X and Y are the two halves of E[:10].
    # Output P=A[1:5], Y=A[5:10]. X and all remaining chart data survive.
    ledger={}
    start=sim.t_count()
    r,ri,done=conditional_reciprocals(sim,c,X[0])
    def low():
        def head():
            for src,dst in zip(X[1:],P):
                for i,j in zip(src,dst):sim.ccx(c,i,j)
        if not back:head()
        triangular_nonunit(sim,c,X[1:],r,ri,P,back)
        if back:head()
    def high():
        if not back:triangle(sim,c,P,X+Y,False,5)
        triangular_nonunit(sim,c,X[1:],r,ri,Y,back)
        if back:triangle(sim,c,P,X+Y,True,5)
    for label,fun in ([('high',high),('low',low)] if back else [('low',low),('high',high)]):
        a=sim.t_count();fun();ledger[label]=sim.t_count()-a
    done();sim.check_clean()
    ledger['scales']=sim.t_count()-start-sum(ledger.values())
    return ledger
def inputs(src):
    z=np.empty((14,len(src)),np.uint16)
    out=np.empty_like(z)
    flag=np.zeros(len(src),np.uint16);why=collections.Counter()
    for pos,s in pieces(src,4096):
        for ids,_,d,_,q,e in packets(s):
            m=len(q);J=pos+ids
            # Dummy data in disabled ports are real occupied words. The circuit
            # is required to preserve them, whether or not E0 is zero.
            z[:,J]=np.vstack((e[10:14],e[:10]))
            out[:,J]=z[:,J]
            if m!=18:
                why['different_cut']+=len(ids);continue
            state,levels=group_head(d,q,e[:10])
            live=(levels==23)&(e[0]!=0)
            why['delay']+=pop(e[0]==0);why['short']+=pop((levels<23)&(e[0]!=0))
            if not live.any():continue
            ix=J[live]
            A,_,_=unpack(state[:,live],23)
            wire=encode(d[:,live],q[:,live],e[:10,live],A,0,5)
            z[:4,ix]=wire[4:8];flag[ix]=1
            out[:4,ix]=A[1:5];out[9:,ix]=A[5:10]
    return z,out,flag,dict(why)
def circuit(z,out,flag):
    n=len(flag)
    assert np.all(z[4,flag>0])
    c=12*14
    bit=int.from_bytes(np.packbits(flag,bitorder='little').tobytes(),'little')
    sim=g.ExactGateSim(pack(z)+[bit],n,48,841)
    regs=[list(range(12*i,12*(i+1))) for i in range(14)]
    args=(sim,c,regs[:4],regs[4:9],regs[9:])
    prev=sim.v.copy()
    f=run(*args);equal(sim,regs,out);assert sim.v[c]==bit
    ops=sim.ops.copy();mids=sim.next_mid
    phase=0
    for i in range(2,c+1,3):phase^=sim.v[i];sim.z_ext(i,sim.one)
    after=sim.ops.copy()
    b=run(*args,True)
    assert sim.v==prev and sim.phase==phase and f==b
    assert sim.peak<=889 and sim.next_mid==2*mids and n*sim.next_mid==sim.hmr_checked_lanes
    assert sum(f.values())*2==sim.t_count()
    return dict(rows=n,active=pop(flag>0),enabled_zero_pivot=0,disabled=pop(flag==0),
          disabled_nonzero_lead=pop((flag==0)&(z[4]!=0)),ledger=f,peak_Q=sim.peak,
          forward_T=sum(f.values()),return_T=sum(b.values()),ops_forward=dict(ops),ops_return=dict(sim.ops-after),
          HMR_both=sim.next_mid,HMR_all=sim.hmr_checked_lanes,
          input_sha=fingerprint(z),output_sha=fingerprint(out),flag_sha=sha(flag),
          value_errors=0,phase_errors=0,dirty_scratch=0)
def main():
    src=source()
    table={}
    for name,x in [('designed',extras()),('historical',src[102400:]),('weighted',small(src[:102400]))]:
        z,o,sel,reason=inputs(x)
        row=circuit(z,o,sel);row['bypass']=reason
        assert sum(reason.values())==row['disabled']
        table[name]=row
        print('VERIFIED physical opening',name,row,flush=True)
    if '--fast' in sys.argv:return
    write('opening',dict(scope='Physical decoder only for m18, t5, s0. One branch bit supplied, untouched. Assigned branch bypasses all other cases. 840 data wires included.',
        source_hash=sha(src),weighted=102400,historical=14,cohorts=table,
        HMR_checks=sum(v['HMR_all'] for v in table.values())),
        dict(encoding_T=None,controls_T=None,other_blocks_T=None,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
