# SPDX-License-Identifier: Apache-2.0
"""Time the scalar injection inside the already priced numerator.
The high component of an otherwise parked pair acquires the prebias.
Two local tests, not a composition of the whole new streaming protocol."""
from local4 import *
from chain import layout
from pivot import xorprod,payprod,g
from chart import pack,equal,cross
from unit import mask
from opening import triangular_nonunit
from live import live
def inject(sim,row,diag,inv,U,slot):
    # inv=c/a0, diag=c*a0; c is supplied. The remaining 12 wires are clean.
    # N0 = a0 U0 + (a1/a0)^2 + a2/a0 .
    def terms(dest,op):
        sq=ag.square_ops()
        for w in (inv,row[1]):sim.apply_linear(w,sq)
        op(sim,inv,row[1],dest)
        for w in (inv,row[1]):sim.apply_linear(w,sq[::-1])
        op(sim,inv,row[2],dest)
        op(sim,diag,U[0],dest)
    start=sim.t_count()
    n=sim.alloc(12)
    terms(n,xorprod)
    xorprod(sim,n,U[-1],slot)
    ms=sim.hmr(n)
    terms(ms,payprod);sim.settle(ms)
    assert sim.t_count()-start==168
def op(sim,row,U,slot,back):
    F=ag.CONTROL
    inv=ag.reciprocal(sim,row[0],F)
    def carry():
        y=sim.alloc(12)
        ag.times_square(sim,inv,row[1],y)
        cross(sim,row[1:len(U)+2],[inv,y],U)
        ms=sim.hmr(y);ag.times_square(sim,inv,row[1],ms,True);sim.settle(ms)
    def unit():
        sim.x(F);sim.cx(F,diag[0]);sim.cx(F,inv[0]);sim.x(F)
    if back:carry()
    diag,done=mask(sim,F,row[0])
    if not back:inject(sim,row,diag,inv,U,slot)
    unit()
    triangular_nonunit(sim,F,row[1:len(U)],diag,inv,U,not back)
    unit()
    if back:inject(sim,row,diag,inv,U,slot)
    done()
    if not back:carry()
    ag.reciprocal(sim,row[0],F,inv);sim.check_clean()
def packets_for(m,i,n):
    # At i=1 T is the raw pair. At i=2 the parked input is W tilted
    # according to split.py. Neither fresh result is supplied to the gate.
    bank=live(m)[:n].copy();target=bank.copy()
    control=fixture(m)[:n,0]
    width=6-2*i
    for pos,z in pieces(live(m)[:n],4096):
        js=np.flatnonzero(control[pos:pos+z.shape[1]])
        if not len(js):continue
        ix=pos+js
        d,q,e=ag.decode(z[:,js],m)
        if i==2:
            old=e[5].copy()
            d,q,e=ag.forward(d,q,e,1)
            g0=fixture(m)[ix,30]
            e[5]^=mul(old,I[g0])
        a,b,p=ag.forward(d,q,e,1)
        raw=np.vstack((ag.encode(a,b,e[2:2+width]),e[2+width:]))
        num=prod(a,e[:2+width])[2:2+width]
        eq(num,prod(d,p[:width])[:width])
        out=np.vstack((ag.encode(a,b,num),e[2+width:]))
        out[2*(m+i)+1+width+1]^=mul(e[1+width],num[0])
        # Moving the correction across the diagonal gives the new offset
        # of the active pair in split.py, including the second-stage case.
        f0=fixture(m)[ix,30+2*(i-1)]
        if i==1:
            gain=mul(mul(a[0],I[d[0]]),mul(e[1+width],num[0]))
        else:
            gain=mul(fixture(m)[ix,30],mul(e[1+width],num[0]))
        eq(gain,mul(I[f0],e[1+width]))
        bank[ix]=raw.T;target[ix]=out.T
    return bank,target,control,width
def test(m,i,n):
    bank,target,control,width=packets_for(m,i,n)
    sel=int.from_bytes(np.packbits(control,bitorder='little').tobytes(),'little')
    words,steps=layout(m+i);a,b,e=steps[0]
    sim=g.ExactGateSim(pack(bank.T)+[sel],n,36,853);before=sim.v.copy()
    op(sim,a,e[:width],e[width+1],False)
    equal(sim,words,target.T);assert sim.v[ag.CONTROL]==sel
    t=sim.t_count();mid=sim.next_mid;ops=sim.ops.copy()
    phase=ag.phase_probe(sim,853);after=sim.ops.copy()
    op(sim,a,e[:width],e[width+1],True)
    result=ag.measurement(sim,before,phase,ops,mid,n,t,t,after)
    assert sim.peak==889
    base=126+42*width+54*ag.crossings(width)+42*(width+2)
    assert t==base+168,(m,t,base)
    result.update(base_T=base,injection_T=t-base,active=pop(control>0),input_sha=sha(bank),output_sha=sha(target))
    print('VERIFIED',m,i,n,t,base,result['sign_lane_pairs'],flush=True)
    return result
def main():
    fast='--fast' in sys.argv
    tab={str(m)+'_'+str(i):test(m,i,512 if fast else 103078) for m in (18,28) for i in (1,2)}
    if fast:return
    charge=sum(2*r['injection_T'] for r in tab.values())
    assert charge==1344
    estimate=[]
    for s in rec4('split')['PROJECTED']['screen']:
        cost=s['T_both']-8*42+charge
        estimate.append(dict(T_both=cost,score_B=project4(cost),margin=room4()-cost,inverse_T=s['inverse_T']))
    done4('hot',dict(sites=tab,all_signs=sum(r['sign_lane_pairs'] for r in tab.values()),
        incremental_T=charge,scope='Four post-high-row numerators including a reversible prebias with scratch release. Supplied c and incoming rows. No shifted low-word transport.'),
        dict(screen=estimate,caveat='Only replaces 8 scalar injection rates. Includes no credit for simultaneous accesses. The m=18 first pivot uses another inversion schedule in the original model.',
          full_Q=None,HMR_complete=None,net_saving=None,build=False))
if __name__=='__main__':main()
