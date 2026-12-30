# SPDX-License-Identifier: Apache-2.0
"""Controlled three adjacent advances over two different live layouts.
Compare six- and eight-word prefixes with the SAME incoming packet and
the SAME supplied control. Only the second program produces the output pair."""
from local4 import *
from live import live
from fusion import pivot,ag,mask,g,pack,equal,xorprod,cswap,cross,triangular_nonunit
from unit import triangle
from retree import immediate
def layout(m):
    words=[list(range(12*k,12*(k+1))) for k in range(71)]
    d,q,e=[words[0]]+words[1:2*m+1:2],words[2:2*m+1:2],words[2*m+1:]
    steps=[]
    for i in range(4):
        assert len(q)==m+i and len(d)==m+i+1 and len(e)==70-2*(m+i)
        steps.append((d,q,e))
        d,q,e=e[:2]+q,d,e[2:]
    return words,steps
def run(sim,steps,size,back):
    d,q,e=steps[0];control=ag.CONTROL
    tally=collections.Counter()
    def bill(name,fn,*args):
        t=sim.t_count()
        val=fn(*args);tally[name]+=sim.t_count()-t
        return val
    def initial():
        x,y=e[:2];U=e[2:size];M=steps[1][0]
        F=control;old_y=d[0]
        sim.x(old_y[0])
        old_x=bill('inverse1',ag.reciprocal,sim,x,F)
        bill('square1',ag.times_square,sim,old_x,y,old_y)
        def swap():
            cswap(sim,F,x,old_x);cswap(sim,F,y,old_y)
        def apply_first():
            diag,done=mask(sim,F,x)
            def unit():
                sim.x(F);sim.cx(F,diag[0]);sim.cx(F,old_x[0]);sim.x(F)
            unit()
            triangular_nonunit(sim,F,M[1:len(U)],diag,old_x,U,not back)
            unit();done()
        args=[('swap1',swap,()),('high1',ag.high_gate,(sim,F,d,q,x,y,True)),
              ('product1',apply_first,()),('carry1',cross,(sim,M[1:len(U)+2],[old_x,old_y],U)),
              ('division1',triangle,(sim,F,d[1:len(U)],U,not back))]
        for name,f,ar in (reversed(args) if back else args):bill(name,f,*ar)
        ms=sim.hmr(old_y,release=False)
        ag.times_square(sim,old_x,y,ms,True);sim.settle(ms)
        sim.x(old_y[0])
        bill('inverse1',ag.reciprocal,sim,x,F,old_x)
        sim.check_clean()
    def row(j):
        a,b,v=steps[j];p=steps[j+1][0]
        tail=v[2:size-2*j]
        args=[('pivot',pivot,(sim,control,v[0],v[1])),
          ('high',ag.high_gate,(sim,control,a,b,v[0],v[1],False)),
          ('product',ag.triangular_gate,(sim,control,p,tail,not back,True)),
          ('division',ag.triangular_gate,(sim,control,a,tail,back,False))]
        for name,f,ar in (reversed(args) if back else args):bill(name+str(j+1),f,*ar)
        sim.check_clean()
    for j in (range(2,-1,-1) if back else range(3)):
        if j==0 and len(q)==18:initial()
        else:row(j)
    sim.check_clean()
    return dict(tally)
def reference(m,z,mask0,steps,width):
    result=z.copy()
    d2,q2,e2=steps[3]
    indices=[s[0]//12 for s in [d2[0]]+[r for pair in zip(d2[1:],q2) for r in pair]+e2[:width-6]]
    for pos,s in pieces(z,4096):
        sel=np.flatnonzero(mask0[pos:pos+s.shape[1]])
        if not len(sel):continue
        d,q,e=ag.decode(s[:,sel],m);e=e[:width]
        for j in range(3):
            assert e[0].all()
            d,q,e=ag.forward(d,q,e,1)
        v=views(fixture(m)[sel+pos].T)
        eq(d[:8],v['a']);eq(q[:6],v['b'])
        if width==8:eq(e,v['Y'])
        result[np.ix_(sel+pos,indices)]=ag.encode(d,q,e).T
    return result
def test(m,width,n):
    control=fixture(m)[:n,0]
    z=live(m)[:n]
    words,steps=layout(m)
    flag=int.from_bytes(np.packbits(control,bitorder='little').tobytes(),'little')
    assert ag.CONTROL==852
    sim=g.ExactGateSim(pack(z.T)+[flag],n,36,853);before=sim.v.copy()
    target=reference(m,z,control,steps,width)
    ledger=run(sim,steps,width,False)
    equal(sim,words,target.T);assert sim.v[ag.CONTROL]==flag
    charge=sim.t_count();ops=sim.ops.copy();mids=sim.next_mid
    phase=ag.phase_probe(sim,853);after=sim.ops.copy()
    ret=run(sim,steps,width,True)
    assert ret==ledger and sim.t_count()==2*charge
    r=ag.measurement(sim,before,phase,ops,mids,n,charge,charge,after)
    assert sim.peak==889 and charge==sum(ledger.values())
    fees=sum(147+42*(m+1+j)+(66 if j+m==18 else 240) for j in range(3))
    endpoint=m+width//2
    tail=sum(immediate(i,endpoint) for i in range(m,min(m+3,endpoint-1)))
    assert charge==fees+tail,(charge,ledger,fees,tail)
    r.update(active=pop(control>0),inactive=pop(control==0),ledger=ledger,
       tail_T=tail,fixed_T=fees,input_sha=sha(z),output_sha=sha(target),control_sha=sha(control))
    print('VERIFIED',m,width,n,charge,fees,tail,r['sign_lane_pairs'],flush=True)
    return r
def main():
    fast='--fast' in sys.argv
    n=256 if fast else 103078
    t={m:{k:test(m,k,n) for k in (6,8)} for m in (18,28)}
    delta={m:s[8]['forward_T']-s[6]['forward_T'] for m,s in t.items()}
    cost=2*sum(delta.values())
    assert t[18][6]['forward_T']==5166
    print('VERIFIED diff',delta,cost,'PROJECTED',project4(cost),flush=True)
    if fast:return
    for m in t:
        assert t[m][6]['input_sha']==t[m][8]['input_sha']
        assert t[m][6]['control_sha']==t[m][8]['control_sha']
    done4('chain',dict(sites=t,extra_each=delta,extra_T_both=cost,
          HMR_all=sum(r['sign_lane_pairs'] for s in t.values() for r in s.values()),
          HMR_extended=sum(s[8]['sign_lane_pairs'] for s in t.values()),
          scope='Full local operations with one supplied 3-unit control. Compared to the schedule with the last pair parked.'),
          dict(T_both=cost,whole_B=project4(cost),margin=room4()-cost,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
