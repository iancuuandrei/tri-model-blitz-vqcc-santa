# SPDX-License-Identifier: Apache-2.0
"""Consume a pair of H=e(1+z²qe)/d and update the second pair."""
from local5 import *
from xwalk import forward,inv_series
from astra_pivot import check as pa
from pivot import xorprod,payprod,g
from chart import pack,equal,axpy,hold,vdm,powrow
from mask3 import make,clear
from nine import wire_layout
C=852
def consume(s,d,q,x,y,packet,back,targets,extension=None):
    # Given the two normalized errors x,y, L=1/(d0² x), M=a0² y.
    # Off: x is parked in u and y in t during interpolation.
    def erase(reg,l,r,square=False):
        ms=s.hmr(reg,release=False)
        if square:ag.times_square(s,l,r,ms,True)
        else:payprod(s,l,r,ms)
        s.settle(ms)
    def slope(h):
        w=s.alloc(12)
        xorprod(s,d[1],u,w);xorprod(s,h,y,w)
        ag.times_square(s,w,x,targets[0]);ag.times_square(s,w,y,targets[1])
        ms=s.hmr(w);payprod(s,d[1],u,ms);payprod(s,h,y,ms);s.settle(ms)
    def x_to_a():
        h=make(s,x)
        if extension is not None:extension(s,d,q,u,h)
        slope(h)
        pa.on_bypass(s,x,u)
        w=s.alloc(12);xorprod(s,x,d[0],w)
        erase(x,u,w)
        xorprod(s,u,h,x)
        ag.erase_product(s,d[0],x,h)
        return w
    def a_to_x():
        h=s.alloc(12);xorprod(s,x,d[0],h)
        erase(x,u,h)
        xorprod(s,t,u,x)
        ag.erase_product(s,d[0],x,t)
        pa.on_bypass(s,x,u)
        slope(h)
        if extension is not None:extension(s,d,q,u,h)
        clear(s,x,h)
    def y_to_m():
        w=s.alloc(12)
        ag.times_square(s,x,y,w)
        pa.on_bypass(s,y,t)
        erase(y,t,w,True)
        s.swap(y,w);s.release(w)
    def m_to_y():
        w=s.alloc(12)
        ag.times_square(s,t,y,w)
        erase(y,x,w,True)
        s.swap(y,w);s.release(w)
        pa.on_bypass(s,y,t)
    if not back:
        u=packet;t=x_to_a();y_to_m()
    else:
        t=packet;u=make(s,d[0])
        pa.on_bypass(s,x,u);pa.on_bypass(s,y,t)
    L=s.alloc(12);xorprod(s,u,x,L)
    n=len(q);rows=vdm(n+1)
    def high():
        for k in range(1,n+1):
            axpy(s,y,L,k)
            h,close=hold(s,d[1:],powrow(k,n))
            ag.spread(s,L,h,q,rows[k][1:])
            close();axpy(s,y,L,k)
    def finish():ag.spread(s,L,d[1],[y]+q,rows[0])
    if not back:high()
    else:finish()
    # x=d0 L can be measured. Use its wires to change M to d0 M.
    erase(x,d[0],L)
    xorprod(s,u if back else d[0],y,x)
    erase(y,d[0] if back else u,x)
    s.swap(x,y)
    xorprod(s,d[0],L,x)
    if not back:finish()
    else:high()
    ag.erase_product(s,u,x,L)
    if not back:
        pa.on_bypass(s,y,t);pa.on_bypass(s,x,u)
        clear(s,d[0],u)
        return t
    m_to_y();a_to_x()
    return u
def inputs(m,n):
    before=live(18)[:n].copy();target=before.copy()
    tag=np.zeros(n,np.uint16);inv_in=tag.copy();inv_out=tag.copy()
    words,steps=wire_layout()
    def indices(m,width):
        d,q,e=steps[m]
        return [v[0]//12 for v in d+q+e[:width]]
    for pos,v in batches5():
        if pos>=n:break
        sub=np.flatnonzero(v['level'][:n-pos]>=m+1)
        if not len(sub):continue
        w=subset(v,sub);idx=pos+sub
        d,q,_,y=site(w,m)
        x=ag.solve(y,d,4)
        a,b=forward(d,q,x,1)
        aa,bb,yy=ag.forward(d,q,y,1);eq(a,aa);eq(b,bb)
        nxt=ag.solve(yy,a,2);eq(nxt,x[2:4]^inv_series(prod(d,a),4)[2:4])
        eq(a,prod(w['f'][m-18],d)^sh(q,2))
        # Replace the two parked X entries by H. The next pair is
        # unchanged since H_new and X_new coincide modulo z².
        x[2:]^=mul(sq(x[0]),prod(d[:2],q[:2])[:2])
        hn=ag.solve(y^sh(prod(q[:2],sq(y[:1])),2),d,4)
        eq(hn,x)
        v0=mul(d[1],I[d[0]])^mul(x[1],I[x[0]])
        eq(nxt,x[2:4]^mul(sq(v0),x[:2]))
        tag[idx]=1;inv_in[idx]=I[d[0]];inv_out[idx]=I[a[0]]
        before[np.ix_(idx,indices(m,4))]=np.vstack((d,q,x)).T
        target[np.ix_(idx,indices(m+1,2))]=np.vstack((a,b,nxt)).T
    return before,target,tag,inv_in,inv_out
def test(m,n):
    before,goal,flag,i,j=inputs(m,n)
    f=int.from_bytes(np.packbits(flag,bitorder='little').tobytes(),'little')
    words,st=wire_layout();d,q,e=st[m]
    s=g.ExactGateSim(pack(before.T)+[f],n,36,853);original=s.v.copy()
    u=make(s,d[0]);equal(s,[u],i[None,:])
    start=s.t_count()
    t=consume(s,d,q,e[0],e[1],u,False,e[2:4])
    fw=s.t_count()-start
    equal(s,words,goal.T);equal(s,[t],j[None,:]);assert s.v[C]==f
    ops=s.ops.copy();mid=s.next_mid;phase=ag.phase_probe(s,853);after=s.ops.copy()
    s0=s.t_count();u=consume(s,d,q,e[0],e[1],t,True,e[2:4]);rev=s.t_count()-s0
    equal(s,[u],i[None,:]);clear(s,d[0],u)
    r=ag.measurement(s,original,phase,ops,mid,n,fw+69,rev+39,after)
    r.update(active=pop(flag>0),inact=pop(flag==0),input_sha=sha(before),output_sha=sha(goal),
        setup=69,release=39,internal_forward=fw,internal_return=rev,
        row_base=42*(m+1),extra_fwd=fw-42*(m+1),extra_rev=rev-42*(m+1))
    print('VERIFIED',m,n,r['active'],fw,rev,r['extra_fwd'],r['extra_rev'],s.peak,r['sign_lane_pairs'],flush=True)
    return r
def main():
    fast='--fast' in sys.argv
    tab={m:test(m,1024 if fast else 103078) for m in ((25,) if fast else (25,27,29,31,33))}
    if fast:return
    delta=0
    for m,r in tab.items():
        assert r['active']==rec5('route')['VERIFIED']['counts']['all'][str(m+1)]
        assert r['peak_Q']<=889
        r0=rec5('xpair')['VERIFIED']['sites'][str(m)]
        assert r0['output_sha']==r['output_sha'] and r0['active']==r['active']
        assert r['internal_forward']==r['internal_return']==42*(m+1)+576
        ref=rec4('compact')['VERIFIED']['segments'][str(m)]
        before=sum(ref[k][str(m)] for k in ('leaf_forward','leaf_return'))
        delta+=r['internal_forward']+r['internal_return']-before
        r['prior_E_roundtrip_T']=before
    print('VERIFIED local change in tariff only',delta,flush=True)
    done5('hpair',dict(sites=tab,scope='Local pivot in H includes update of the next pair. The initial formation of H and longer updates are not included.',
            all_signs=sum(r['sign_lane_pairs'] for r in tab.values()),local_price_difference_T=delta),
          dict(full_T=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
