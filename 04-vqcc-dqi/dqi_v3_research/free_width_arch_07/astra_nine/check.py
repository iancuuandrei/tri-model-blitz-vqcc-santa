# SPDX-License-Identifier: Apache-2.0
r"""Contiguous controlled H prefix 0 -> 9 on the raw 70 moments.
Run from this directory with python -I -B ..\guard.py check.py.
Extends free_width_arch_06/astra_seven using the same measurement model.
"""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import seven as j
from pivot import add, xorprod, payprod
from rows35 import wire_layout, make, clear, pa, pack, equal, row, row2
from prefix import start
from chart import axpy, hold, powrow, vdm
from hwalk import encodeH
ag, np = j.ag, j.np
HERE = Path(__file__).resolve().parent
C = 852

def erase(s, z, left, right, squared=False):
    signs = s.hmr(z, release=False)
    if squared:
        ag.times_square(s, left, right, signs, True)
    else:
        payprod(s, left, right, signs)
    s.settle(signs)

def high(s,d,q,L,M,A=None):
    """Update q into a[2:] and optionally add L*d1 to A."""
    m=len(q)
    if m==1:
        assert A is None
        xorprod(s,M,d[1],q[0])
        return
    tab=vdm(m+1)
    for k in range(1,m+1):
        axpy(s,M,L,k)
        rhs,done=hold(s,d[1:],powrow(k,m))
        ag.spread(s,L,rhs,q,tab[k][1:])
        done()
        axpy(s,M,L,k)
    if A is None:
        ag.spread(s,L,d[1],q,tab[0][1:])
    else:
        ag.spread(s,L,d[1],[A]+q,tab[0])

def middle(s,d,q,L,M):
    """q0,q1 += M*(d1,d2)+L*(d2,d3), three products."""
    add(s,d[2],d[1])
    xorprod(s,M,d[1],q[0])
    add(s,d[2],d[1])
    add(s,d[2],d[3])
    xorprod(s,L,d[3],q[1])
    add(s,d[2],d[3])
    add(s,M,L)
    ag.spread(s,L,d[2],q[:2],[1,1])
    add(s,M,L)

def send(s,H,L,M,r,k):
    ag.times_square(s,r,L,H[2*k])
    ag.times_square(s,r,M,H[2*k+1])

def inject(s,d,q,H,t,A,L,M,k,held):
    """One clean word R for e_k. A is either a1 or a retained e1.
    The extra t²a_k term is read only after the indicated high word exists.
    At m=2 the earlier injection of e2 has changed H4,H5. Its coefficient
    in e6 is now q0+Md1+Ld2 = a2, so the former q0 is unnecessary.
    """
    m=len(q)
    tick=s.t_count()
    if k==1 and held:
        send(s,H,L,M,A,k)
        assert s.t_count()-tick==84
        return
    R=s.alloc(12)
    ops=ag.square_ops()
    # With m=1, q0=1 is implicit. e1² or e2² needs only linear squaring
    # after forming e1 or e2. With m=2,4 borrow sqrt(Hk) for a coupling.
    unit=m==1 and k in (4,6)
    loan=(m,k)==(2,6) or (m,k)==(4,4) and not held
    def small(dst,signs=False):
        ag.times_square(s,t,A if k==4 else q[0],dst,signs)
        if k==6:
            (payprod if signs else xorprod)(s,d[0],H[2],dst)
    def pure(dst,signs=False):
        if k<=m+1:
            ag.times_square(s,t,A if k==1 else q[k-2],dst,signs)
        for i in range(int(loan),min(m,k-2)+1):
            (payprod if signs else xorprod)(s,d[i],H[k-i],dst)
        if held and k in (4,5):
            ag.times_square(s,A,q[k-4],dst,signs)
    def diagonal(dst,signs=False):
        add(s,q[0],d[0])
        (payprod if signs else xorprod)(s,d[0],H[k],dst)
        add(s,q[0],d[0])
    if unit:
        small(R)
        s.apply_linear(R,ops)
    if loan:
        diagonal(R)
        s.apply_linear(H[k],ops[::-1])
        small(H[k])
        ag.times_square(s,H[k],q[0],R)
    pure(R)
    send(s,H,L,M,R,k)
    debt=s.hmr(R)
    pure(debt,True)
    if loan:
        # (d0+q0)Hk + q0(sqrt(Hk)+e_j)^2; pay in both bases.
        ag.times_square(s,H[k],q[0],debt,True)
        small(H[k])
        s.apply_linear(H[k],ops)
        diagonal(debt,True)
    if unit:
        factors=[t,A] if k==4 else [t,q[0],d[0],H[2]]
        for x in factors:s.apply_linear(x,ops)
        small(debt,True)
        for x in factors:s.apply_linear(x,ops[::-1])
    s.settle(debt)
    # Sum actual products at this injection, counting the two arms once.
    extra=int(held and k in (4,5))
    if loan:extra=1+2*(1+(k==6))
    if unit:extra=1+(k==6)
    bare=int(k<=m+1)+min(m+1,k-1)
    assert s.t_count()-tick==42*(2+bare+extra)

def step(s,d,q,H,packet,back):
    """Only five pivot words, two occupied upon entry. No reference inputs."""
    m=len(q)
    assert 1<=m<=6
    held=m in (2,3) or back and m==4
    x,y=H[:2]
    if not back:
        u=packet
        pa.on_bypass(s,x,u)
        t=s.alloc(12)
        xorprod(s,d[0],x,t)
        erase(s,x,u,t)
        s.swap(x,t)
        s.release(t)
        a=pa.rcpt(s,x,False)
        s.swap(x,a)
        t=a
        w=s.alloc(12)
        ag.times_square(s,x,y,w)
        pa.on_bypass(s,y,t)
        erase(s,y,t,w,True)
        s.swap(y,w)
        s.release(w)
    else:
        t=packet
        u=make(s,d[0])
        if held:pa.on_bypass(s,x,y)
        pa.on_bypass(s,x,t)
    L=s.alloc(12)
    xorprod(s,u,x,L)
    erase(s,x,d[0],L)
    if back:
        xorprod(s,L,d[1],y)
        xorprod(s,u,y,x)
        xorprod(s,L,d[1],y)
        s.swap(x,y)
        ag.erase_product(s,L,t,u)
        if held:
            # E is e1 on the active lanes, the x payload on bypass.
            E=s.alloc(12)
            pa.on_bypass(s,x,E)
            ag.times_square(s,t,x,E)
            debt=s.hmr(x,release=False)
            payprod(s,d[0],y,debt)
            payprod(s,L,d[1],debt)
            s.settle(debt)
            s.swap(x,E)
            s.release(E)
    elif held:
        pa.on_bypass(s,x,u)
        erase(s,u,t,L)
        xorprod(s,d[0],y,u)
        xorprod(s,L,d[1],u)
        ag.times_square(s,t,u,x)
        debt=s.hmr(u)
        payprod(s,d[0],y,debt)
        payprod(s,L,d[1],debt)
        s.settle(debt)
    elif m in (1,4):
        # u=tL can absorb a1, since L*(d1+t) already contains u.
        xorprod(s,d[0],y,u)
        add(s,t,d[1])
        xorprod(s,L,d[1],u)
        add(s,t,d[1])
        s.swap(x,u)
        s.release(u)
    else:
        xorprod(s,d[0],y,x)
        high(s,d,q,L,y,x)
        pa.on_bypass(s,x,u)
        ag.erase_product(s,L,t,u)

    def act(k):
        if k=='low':middle(s,d,q,L,y)
        elif k=='top3':xorprod(s,y,d[3],q[2])
        elif k=='top4':high(s,d[2:],q[2:],L,y)
        elif k=='high':high(s,d,q,L,y)
        else:inject(s,d,q,H,t,x,L,y,k,held)
    # m=3: a4 before q0,q1 change. m=4: form a4,a5 first.
    # m=2: consume old q0,q1, update H4,H5 before H12,H13.
    plan={1:[7,6,5,4,3,2,1],2:[5,4,'high',2,6,3,1],
          3:['top3',5,4,'low',3,2,1],4:['top4',4,'low',3,2,1],
          5:[3,2,1],6:[2,1]}[m]
    if m==1 and not back:act('high')
    for k in (reversed(plan) if back else plan):act(k)

    u=s.alloc(12)
    deferred=None
    if held:
        pa.on_bypass(s,x,u)
        deferred=s.hmr(x,release=False)
    xorprod(s,L,t,u)
    if not back:
        if held:
            xorprod(s,d[0],y,x)
            erase(s,y,u,x)
            s.swap(x,y)
            xorprod(s,d[0],L,x)
            xorprod(s,d[1],L,y)
            ag.times_square(s,t,y,deferred,True)
            s.settle(deferred)
            ag.erase_product(s,u,x,L)
            pa.on_bypass(s,x,u)
        else:
            ms=s.hmr(y,release=False)
            payprod(s,u,x,ms)
            xorprod(s,u,L,y)
            payprod(s,d[1],y,ms)
            s.settle(ms)
            erase(s,y,u,L)
            pa.cswap(s,C,x,y)
            xorprod(s,d[0],L,x)
            ag.erase_product(s,u,x,L)
        pa.on_bypass(s,y,t)
        clear(s,d[0],u)
        return t
    if held:
        xorprod(s,d[0],L,x)
    elif m>=5:
        high(s,d,q,L,y,x)
        add(s,y,L)
        xorprod(s,d[0],L,x)
        add(s,y,L)
    else:
        assert m==1
        ag.spread(s,y,d[1],[x,q[0]],[1,1])
        add(s,d[1],d[0])
        add(s,y,L)
        xorprod(s,d[0],L,x)
        add(s,y,L)
        add(s,d[1],d[0])
    ag.erase_product(s,u,x,L)
    if not held:pa.on_bypass(s,t,u)
    w=s.alloc(12)
    ag.times_square(s,t,y,w)
    erase(s,y,x,w,True)
    s.swap(y,w)
    s.release(w)
    if held:
        payprod(s,d[0],y,deferred)
        pa.on_bypass(s,y,t)
    else:
        pa.on_bypass(s,y,x)
    s.swap(x,t)
    pa.unrcpt(s,x,t,False)
    w=s.alloc(12)
    xorprod(s,x,u,w)
    erase(s,x,d[0],w)
    s.swap(x,w)
    s.release(w)
    if held:
        payprod(s,d[1],x,deferred)
        s.settle(deferred)
    pa.on_bypass(s,x,u)
    return u

def references():
    """Only for readback. Compute each H frame independently from d,q and S."""
    n=103078
    src=np.ones((n,71),np.uint16)
    c=np.zeros(n,np.uint16)
    states=np.zeros((9,n,20),np.uint16)
    _,steps=wire_layout()
    defects=0
    nonzero={}
    for pos,v,sel,A,B,T,D,Q in j.batches7():
        sl=slice(pos,pos+len(sel))
        src[sl,1:]=v['S'].T
        c[sl]=sel
        states[:,sl,:19]=src[sl,:19]
        hit=np.flatnonzero(sel)
        if not len(hit):continue
        defects+=j.pop(A[7]==0)
        w=j.subset(v,sel)
        for k in range(1,10):
            d,q=j.rows6(w,k)
            if k==9:j.eq(d,D);j.eq(q,Q)
            if k==7:j.eq(d,A);j.eq(q,B)
            r=18-2*k
            if r:
                e=np.stack([np.bitwise_xor.reduce(j.mul(d,w['S'][k+i:2*k+i+1][::-1]),axis=0)
                            for i in range(r)])
                H=encodeH(d,q,e)
                for i in range(4,9-k):
                    for z in range(1,(i-2)//2+1):
                        h=i-2-2*z
                        if h<len(q):
                            name=f'm{k}_e{i}_q{h}_e{z}sq'
                            nonzero[name]=nonzero.get(name,0)+j.pop(j.mul(q[h],j.sq(e[z]))!=0)
            else:
                H=d[:0]
            dr,qr,hr=steps[k]
            ix=[z[0]//12 for z in dr+qr+hr[:r]]+[19]
            states[k-1][np.ix_(hit+pos,ix)]=np.vstack((d,q,H,j.I[d[0]])).T
    assert defects==28 and len(nonzero)==8 and all(nonzero.values())
    return src,c,states,defects,nonzero

class Sim(pa.g.ExactGateSim):
    pending_peak=0
    def hmr(self,wires,release=True):
        mids=super().hmr(wires,release)
        self.pending_peak=max(self.pending_peak,len(self.hmr_targets))
        return mids

def run(s,back,check):
    """The gates receive only the current physical state. check is an observer."""
    _,steps=wire_layout()
    stamps={}
    packet=make(s,steps[9][0][0]) if back else None
    for m in (range(8,-1,-1) if back else range(9)):
        tick=s.t_count()
        d,q,H=steps[m]
        H=H[:18-2*m]
        if back:check(m+1,packet)
        if not m:
            packet=start(s,H,packet,back,8)
        elif m<7:
            packet=step(s,d,q,H,packet,back)
        elif m==7:
            packet=row2(s,d,q,H[0],H[1],packet,back,H[2:4])
        else:
            packet=row(s,d,q,H[0],H[1],packet,back)
        if not back:check(m+1,packet)
        stamps[str(m)]=s.t_count()-tick
    if back:assert packet is None
    else:clear(s,steps[9][0][0],packet)
    s.check_clean()
    return stamps

def test():
    src,c,states,defects,nonzero=references()
    n=len(src)
    words,_=wire_layout()
    ctrl=int.from_bytes(np.packbits(c,bitorder='little').tobytes(),'little')
    s=Sim(pack(src.T)+[ctrl],n,36,853)
    orig=s.v.copy()
    def compare(k,t):
        equal(s,words[:19]+[t],states[k-1].T)
        assert s.v[228:853]==orig[228:853] and s.phase==phase
        assert s.live==865 and not s.hmr_targets and not s.hmr_paid
        assert set(t)==set(range(853,889))-s.spare
        assert all(not s.v[z] for z in s.spare)
    phase=0
    fw=run(s,False,compare)
    f=s.t_count()
    final=src.copy()
    final[:,:19]=states[-1,:,:19]
    equal(s,words,final.T)
    assert s.v[C]==ctrl and s.phase==0
    ops=s.ops.copy()
    mid=s.next_mid
    phase=ag.phase_probe(s,853)
    after=s.ops.copy()
    bw=run(s,True,compare)
    r=ag.measurement(s,orig,phase,ops,mid,n,f,s.t_count()-f,after)
    r.update(active=j.pop(c),off=j.pop(c==0),active_A7_zero=defects,
             active_cohorts={k:j.pop(c[sl]) for k,sl in j.COHORTS.items() if k!='all'},
             control_sha=j.sha(c),input_sha=j.sha(src),output_sha=j.sha(final),
             forward_rows=fw,reverse_rows=bw,forward_close_T=39,reverse_prep_T=69,
             max_pending_HMR=s.pending_peak,failed_HMR_signs=0,
             cuts_sha={str(i+1):j.sha(a) for i,a in enumerate(states)},
             active_nonzero_couplings=nonzero)
    old=j.rec6('ladder')['VERIFIED']['prefix_9']
    for k in ('rows','active','off','active_cohorts','control_sha','input_sha','output_sha','peak_Q'):
        assert r[k]==old[k],k
    assert sum(fw.values())+39==f and sum(bw.values())+69==r['return_T']
    return r

def pricing(r):
    """Arithmetic restriction only: no sharing between pivots and terms.
    The m=7 tariff leaves the excess of the actual slope circuit in overhead.
    """
    pairs=[8-m for m in range(9)]
    raw=[0]+[sum(int(h<=m+1)+min(m+1,h-1) for h in range(1,9-m))
             for m in range(1,9)]
    assert sum(pairs)==36 and raw==[0,13,15,14,10,6,3,1,0]
    residual={}
    core=0
    for direction,opening,closing,supplement in (
            ('forward',135,39,[0,3,7,2,3,0,0,0,0]),
            ('reverse',105,69,[0,3,7,2,1,0,0,0,0])):
        pivot=[opening]+[42*(m+1)+363 for m in range(1,9)]
        diff=[r[direction+'_rows'][str(m)]-pivot[m]-42*(2*pairs[m]+raw[m]+supplement[m])
              for m in range(9)]
        assert min(diff)>=0
        residual[direction]=dict(pivot_T=sum(pivot)+closing,coupling_products=supplement,
                                 coupling_T=42*sum(supplement),excess_T=diff)
        core+=sum(pivot)+closing
    base=core+84*(2*sum(pairs)+sum(raw))
    coupling=sum(row['coupling_T'] for row in residual.values())
    excess=sum(sum(row['excess_T']) for row in residual.values())
    assert (core,base,coupling,excess)==(9852,21108,1176,1830)
    assert base+coupling+excess==r['forward_T']+r['return_T']
    return dict(model='Pivoți H de bază, două produse pe pereche și câte un produs separat pentru fiecare termen direct. Fără cuplaje sau supracosturi.',
                direct_products_per_row=raw,pairs_per_row=pairs,pivots_and_boundary_T=core,
                pair_updates_T=168*sum(pairs),direct_terms_T=84*sum(raw),
                restricted_model_T=base,restricted_model_gap_T=base-20346,
                extra_coupling_T=coupling,other_excess_T=excess,details=residual)

def write(name,obj):
    path=HERE/name
    doc=json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n'
    if '--replay' in sys.argv:
        assert path.read_text(encoding='utf-8')==doc
    else:
        path.write_text(doc,encoding='utf-8')

def main():
    r=test()
    f,b=r['forward_T'],r['return_T']
    prev=j.rec6('ladder')['VERIFIED']['prefix_9']
    old=prev['forward_T']+prev['return_T']
    assert old==31482 and r['peak_Q']==889
    assert (f,b,r['sign_lane_pairs'])==(12099,12015,289443024)
    scope='Prefix fizic H 0→9 pe cele 70 de momente brute cu un singur bit furnizat. La c=0 datele ocupate rămân intacte.'
    v=dict(scope=scope,measured=r,checked_cuts_both_directions=list(range(1,10)),
           raw_moments=70,data_words=71,control_bits=1,max_extra_Q=36,
           closed_prefix_roundtrip_T=f+b,internal_roundtrip_T=f+b-108,
           prior_mixed_closed_roundtrip_T=old,local_reduction_roundtrip_T=old-f-b,
           scalar_screen=pricing(r),
           target_exclusive_T=20346,over_threshold_T=f+b-20346,below_target=f+b<20346)
    missing=['Generarea bitului comun și execuția salturilor.',
             'Legăturile după gradul 9 și ieșirea spre Chien, inclusiv înlocuirea S3.',
             'Validarea globală a lățimii și a fazelor.']
    p=dict(fixed_cut_7_to_9_T=None,complete_Q=None,new_score=None,
           missing=missing,net_saving=None,build=False)
    h=dict(track='astra_nine',scope=scope,
           verified=dict(forward_T=f,return_T=b,peak_Q=r['peak_Q'],rows=r['rows'],
                         active=r['active'],off=r['off'],sign_lane_pairs=r['sign_lane_pairs'],
                         closed_prefix_roundtrip_T=f+b,over_threshold_T=f+b-20346,
                         local_reduction_roundtrip_T=old-f-b,output_sha=r['output_sha']),
           projected=p,missing=missing,build=False,net_saving=None)
    write('receipt.json',dict(VERIFIED=v,PROJECTED=p))
    write('handoff.json',h)
    print('VERIFIED',f,b,f+b,r['peak_Q'],r['sign_lane_pairs'],r['forward_rows'],r['reverse_rows'],flush=True)
    print('PROJECTED build=false net_saving=null',flush=True)

if __name__=='__main__':
    main()
