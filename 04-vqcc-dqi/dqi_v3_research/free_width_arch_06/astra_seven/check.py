# SPDX-License-Identifier: Apache-2.0
r"""Physical DQI prefix on raw S; one supplied bit enables seven unit steps.
Run only with python -I -B ..\guard.py check.py from the assigned folder.
"""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import six as j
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

def high(s, d, q, L, M, a1=None):
    """Update q into a[2:] and optionally add L*d1 to a1."""
    m = len(q)
    if m==1:
        assert a1 is None
        xorprod(s,M,d[1],q[0])
        return
    tab = vdm(m+1)
    for k in range(1, m+1):
        axpy(s, M, L, k)
        rhs, done = hold(s, d[1:], powrow(k,m))
        ag.spread(s, L, rhs, q, tab[k][1:])
        done()
        axpy(s, M, L, k)
    if a1 is None:
        ag.spread(s,L,d[1],q,tab[0][1:])
    else:
        ag.spread(s,L,d[1],[a1]+q,tab[0])

def inject(s,d,q,H,t,A,L,M,k):
    """A=a1 or a bypass payload. L and M vanish on every bypass.
    At k=4,m=2 q[0] is the old constant. At k=2,3 it holds a[2:].
    No references, packet oracle or overwritten H enter the calculation.
    """
    m = len(q)
    R = s.alloc(12)
    terms = []
    def prod(l,r):
        xorprod(s,l,r,R)
        terms.append((False,l,r))
    def sq(l,r):
        ag.times_square(s,l,r,R)
        terms.append((True,l,r))
    ops = ag.square_ops()
    if k==1:
        sq(t,A)
    elif k==4 and m==1:
        # q0=1 and a4=0. Fold the extra square into the clean word.
        sq(t,A)
        s.apply_linear(R,ops)
    elif k==4 and m==2:
        # Fold the borrowed contribution into the d0 H4 product.
        # (d0+q0)H4 + q0 (sqrt(H4)+t² A)² = d0 H4 + q0 e1².
        D=H[4]
        add(s,q[0],d[0])
        xorprod(s,d[0],D,R)
        add(s,q[0],d[0])
        s.apply_linear(D,ops[::-1])
        ag.times_square(s,t,A,D)
        ag.times_square(s,D,q[0],R)
    elif k<=m+1:
        sq(t,q[k-2])
    if k>=2:
        for i in range(int(k==4 and m==2),min(m,k-2)+1):
            prod(d[i],H[k-i])
    ag.times_square(s,R,L,H[2*k])
    ag.times_square(s,R,M,H[2*k+1])
    if k==4 and m==1:
        # Pay in the basis used at the output, including the square of t²A.
        ms = s.hmr(R)
        s.apply_linear(t,ops)
        s.apply_linear(A,ops)
        ag.times_square(s,t,A,ms,True)
        s.apply_linear(A,ops[::-1])
        s.apply_linear(t,ops[::-1])
        terms=terms[1:]
    else:
        ms = s.hmr(R)
    if k==4 and m==2:
        ag.times_square(s,D,q[0],ms,True)
        ag.times_square(s,t,A,D)
        s.apply_linear(D,ops)
        add(s,q[0],d[0])
        payprod(s,d[0],D,ms)
        add(s,q[0],d[0])
    for square,l,r in terms:
        if square:
            ag.times_square(s,l,r,ms,True)
        else:
            payprod(s,l,r,ms)
    s.settle(ms)

def step(s,d,q,H,packet,back):
    """Five words for the pivot, including the two occupied inputs."""
    m = len(q)
    assert 1<=m<=4
    x,y = H[:2]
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
        # Preserve the second bypass payload inside the unmasked a1.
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
    elif m>=3:
        xorprod(s,d[0],y,x)
        high(s,d,q,L,y,x)
        pa.on_bypass(s,x,u)
        ag.erase_product(s,L,t,u)
    else:
        # L(d1+t)=L d1 + c/d0. Transform u directly into a1.
        xorprod(s,d[0],y,u)
        if m==1:
            high(s,d,q,L,y)
        add(s,t,d[1])
        xorprod(s,L,d[1],u)
        add(s,t,d[1])
        s.swap(x,u)
        s.release(u)
    # x=a1 (or one of the bypass payloads), y=M. One free word.
    def run(k):
        inject(s,d,q,H,t,x,L,y,k)
    if m==2 and not back:
        run(4)
        high(s,d,q,L,y)
    end=3 if m==2 else 6-m
    for k in (range(1,end+1) if back else range(end,0,-1)):
        run(k)
    if m==2 and back:
        # Restore just q0 for k=4, leaving q1 + M*d1 in the last slot.
        add(s,d[2],d[1])
        ag.spread(s,y,d[1],q,[1,1])
        add(s,d[2],d[1])
        add(s,y,L)
        xorprod(s,L,d[2],q[0])
        add(s,y,L)
        run(4)
    u=s.alloc(12)
    xorprod(s,L,t,u)
    if not back:
        # M=u*a1 + d1*u*L. Its former wires hold the product u*L.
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
    # Return x=a1 to a0 on active lanes. Its bypass contents stay put.
    if m>=3:
        high(s,d,q,L,y,x)
        add(s,y,L)
        xorprod(s,d[0],L,x)
        add(s,y,L)
    else:
        # a1 + M d1 + (L+M)(d0+d1) = a0. Fan out M d1 once.
        ag.spread(s,y,d[1],[x,q[-1]],[1,1])
        add(s,d[1],d[0])
        add(s,y,L)
        xorprod(s,d[0],L,x)
        add(s,y,L)
        add(s,d[1],d[0])
    ag.erase_product(s,u,x,L)
    pa.on_bypass(s,t,u)
    w=s.alloc(12)
    ag.times_square(s,t,y,w)
    erase(s,y,x,w,True)
    s.swap(y,w)
    s.release(w)
    pa.on_bypass(s,y,x)
    s.swap(x,t)
    pa.unrcpt(s,x,t,False)
    w=s.alloc(12)
    xorprod(s,x,u,w)
    erase(s,x,d[0],w)
    s.swap(x,w)
    s.release(w)
    pa.on_bypass(s,x,u)
    return u

def refs():
    """Only for checking. All data words, H at every cut, masked packets."""
    n=103078
    src=np.ones((n,71),np.uint16)
    c=np.zeros(n,np.uint16)
    states=np.zeros((7,n,16),np.uint16)
    _,steps=wire_layout()
    for pos,v in j.batches6():
        size=len(v['level'])
        sl=slice(pos,pos+size)
        src[sl,1:]=v['S'].T
        c[sl]=v['level']>=7
        hit=np.flatnonzero(c[sl])
        states[:,sl,:15]=src[sl,:15]
        if not len(hit):
            continue
        w=j.subset(v,hit)
        for k in range(1,8):
            d,q=j.rows6(w,k)
            r=14-2*k
            if r:
                e=np.stack([np.bitwise_xor.reduce(j.mul(d,w['S'][k+i:2*k+i+1][::-1]),axis=0)
                            for i in range(r)])
                H=encodeH(d,q,e)
            else:
                H=d[:0]
            dr,qr,hr=steps[k]
            ix=[z[0]//12 for z in dr+qr+hr[:r]]+[15]
            states[k-1][np.ix_(hit+pos,ix)]=np.vstack((d,q,H,j.I[d[0]])).T
    return src,c,states

def test():
    src,c,states=refs()
    n=len(src)
    words,steps=wire_layout()
    ctrl=int.from_bytes(np.packbits(c,bitorder='little').tobytes(),'little')
    s=pa.g.ExactGateSim(pack(src.T)+[ctrl],n,36,853)
    orig=s.v.copy()
    def compare(k,t):
        equal(s,words[:15]+[t],states[k-1].T)
        assert s.v[180:853]==orig[180:853] and s.phase==phase
        assert s.live==865 and not s.hmr_targets and not s.hmr_paid
        assert all(not s.v[z] for z in s.spare)
    def trace(packet,back):
        stamps={}
        for m in (range(6,-1,-1) if back else range(7)):
            tick=s.t_count()
            d,q,H=steps[m]
            if back: compare(m+1,packet)
            if m==0:
                packet=start(s,H,packet,back,6)
            elif m<5:
                packet=step(s,d,q,H,packet,back)
            elif m==5:
                packet=row2(s,d,q,H[0],H[1],packet,back,H[2:4])
            else:
                packet=row(s,d,q,H[0],H[1],packet,back)
            if not back: compare(m+1,packet)
            stamps[str(m)]=s.t_count()-tick
        return packet,stamps
    phase=0
    t,fw=trace(None,False)
    clear(s,steps[7][0][0],t)
    s.check_clean()
    f=s.t_count()
    final=src.copy()
    final[:,:15]=states[-1,:,:15]
    equal(s,words,final.T)
    assert s.v[C]==ctrl and s.phase==0
    ops=s.ops.copy()
    mid=s.next_mid
    phase=ag.phase_probe(s,853)
    after=s.ops.copy()
    t=make(s,steps[7][0][0])
    t,bw=trace(t,True)
    assert t is None
    r=ag.measurement(s,orig,phase,ops,mid,n,f,s.t_count()-f,after)
    r.update(active=j.pop(c),off=j.pop(c==0),
             active_cohorts={k:j.pop(c[sl]) for k,sl in j.COHORTS.items() if k!='all'},
             control_sha=j.sha(c),input_sha=j.sha(src),output_sha=j.sha(final),
             forward_rows=fw,reverse_rows=bw,forward_close_T=39,reverse_prep_T=69,
             cuts_sha={str(i+1):j.sha(a) for i,a in enumerate(states)})
    old=j.rec5('seven_rows')['VERIFIED']['measured']
    for k in ('rows','active','off','active_cohorts','control_sha','input_sha','output_sha','peak_Q'):
        assert r[k]==old[k],k
    assert sum(fw.values())+39==f and sum(bw.values())+69==r['return_T']
    return r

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
    prev=j.rec5('seven_rows')['VERIFIED']['measured']
    old=prev['forward_T']+prev['return_T']
    assert old==19854 and r['peak_Q']==889
    assert (f,b,r['sign_lane_pairs'])==(7083,7143,201620568)
    base=4281+1485
    scope='0→7 pe S brut și cu un bit comun furnizat pentru șapte trepte unitare. La c=0 se păstrează datele ocupate.'
    v=dict(scope=scope,measured=r,checked_cuts_both_directions=list(range(1,8)),
           raw_moments=70,data_words=71,control_bits=1,max_extra_Q=36,
           closed_prefix_roundtrip_T=f+b,internal_roundtrip_T=f+b-108,
           prior_closed_roundtrip_T=old,local_reduction_roundtrip_T=old-f-b,
           prior_five_plus_two_each_T=base,
           extra_vs_five_plus_two_T=dict(forward=f-base,reverse=b-base),
           meets_7203_both_directions=max(f,b)<=7203)
    # Only the closed seven-step comparison changes. Both prefixes include
    # the same 39+69 packet boundary, absent in the internal ledger.
    prior=j.rec5('stress')['PROJECTED']
    old_fixed=prior['fixed_with_edges']
    new_fixed=old_fixed-old+f+b
    ports=prior['model_14_ports']
    proxy=prior['access_proxy']
    assert (old_fixed,ports,proxy)==(102798,65016,12768)
    front=new_fixed+ports+proxy
    assert front==180582-old+f+b
    missing=['Generarea controlului comun și execuția fizică a salturilor.',
             'Accesul real la momentele consumate pentru cele 14 legături rămase.',
             'Costul capetelor, integrarea cu S3 și lățimea globală.']
    p=dict(fixed_with_edges_T=new_fixed,edge_assumption_T=6084,other_14_ports_T=ports,
           access_proxy_T=proxy,front_T=front,score_proxy_B=j.score6(front),
           exclusive_room_to_290_T=j.room6(290)-front,
           assumption='Control comun furnizat. Acces evaluat la 1 T/bit de rang, fără circuit pentru acest acces.',
           missing=missing,complete_Q=None,new_score=None,net_saving=None,build=False)
    h=dict(track='astra_seven',scope=scope,
           verified=dict(forward_T=f,return_T=b,peak_Q=r['peak_Q'],rows=r['rows'],
                         active=r['active'],off=r['off'],sign_lane_pairs=r['sign_lane_pairs'],
                         local_reduction_roundtrip_T=old-f-b,output_sha=r['output_sha']),
           projected=p,missing=missing,build=False,net_saving=None)
    write('receipt.json',dict(VERIFIED=v,PROJECTED=p))
    write('handoff.json',h)
    print('VERIFIED',r,flush=True)
    print('PROJECTED',front,p['score_proxy_B'],p['exclusive_room_to_290_T'],flush=True)

if __name__=='__main__':
    main()

