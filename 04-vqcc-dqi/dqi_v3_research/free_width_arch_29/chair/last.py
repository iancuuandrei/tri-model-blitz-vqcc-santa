# SPDX-License-Identifier: Apache-2.0
"""A complete zero first-pivot branch at the last degree-three level.
Use a single flag inside this frame only. Imported code uses R28's public
interpolation coefficients and paired deflation on the preceding levels.
"""
from pathlib import Path
import sys
HOME=Path(__file__).resolve().parents[1]
R28=HOME.parent/'free_width_arch_28'
sys.path.insert(0,str(R28/'chair'))
from final_pair import *
from pair import cswap
from pivot import zero
def save(tag,ver,scope="Supplied pair only. Last level repair. Earlier pivots and raw preparation remain."):
    if '--fast' in sys.argv:return
    q=HOME/'receipts'/(tag+'.json')
    doc=dict(VERIFIED=ver,PROJECTED=dict(build=False,net_saving=None,new_score=None,
        full_T=None,full_Q=None,official_run=False,upload=False,
        scope=scope))
    if '--replay' in sys.argv:assert load(q)==json.loads(json.dumps(doc))
    else:q.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    print('VERIFIED',tag,digest(q),flush=True)
def ready():
    a,d=chosen()
    op=joined(d)
    old=op.__globals__['recurse']
    lib=old.__globals__
    G=lib['grid'];chart=lib['plane'];outside=op.__globals__['outside']
    assert lib['phi'][:2]==(0,1)
    def clean(s):
        assert s.live==852+int(hasattr(s,'last_control')) and not any(s.v[i] for i in s.spare)
    d.no_scratch=clean
    def middle(s,b,ys,frames,rev):
        tau=[w[0] for w in ys]
        if not rev:d.scale_many(s,b[0],tau,True)
        sig=[s.alloc(12),s.alloc(12)]
        def collect(h):
            for k in (0,1):
                add(s,h[k][1],sig[k])
                if h is frames[-1][2]:
                    for i,j0 in zip(h[k][1],sig[k]):s.ccx(s.last_control,i,j0)
        if rev:
            for _,_,h in frames:collect(h)
        for r,q,h in (frames if rev else reversed(frames)):
            def step():
                for j0 in (0,1):xorprod(s,r[1],sig[j0],tau[j0])
            if rev:step();collect(h)
            lib['outer2'](s,q,tau,[h[0][0],h[1][0],h[0][1],h[1][1]])
            if not rev:collect(h);step()
        if not rev:
            for _,_,h in frames:collect(h)
        for z in reversed(sig):s.release(z)
        if rev:d.scale_many(s,b[0],tau,False)
        clean(s)
    def last(s,a,b,ys,rev,frames):
        assert len(frames)==7 and len(a)==4 and len(b)==3
        delta=d.D[-1]
        r,c=a[:2],a[2:];q,e=b[:2],b[2:]
        hs=[y[:2] for y in ys];tails=[y[2:] for y in ys]
        def enter(w,undo=False):linear(s,w,chart(len(w),delta),undo)
        enter(a);enter(b)
        if not rev:
            for y in ys:enter(y)
        f=s.alloc(1);zero(s,flat(q),f);s.last_control=f
        def add_beta():
            for x,y in zip(e[0],q[0]):s.ccx(f,x,y)
        def swap_heads():
            linear(s,r,G(2));cswap(s,f,flat(r),flat(c));linear(s,r,G(2),True)
        def switch_tail():
            # y(0)/delta + rem(y)[0]/delta = quotient by Q at this degree.
            for h,t in zip(hs,tails):
                s.apply_linear(h[0],linear_ops(delta)[::-1])
                for x,y in zip(h[0],t[0]):s.ccx(f,x,y)
                s.apply_linear(h[0],linear_ops(delta))
        def payload_how(op):return [('h'+str(k),y,op) for k,y in enumerate(hs)]
        def sweep(head,out,source,back):
            m=len(out)
            if back:linear(s,out,G(m))
            for j0 in range(m):
                point=lib['phi'][j0]
                v,restore=(source[j0+2],None) if j0+1<m else hold(s,source,lib['extrap'](len(source),delta))
                axpy(s,head[1],head[0],point)
                t=s.alloc(12)
                for x,y in zip(head[0],t):s.cx(x,y);s.ccx(f,x,y)
                xorprod(s,t,v,out[j0])
                mask=s.hmr(t)
                for x,u in zip(head[0],mask):s.pay_z(u,x);s.pay_cz(u,f,x)
                s.settle(mask)
                axpy(s,head[1],head[0],point)
                if restore:restore()
            if not back:linear(s,out,G(m),True)
        if not rev:switch_tail()
        swap_heads();add_beta()
        d.visit(s,q,[('r',r,'/')]+(payload_how('*') if rev else []),delta,('B',7))
        add_beta();sweep(r,c,b,False);enter(c)
        d.visit(s,c,[('q',q,'/')]+([] if rev else payload_how('/')),delta,('C',7))
        if not rev:
            for h,t in zip(hs,tails):sweep(h,t,c,False)
        # When q=0 this product is identically zero, no extra control.
        lib['deflate'](s,[q],[e],c,delta,False)
        enter(c,True)
        middle(s,e,tails,frames+((r,q,hs),),rev)
        enter(c);lib['deflate'](s,[q],[e],c,delta,True)
        if rev:
            for h,t in zip(hs,tails):sweep(h,t,c,True)
        d.visit(s,c,[('q',q,'*' if rev else '*later')]+(payload_how('*') if rev else []),delta,('C',7),rev)
        enter(c,True);sweep(r,c,b,True);add_beta()
        d.visit(s,q,[('r',r,'*' if rev else '*later')]+([] if rev else payload_how('/')),delta,('B',7),rev)
        add_beta();swap_heads()
        if rev:switch_tail()
        zero(s,flat(q),f);s.release(f);del s.last_control
        if rev:
            for y in ys:enter(y,True)
        enter(b,True);enter(a,True)
    def recurse(s,a,b,ys,rev,frames=()):
        if len(frames)<7:return old(s,a,b,ys,rev,frames)
        d.stamp(s,'last_and_centre',last,a,b,ys,rev,frames)
    lib['recurse']=recurse
    new=FunctionType(d.convert_gates.__code__,dict(vars(d),recurse=recurse,outside=outside),
                     'robust_last',d.convert_gates.__defaults__)
    return d,new
def stress(q,tape):
    x,_,raw,oracle,details=witnesses(q,tape)
    examples0=load(R28/'receipts'/'fixed_order.json')['VERIFIED']['cohorts']['locked']['examples']
    assert len(examples0)==1 and examples0[0]['first_failure']=='s3_div1_7'
    pts=np.array(examples0[0]['roots'],np.int32)[:,None]
    e=np.arange(1,len(pts)+1,dtype=np.int32)[:,None]
    z=moments(pts,e);d=tw.locator(I[pts])
    p=j.series(d[::-1],z[::-1],70);assert not p[35:].any()
    x=np.vstack((x,np.vstack((d,p[:35][::-1])).T)).astype(np.uint16)
    raw=np.vstack((raw,z.T)).astype(np.uint16)
    cells,count,n,_=oracle
    out=np.zeros((len(count),n+1),np.uint32);out[:,:n]=cells
    for z,b in zip(pts[:,0],e[:,0]):
        out[z,count[z]]=(n<<12)|int(b);count[z]+=1
    h=hashlib.sha256()
    for k in range(1,len(count)):
        h.update(int(count[k]).to_bytes(4,'little'));h.update(out[k,:count[k]].tobytes())
    return x,x,raw,(out,count,n+1,h.hexdigest()),dict(numerator='P',domain='12 prior cases and one new last-pivot failure on supplied DP')
def stress_oracle(solver,v):
    # Both orders use precisely the same M polynomial. Compare against
    # a different order for the singular witness. No oracle value or flag
    # is used to select any physical operation.
    ans,err,stats=word(solver,v)
    assert err==[(12,'s3_div1_7')],err
    other,bad,_=convert(v[12:])
    assert not bad,bad
    ans[12:]=other
    return ans,[],stats
def main():
    d,new=ready()
    x,_,raw,oracle,details=stress(True,False)
    v,_=padded(x,A.build_padding_family())
    want,_,_=stress_oracle(d,v)
    n=len(x);s=g.ExactGateSim(pack(v.T),n,25,852)
    before=s.v.copy();w=[list(range(12*i,12*(i+1))) for i in range(71)]
    f=new(s,w)
    compare(s,w,want)
    a=s.t_count();m=s.next_mid;ops=s.ops.copy();pending=len(s.hmr_targets)
    phase=ag.phase_probe(s,852);after=s.ops.copy()
    b=new(s,w,True)
    r=ag.measurement(s,before,phase,ops,m,n,a,s.t_count()-a,after)
    print('VERIFIED repaired',n,s.t_count(),s.peak,pending,r['sign_lane_pairs'],flush=True)
    if '--fast' in sys.argv:return
    extra=integrated(False,False,877,kernel=new,make_input=stress,word_oracle=lambda t:stress_oracle(d,t))
    normal=integrated(False,False,877,kernel=new,word_oracle=lambda t:word(d,t))
    save('last',dict(order=list(d.D),probe=r,challenging=extra,physical=normal))
if __name__=='__main__':main()
