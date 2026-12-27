# SPDX-License-Identifier: Apache-2.0
"""Astra #70 full phase oracles. Derived routing, prefix and inverse support from #56."""
from sweep import Spec, trace, asdict, BASE, N, reference, check
from digits70 import *
from main70 import mainstage
from scale import and3, unand3, project,drop,cols
from last70 import recode
from router import route
from binary import encode
from itertools import combinations
import json,hashlib,sys,time

def read(name,index,rotations=None):
    info=json.loads((BASE/(name+'.jsonl')).read_text().splitlines()[index])
    s=Spec(**info['spec'])
    f=min((r for r in info['lp'] if not r['rejected'] and (not rotations or rotations==r['rotations'])),key=lambda r:r['charge'])
    return s,dict(f,mask=[False]*33,add_t=False,one_direct_t=True)

@lru_cache(None)
def classes(s,post,slim=False):
    t,_=trace(s,np.arange(1,256))
    k,n,d,D,p,u,y,ofs=t.T
    z=cols(y,25)+cols(d>>1,s.m-4) if post else cols(u,27-s.m)+cols(d>>1,s.m)
    if post:
        a=(1<<27)+u
        rr=a-(2*(a//(2*d))+1)*d
        for j in range(1,s.m+1):
            sign=(rr<0).astype(np.int64)
            if j==2:ref=sign
            b=(d>>max(0,j-2))&1;h=(d>>(j-1))&1
            q=sign if j==1 else 1-sign if j==2 else np.where(sign==ref,b,h) if j<5 else h|(sign^ref^b) if j==5 else h
            if s.tail==4 and j>=3:q=np.where(sign==ref,b,h)
            rr=rr-(1-2*sign)*((d>>j)+q)
            mid=1<<(s.m+2-j)
            rr=(rr+mid)%(2*mid)-mid
        if slim:del z[25+s.m-6]
        z+=cols(rr,2)
    # First recover g when the three saturated low bits are set.
    # Then recover i on the much smaller care set g=1.
    def expr(xx,yy):
        terms=prefix.anf(xx,yy.astype(int),2)
        assert terms is not None,('no quadratic fit',s,post,len(yy))
        return [],terms
    pre=expr(z,k>=8)
    fine=expr([q[:63] for q in z],k[:63]==8)
    return pre,fine

def fold(c,F,U,v,s):
    c.tag('FOLD')
    a,b,d,g=F
    start=len(c.ops)
    c.low_debt=c.bit();c.scale_debt=c.bit()
    c.x(a);i=c.and_compute(a,g);c.x(a)
    c.cx(i,a);c.cx(g,b);c.cx(g,d)
    c.cx(i,U[0]);c.xor(U[1],g,i)
    c.cx(g,i);c.zp(i,1<<62);c.cx(g,i)
    mg=c.hmr(g);mi=c.hmr(i);c.free_([g,i])
    def rebuild():
        c.reclaim([g,i])
        e=and3(c,[a,b,d])
        big,fine=classes(s,False)
        z=U+v
        h=project(c,z,big)
        c.ccx(e,h,g);drop(c,z,big,h)
        c.ops.append(('HMR',e,c.fold_e_phase));c.free_([e])
        h=project(c,z,fine)
        c.ccx(g,h,i);drop(c,z,fine,h)
        c.z(g,mg);c.z(i,mi);c.z(g,c.scale_debt)
        c.cx(i,U[0]);c.xor(U[1],g,i)
        c.cx(i,a);c.cx(g,b);c.cx(g,d)
        c.z(a,c.low_debt)
        c.x(a);c.and_erase(a,g,i);c.x(a)
    c.install(start,rebuild)
    return F[:3]

def readout(c,F,v,reg,s,f):
    c.tag('END')
    ledger={}
    i=len(c.ops)
    def mark(n):
        nonlocal i
        ledger[n]=c.toffolis_exp(c.ops[i:]);i=len(c.ops)
    if c.slim:
        spare=v[-6];mark_v=c.hmr(spare);c.free_([spare])
    word,restore=recode(c,v[-7:],reg)
    mark('digits')
    pre,fine=classes(s,True,c.slim)
    bits=word+[q for q in v[:-4] if not c.slim or q!=spare]+reg[:2]
    e=and3(c,F)
    t=project(c,bits,pre)
    g=c.and_compute(e,t);drop(c,bits,pre,t)
    c.sat_phase=c.hmr(e);c.free_([e])
    c.cx(g,F[2]);c.cx(g,F[1])
    h=project(c,bits,fine);c.ccx(g,h,F[0]);drop(c,bits,fine,h)
    mark('class')
    route(c,F+[g],word,f)
    mark('route')
    c.cx(g,F[1]);t=F[0]
    h=c.and_compute(g,t)
    c.xor(h,t,g)
    c.ops.append(('HMR',t,c.low_debt))
    c.cx(h,t);c.cx(t,h);c.free_([h])
    c.cx(g,F[2]);c.ops.append(('HMR',g,c.scale_debt));c.free_([g])
    mark('unclass')
    restore();mark('undigits')
    if c.slim:
        from slim70 import replace_digit
        c.reclaim([spare]);replace_digit(c,v,reg,spare,mark_v);mark('restore_digit')
    return ledger,word

def make(s,f,cap=None,tuned=False):
    c=Tape(cap or s.m+29)
    c.slim=c.cap==s.m+28;c.tuned=tuned;c.tail=s.tail
    F,v,P=front(c,s)
    U=quad(c,P,s)
    F=fold(c,F,U,v,s)
    reg,finish=mainstage(c,U,v)
    undo=c.rev(c.ops)
    ep,word=readout(c,F,v,reg,s,f)
    finish()
    stages=c.summary()
    c.ops.extend(undo)
    return c,dict(tuned=tuned,spec=asdict(s),lp=f,stages=stages,endpoint=ep,rows=c.rows,Q=c.cap,peak=c.peak,products=c.toffolis_exp(),registers=dict(F=F,v=v,U=U,word=word,reg=reg))

def simulate(c,data,n=14000):
    s=Spec(**data['spec']);f=data['lp'];r=data['registers']
    x=np.r_[np.arange(1,270),np.arange(1048576,1048650),np.random.default_rng(42).integers(1,N+1,n),[i[0] for i in f['support']]]
    t,w=trace(s,x);k,nm,d,D0,p,u,y,ofs=t.T
    sim=K.Sim(len(x),c.cap)
    sim.set_word(range(22),x)
    start=sim.q.copy()
    def test(name,wires,want,signed=False):
        actual=sim.get_word(wires,signed)
        bad=np.flatnonzero(actual!=want)
        if len(bad):print(name,len(bad),'mismatch',[(int(x[i]),int(d[i]),int(actual[i]),int(want[i])) for i in bad[:6]],flush=True)
        return len(bad)
    for i,(l,nm,lve) in enumerate(c.tags):
        j=c.tags[i+1][0] if i+1<len(c.tags) else len(c.ops)
        sim.run(c.ops,l,j)
        if nm=='FOLD':test(nm,r['U'],u,True)
        if nm=='BM_TAIL':test(nm,r['reg'][2:],(~y)&((1<<22)-1))
    if f['rotations']==32:w=w&~1
    exp=(w.astype(np.uint64)<<28)+(ofs.astype(np.uint64)<<61)
    for j,a in enumerate(f['delta']):exp+=(((w>>j)&1)*a).astype(np.uint64)
    actual=sim.ang+(sim.sign.astype(np.uint64)<<63)
    bad=np.flatnonzero(actual!=exp)
    print('sample',len(x),'data',np.sum(sim.q!=start),'phase',len(bad),'mismatch',[(int(x[i]),int(d[i]),hex(int(y[i])),int((actual-exp).view(np.int64)[i])) for i in bad[:8]],flush=True)
    assert np.array_equal(start,sim.q) and not len(bad)
    data['smoke']=dict(rows=len(x),mismatches=0)

def save(folder,c,data):
    path=BASE/folder
    assert path.resolve().is_relative_to(BASE)
    path.mkdir(exist_ok=True)
    text=K.kmx_text(c,list(range(22)))
    raw=text.encode('ascii');kmb=encode(text)
    (path/'invsqrt.kmx').write_bytes(raw)
    (path/'invsqrt.kmb').write_bytes(kmb)
    fixed=0;rot=0
    for op in c.ops:
        if op[0]=='ZP':
            a=op[2]
            if a%(1<<61):rot+=1
            elif (a>>61)&1:fixed+=1
    assert data['lp']['rotations']==rot
    data.update(operations=len(text.splitlines())-23,kmx_sha256=hashlib.sha256(raw).hexdigest(),
                kmb_sha256=hashlib.sha256(kmb).hexdigest(),kmb_bytes=len(kmb),direct_T=fixed,rotations=rot,
                analytical=data['peak']*(data['products']+fixed/4+data['lp']['charge']),peak_build_rss=check())
    (path/'build.json').write_text(json.dumps(data,indent=2)+'\n')
    print(folder,data['kmb_sha256'],data['operations'],data['analytical'],flush=True)
def main(job):
    name,index,out,*rest=job.split('/')
    s,f=read(name,int(index),int(rest[0]) if rest else None)
    print(job,s,f['charge'],flush=True)
    c,data=make(s,f,s.m+28 if out.endswith("_slim") else None, "tuned" in out)
    print(data['stages'],data['endpoint'],data['products'],flush=True)
    simulate(c,data)
    save(out,c,data)
if __name__=='__main__':
    for job in sys.argv[1:]:main(job)




