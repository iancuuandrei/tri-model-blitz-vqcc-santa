# SPDX-License-Identifier: Apache-2.0
"""Circuit on either side of the paired transition.
Imports the team's existing normalization and arithmetic packages. Q35.
The only calibration inputs are the 33 fixed integers and two parity masks.
High recoding is synthesized on a certified superset of legal word pairs.
"""
import sys,os,math,json,re,io,hashlib,copy,itertools
from pathlib import Path
here=Path(__file__).resolve().parent
arch=here.parent
frozen=arch/'chair/fusion36'
out=here/'out'
sys.path[:0]=[str(frozen),str(arch/'new_m6'),str(arch/'reciprocal')]
import numpy as np
from core import Tape,K,root,ONE,row,plus
import core
from verify_norm_q34_35 import norm_fwd_q35,norm_rev_q35
import divider5
from binary import encode
cfg=json.loads((arch/'reciprocal/int5.json').read_bytes())
theta=[(1<<(28+i))+a for i,a in enumerate(cfg['full']['delta'])]
X=list(range(22));V=X[17:];F=[22,23,24,25]
D=[0,1,3,7,2,5,4,9,6,11,8,26,10,29,12,32,14,30,15,28,16]
def blank(used):
    c=Tape(35)
    c.free=[i for i in reversed(range(35))if i not in used]
    c.live=35-len(c.free);c.peak=c.live
    c.variant='root'
    return c
def remap(ops,mapping):
    opn={'X':1,'Z':1,'CX':2,'CZ':2,'CCX':3,'ANDC':3,'CCZ':3,'ANDE':3,'HMR':1,'CANDC':3,'CANDE':3,'ZP':1,'SWAP':2,'CSWAP':3,'CREDIT':1}
    def mapped(o):
        n=opn.get(o[0],0)
        return (o[0],)+tuple(mapping[t]for t in o[1:n+1])+o[n+1:]
    return [mapped(o)for o in ops]
def renaming(src,dst):
    assert len(set(src))==len(set(dst))==len(src)==len(dst)
    rest=lambda s:[i for i in range(35)if i not in s]
    return dict(zip(src+rest(src),dst+rest(dst)))
def front():
    c=Tape(35);c.tag('NORM')
    f=norm_fwd_q35(c,X)
    # Remove the complemented T from the signed-angle control. Trial5
    # uses unsigned controls and has no fixed global shift.
    i,= [i for i,o in enumerate(c.ops) if o[0]=='ZP']
    q=c.ops[i][1]
    assert c.ops[i-1][:2]==c.ops[i+1][:2]==('X',q)
    c.ops[i-1:i+2]=[('ZP',q,1<<61,None)]
    t=len(c.ops)
    c.tag('ROOT5');root.st_root(c,X,5)
    c.tag('CENTRE5');root.st_centre(c,X,5)
    direct=c.ops[:]
    undo=c.rev(c.ops[t:])
    c.ops=[]
    c.tag('NORM_R');norm_rev_q35(c,X,f)
    undo+=c.ops
    perm=renaming(X+f,X+F)
    return c,remap(direct,perm),remap(undo,perm)
def mc(c,controls,t):
    cs=list(controls);n=len(cs)
    if n==0:c.x(t);return
    if n==1:c.cx(cs[0],t);return
    if n==2:c.ccx(cs[0],cs[1],t);return
    spare=[q for q in c.free if q not in cs and q!=t]
    if len(spare)>=n-2:
        v=spare[:n-2]
        c.ccx(cs[0],cs[1],v[0])
        for i in range(2,n-1):c.ccx(cs[i],v[i-2],v[i-1])
        c.ccx(cs[-1],v[-1],t)
        for i in reversed(range(2,n-1)):c.ccx(cs[i],v[i-2],v[i-1])
        c.ccx(cs[0],cs[1],v[0])
    else:
        v=[w for w in range(35)if w not in cs and w!=t]
        assert len(v)>=n-2
        for _ in range(2):
            c.ccx(cs[-1],v[n-3],t)
            for i in range(n-2,1,-1):c.ccx(cs[i],v[i-2],v[i-1])
            c.ccx(cs[0],cs[1],v[0])
            for i in range(2,n-1):c.ccx(cs[i],v[i-2],v[i-1])
def match(c,bits,v,target):
    neg=[w for i,w in enumerate(bits)if not(v>>i&1)]
    c.flip(neg);mc(c,bits,target);c.flip(neg)
def toggle(c,controls,val,targets):
    if not val:return
    q=[w for i,w in enumerate(targets)if val>>i&1]
    for w in q[1:]:c.cx(q[0],w)
    mc(c,controls,q[0])
    for w in q[1:]:c.cx(q[0],w)
def shift(c,U):
    # Compute h modulo 4 from u_hi = (2P>>14) mod 256. At most
    # two thresholds of 2d can be crossed in a 256-point window.
    y=U[14:22];s=c.alloc(2)
    c.x(y[-1])
    qgate=c.alloc()[0]
    lookup={}
    for v in range(32):
        d=65+2*v
        h=8064//(2*d)
        match(c,V,v,qgate)
        toggle(c,[qgate],h&3,s)
        for nxt in (h+1,h+2):
            t=nxt*2*d-8064
            if t>=256:continue
            val=(nxt^(nxt-1))&3
            # Integer t is even. Split [t,255] into dyadic subintervals.
            while t<256:
                cnt=(t&-t)
                j=cnt.bit_length()-1
                neg=[y[i]for i in range(j,8)if not (t>>i&1)]
                c.flip(neg);toggle(c,[qgate]+y[j:],val,s);c.flip(neg)
                t+=cnt
        match(c,V,v,qgate)
        for hh in range(h,8320//(2*d)+1):
            key=v+32*(hh&3)
            val=(-d*(2*hh+1))&255
            if key in lookup:assert lookup[key]==val
            lookup[key]=val
    c.free_([qgate])
    c.x(y[-1]);c.flip(s)
    # Rotate the byte by the selected residue constant. Its low bit
    # is always one, so only 7 bits depend on the high input.
    for i in range(7,-1,-1):
        m=c.alloc()[0]
        if i==0:c.x(m)
        else:
            truth=[(lookup.get(z^96,0)>>i)&1 for z in range(128)]
            for j in range(7):
                for a in range(128):
                    if a>>j&1:truth[a]^=truth[a^(1<<j)]
            for a,b in enumerate(truth):
                if b:mc(c,[w for j,w in enumerate(V+s)if a>>j&1],m)
        if i==7:pass
        # The carry logic uses no bits of q or s as data targets.
        start=len(c.ops)
        for j in range(7,i-1,-1):mc(c,[m]+y[i:j],y[j])
        if i==0:c.x(m)
        else:
            for a,b in enumerate(truth):
                if b:mc(c,[w for j,w in enumerate(V+s)if a>>j&1],m)
        c.free_([m])
    return U+s
def main5(c,U):
    c.tag('HEAD5')
    if FAST:
        from head5 import direct
        reg=direct(c,U,V)
    else:
        reg=shift(c,U)
    c.tag('MAIN5')
    src=[ONE]+V+[ONE]
    # shift() already produced the residual *after* column 14.
    for t in range(14 if FAST else 13,-1,-1):
        if FAST and t==0:c.reclaim([U[0]])
        row(c,reg[t+8],src,reg[t:t+8])
    c.tag('TAIL5')
    for j in range(1,6):
        s=reg[8-j]
        if j==2:ref=s
        low=int(j==5)
        win=reg[low:8-j];sub=src[j+low:]
        for w in win:c.xor(w,ONE,s)
        if j==3:
            a,b=src[j-2],src[j-1]
            c.xor(s,a,ref);plus(c,[a]+sub,[b]+win,s)
            c.xor(s,a,ref);c.xor(b,s,ref)
        else:
            if j==2:c.x(s)
            plus(c,sub,win,s if j<=2 else src[j+low-1])
            if j==2:c.x(s)
        for w in win:c.xor(w,ONE,s)
    return reg
def mapping():
    # Relations between high digits Y and q. Include continuous values
    # between the exact endpoints of each normalized integer cell.
    # A direct integer bound +/- 8 units covers the final rounding.
    import math
    pre={}
    for q in range(32,64):
        lo=(q*32)**2
        hi=((q+1)*32)**2-1
        smallest=max(32,int((2**36/math.sqrt(hi)-8)//(1<<20)))
        largest=min(63,int((2**36/math.sqrt(lo)+8)//(1<<20)))
        for j in range(smallest,largest+1):
            # One possible Y20,Y21 remainder for these high bits.
            key=(q&3)|((j&3)<<2)
            v=(q>>2)&7; o=(j>>2)&7
            d=pre.setdefault(key,{})
            if v in d and d[v]!=o or o in d.values() and d.get(v)!=o:
                raise ValueError(('incompatible interval',key,q,j,d))
            d[v]=o
    return pre
def recode(c,reg):
    if FAST:
        from head5 import endpoint
        return endpoint(c,reg,V,mapping())
    c.flip(reg[2:]);word=reg[2:]+V[2:]
    keyw=V[:2]+reg[22:24]
    for key,d in mapping().items():
        perm=dict(d)
        # Close open paths into cycles without disturbing unused fixed points.
        for a in list(d):
            if a in d.values():continue
            t=a
            while t in d:t=d[t]
            perm[t]=a
        seen=set()
        label=c.alloc()[0]
        match(c,keyw,key,label)
        def swap(a,b):
            path=[a]
            for j in range(3):
                if (a^b)>>j&1:path.append(path[-1]^(1<<j))
            pairs=list(zip(path,path[1:]))
            for k,l in pairs+pairs[:-1][::-1]:
                j=(k^l).bit_length()-1
                q=[w for i,w in enumerate(V[2:])if i!=j]
                neg=[w for i,w in enumerate(V[2:])if i!=j and not(k>>i&1)]
                c.flip(neg);mc(c,[label]+q,V[2+j]);c.flip(neg)
        for a in perm:
            if a in seen:continue
            seen.add(a);t=perm[a]
            while t!=a:
                swap(a,t);seen.add(t);t=perm[t]
        match(c,keyw,key,label)
        c.free_([label])
    return word

def middle():
    import route5
    c=blank(D+V+F)
    c.tag('SCALE')
    # k8: XOR 1. k9: XOR 3. Keep all four scale bits until NORM runs back.
    c.cx(F[3],D[0]);c.ccx(F[3],F[0],D[1])
    scale=c.ops[:];c.ops=[]
    div=divider5.emit(34)
    perm=renaming(divider5.D+divider5.V+divider5.F+[34],D+V+F)
    div_in=remap(div.ops,perm);div_out=remap(div.rev(div.ops),perm)
    c.nbits=div.nbits
    c.tag('ACTIVATE')
    lo=c.alloc()[0]
    reg=main5(c,[lo]+D)
    main_in=c.ops[:]
    main_out=c.rev(main_in)
    c.tag('RECODE');p=len(c.ops)
    word=recode(c,reg);re=c.ops[p:]
    assert len(c.free)==2
    c.tag('ROUTE');p=len(c.ops)
    h,a,b=F[3],F[0],F[1]
    t=word[0]
    c.xor(t,a,b);c.ccx(a,h,t)
    c.zp(t,theta[0])
    c.ccx(a,h,t);c.xor(t,a,b)
    ob=dict(mask=[False]*33,angles=theta,add_t=False)
    k9=route5.route(c,F,word,ob)
    c.zp(k9,1<<62)
    c.and_erase(h,a,k9)
    route=c.ops[p:]
    chunks=[('scale',scale),('div2',div_in),('main',main_in),('recode',re),('route',route),
            ('undo_recode',c.mirror(re)),('undo_main',main_out),('undo_div2',div_out),('undo_scale',c.mirror(scale))]
    c.ops=sum((v for _,v in chunks),[])
    return c,chunks,reg,word
def build_all():
    f,fw,rev=front()
    c,chunks,reg,word=middle()
    # The two parts allocate independent measurement registers.
    # Lower both sides of the inserts together so all beta IDs stay unique.
    f.ops=fw+rev
    ff=K.kmx_text(f,X)
    ww=K.kmx_text(c,X)
    body=ww.splitlines()[23:]
    fo=ff.splitlines()[23:]
    s=copy.copy(f);s.ops=fw
    cut=len(K.kmx_text(s,X).splitlines())-23
    off=max([int(n) for n in re.findall(r'\bb(\d+)\b',ff)]+[-1])+1
    body=[re.sub(r'\bb(\d+)\b',lambda m:'b'+str(int(m[1])+off),ln)for ln in body]
    combined='\n'.join(ff.splitlines()[:23]+fo[:cut]+body+fo[cut:])+'\n'
    assert max(map(int,re.findall(r'\bq(\d+)\b',combined)))==34
    m1=23+cut;m2=m1+len(body)
    for name,part in [('pre',fo[:cut]),('middle',body),('post',fo[cut:])]:
        (out/(name+'.kmx')).write_text('\n'.join(part)+'\n',encoding='ascii')
    (out/'wings.kmx').write_text(combined,encoding='ascii')
    stats={k:c.toffolis_exp(v)for k,v in chunks}
    stats.update(before=f.toffolis_exp(fw),after=f.toffolis_exp(rev))
    print('stages',stats,'sum',sum(stats.values()),'ops',len(combined.splitlines())-23,flush=True)
    (out/'wings.json').write_text(json.dumps(dict(costs=stats,expected=sum(stats.values()),header=23,
                cut1=m1,cut2=m2,KMB_insert_lsb_D=D,reg=reg,word=word),indent=2)+'\n')
    return f,fw,rev,c,chunks,reg,word
def test(limit):
    from audit import parity_alias
    from exception import offset
    from router import observable
    from numeric import reference
    f,fw,rev,c,chunks,reg,word=build_all()
    raw=np.load(arch/'reciprocal/state5.npy',mmap_mode='r')
    assert hashlib.sha256(raw).hexdigest()==json.loads((arch/'reciprocal/check5.json').read_bytes())['data_sha256']
    count=0;worst=0;minimum=1<<65
    for i in range(0,limit,65536):
        n=min(65536,limit-i)
        x=np.arange(i+1,i+1+n,dtype=np.int64)
        if limit<3133452 and n>256:
            x[256:]=np.random.default_rng(i+233).integers(1,3133453,n-256)
        code,p,q,k,y,R=raw[x-1].astype(np.int64).T
        pairD=code^np.where(k==9,3,k==8)
        sim=K.Sim(n,35,seed=i+300)
        sim.set_word(X,x)
        init=sim.q.copy()
        def ck(tag,v,t):
            ids=np.flatnonzero(v!=t)
            if ids.size:
                print(tag,ids.size,'failures',[(int(x[j]),int(v[j]),int(t[j]))for j in ids[:7]],flush=True)
                raise ValueError(tag)
        sim.run(fw)
        gn=x<<(2*k)
        for j,a in enumerate((4194301,1527887,1600561),1):gn[x==j]=a
        ck('norm F',sim.get_word(F),k)
        ck('q',sim.get_word(V),q&31)
        ck('delta',sim.get_word(X[:17],True),gn-(q*32+16)**2)
        assert not sim.q[26:].any()
        front_state=sim.q.copy();bf=sim.bits;sim.bits={}
        sim.q[:17]=False
        sim.set_word(D,pairD)
        mid_state=sim.q.copy()
        for part,ops in chunks:
            if part=='route':rr=sim.q.copy()
            sim.run(ops)
            if part=='scale':ck('D_code',sim.get_word(D,True),code)
            if part=='div2':ck('P',sim.get_word(D,True),p)
            if part=='main':
                ck('low y',sim.get_word(reg[2:])^((1<<22)-1),y&((1<<22)-1))
                ck('low rest',sim.get_word(reg[:2]),R&3)
            if part=='recode':ck('recode Y',sim.get_word(word),y&((1<<25)-1))
            if part=='route':
                for w0 in range(35):ck('route restore '+str(w0),sim.q[w0],rr[w0])
        assert np.array_equal(sim.q,mid_state)
        sim.bits=bf;sim.q[:]=front_state
        sim.run(rev)
        assert np.array_equal(sim.q,init)
        w=observable(y,k)^(((1^(y>>5)^(y>>6)^(y>>13)^(y>>14))&(k==9))<<11)
        w^=(parity_alias(y,1158,0)&(k==9))<<11
        expected=offset(x).astype(np.uint64)<<61
        for bit in range(36):
            ang=theta[bit]if bit<33 else 1<<(28+bit)
            expected+=((w>>bit)&1).astype(np.uint64)*np.uint64(ang)
        actual=sim.ang+(sim.sign.astype(np.uint64)<<63)
        ck('phase error in eighths',(actual-expected)>>61,np.zeros(n,np.uint64))
        ck('phase',actual,expected)
        target,tol=reference(x)
        margin=tol-np.abs((actual-target).view(np.int64));assert int(margin.min())>0
        if margin.min()<minimum:minimum=int(margin.min());worst=int(x[margin.argmin()])
        count+=n
        if i==0:print('first batch ok',n,flush=True)
    res=dict(count=count,sample=limit<3133452,margin=minimum,worst=worst,angle_errors=0,dirty=0)
    print(res)
    (out/('wings_test_'+str(limit)+'.json')).write_text(json.dumps(res,indent=2)+'\n')
FAST='--fast' in sys.argv
if __name__=='__main__':
    args=[w for w in sys.argv[1:]if w!='--fast']
    if FAST:
        out=here/'fast'
        out.mkdir(exist_ok=True)
    test(int(args[0])if args else 3133452)

# ---- 1

