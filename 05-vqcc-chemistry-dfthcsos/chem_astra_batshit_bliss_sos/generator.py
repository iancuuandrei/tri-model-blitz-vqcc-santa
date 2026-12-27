# SPDX-License-Identifier: Apache-2.0
"""Full-XOR compiler for 1,219 addresses and 9..13-bit signed charts.
Split ANF into 4 low and 7 high bits. Schedule two high windows.
Every borrowed control comes from selection or clean scratch. No circuit inputs.
"""
from pathlib import Path
import numpy as np,sys,json,ctypes as ct
from specialize import specialize
from strict.inherited.group import bits,add,span,solve,mul
def anf(t):
    x=t.copy()
    k=1
    while k<len(t):
        for j in range(k,len(t),k*2):x[j:j+k]^=x[j-k:min(j,len(t)-k)]
        k*=2
    return x
def components(y,d):
    S={};low=[];high=[]
    for j in range(d):
        v=(y>>(j*15))&32767
        z=add(S,v,1<<len(S))
        if z is None:
            low.append(v)
            high.append(0)
        z=solve(S,v)
        for k in bits(z):high[k]|=1<<j
    assert y==sum(mul(sum(((v>>i)&1)<<j for j,v in enumerate(high)),low)<<(15*i) for i in range(d))
    return list(zip(low,high))
def prod(a,b,c=0,d=0):
    return sum(((a if ((b>>j)&1) else 0)^(c if ((d>>j)&1) else 0))<<(j*15) for j in bits(b|d))
def capsolve(targets,prior,d):
    # Project out early high rows by recombining older outputs. Return the
    # free masks too, for a joint left-nullspace search in the quotient.
    columns=d>25
    bound=min(14 if columns else d-1,max(0,(len(prior)-4)//(d if columns else 15)))
    for k in range(bound,-1,-1):
        if not k:return 0,[0]*len(targets),[]
        m=sum(((1<<k)-1)<<(15*j) for j in range(d)) if columns else (1<<(15*k))-1
        L={};free=[]
        for i,col in enumerate(prior):
            h=add(L,col&m,1<<i)
            if h is not None:free.append(h)
        masks=[solve(L,y&m) for y in targets]
        if None not in masks:return (0 if columns else k),masks,free
    raise AssertionError
def fast_pair(X,Y,free,d):
    from ctypes import c_uint32 as u32,c_int as cint,byref
    def cols(a):
        return [sum(((a>>(15*i+j))&1)<<i for i in range(d)) for j in range(15)]
    u,v=cint(0),cint(0)
    x,y=(u32*15)(*cols(X)),(u32*15)(*cols(Y))
    f=(u32*(len(free)*15))(*(z for a in free for z in cols(a)))
    for missing in (2,1):
        ok=fn(x,f,len(free),y,f,len(free),15,d,missing,byref(u),byref(v))
        if ok==1:
            return u.value,v.value
    return 0,0
def optimize(mats,fans,d):
    pool=[];raw=[];hits=0;calls=0
    for i in range(0,len(mats),2):
        pair=mats[i:i+2]
        k,masks,free=capsolve(pair,raw,d)
        v=[(a^mul(m,raw))>>(15*k) for a,m in zip(pair,masks)]
        remain=d-k
        if len(v)==2 and 2<=remain<=16 and len(free):
            FF=free[:10]
            adj=[mul(m,raw)>>(15*k) for m in FF]
            # Pad only when needed. The bounded C++ search is heuristic.
            ax,ay=fast_pair(*v,adj,remain);calls+=1
            for t,g in enumerate([ax,ay]):
                if not g:
                    g,_=fast_pair(v[t],v[t],adj,remain);calls+=1
                y=v[t]^mul(g,adj)
                if g and len(components(y,remain))<len(components(v[t],remain)):
                    masks[t]^=mul(g,FF)
                    v[t]=y;hits+=1
        for j,a in enumerate(v):
            for m in bits(masks[j]):pool[m][-1]^=fans[i+j]
            z=components(a,remain)
            for q in range(0,len(z),2):
                l,h=z[q];l2,h2=z[q+1] if q+1<len(z) else (0,0)
                h<<=k;h2<<=k
                raw.append(prod(l,h,l2,h2))
                pool.append([l,h,l2,h2,fans[i+j]])
    for lane,orig in enumerate(mats):
        b=fans[lane]&-fans[lane]
        assert orig==mul(sum(1<<j for j,z in enumerate(pool) if z[-1]&b),raw)
    return pool,(calls,hits)

def compile_plan(d,b,path):
    width=5*b;start=11+width
    scratch=128-start-1
    assert d.shape==(1219,5)
    assert np.all((d>>(b-1))==((d>>(b-2))&1))
    # Zero extend only to the end of bank 76. ANF is triangular on every prefix.
    arr=np.zeros(16*77,dtype=np.uint64)
    for i in range(5):arr[:len(d)]|=d[:,i].astype(np.uint64)<<(b*i)
    a=anf(arr).reshape(77,16)
    assert np.array_equal(anf(a.ravel()),arr)
    pure_l=list(map(int,a[0]))
    pure_h=list(map(int,a[:,0]));pure_h[0]=0
    # Reserve one clean qubit for fanout/HMR and eleven for the low algebra.
    cut=scratch-11+6
    if cut>=63:cut+=1
    assert 32<=cut<76
    windows=[list(range(1,cut+1)),list(range(cut+1,77))]
    lanes=[i for i in range(width) if i%b!=b-1]
    fans=[(1<<i)*(3 if i%b==b-2 else 1) for i in lanes]
    job=[];stats=[]
    for H in windows:
        v=np.unpackbits(a[H,1:].copy().view(np.uint8),bitorder='little',axis=1).reshape(len(H)*15,64)
        mats=[int.from_bytes(np.packbits(v[:,i],bitorder='little').tobytes(),'little') for i in lanes]
        pool,rec=optimize(mats,fans,len(H));stats.append(rec)
        for l,h,m,g,fan in pool:
            for i in bits(l):
                for j in bits(m):pure_l[(i+1)|(j+1)]^=fan
            for i in bits(h):
                for j in bits(g):
                    label=H[i]|H[j]
                    if label<77:pure_h[label]^=fan
        job.append((H,pool))
    lines=['plan 1','sel 11',f'words 5 {b}',f'scratch {scratch}']
    def targets(fan):return ' '.join(str(11+i) for i in bits(fan))
    def cx(src,fan):
        if fan:lines.append(f'c {src} > '+targets(fan))
    def create(wires,mask,idx):
        for x in range(mask-1,0,-1):
            if (x&mask)!=x:continue
            if x in wires and (mask^x) in wires:
                lines.append(f's {idx} = {wires[x]} * {wires[mask^x]}')
                wires[mask]=idx
                return
        raise AssertionError(('unavailable',mask,wires))
    for j in bits(pure_l[0]):lines.append(f'l {11+j} ~ =')
    lo={1<<i:i for i in range(4)}
    q=start
    for i in range(1,16):
        if i not in lo:create(lo,i,q);q+=1
        cx(lo[i],pure_l[i])
    assert q==start+11
    for part,(H,pool) in enumerate(job):
        hi={1<<i:4+i for i in range(7)}
        nextwire=q
        # The second window needs some earlier products as a scaffold. Prepare
        # all pair monomials used by a missing factorization, up to 3-bit bases.
        def need(m):
            nonlocal nextwire
            if m in hi:return
            x=m&(m-1); y=m^x
            need(x)
            create(hi,m,nextwire);nextwire+=1
        for h in H:need(h);cx(hi[h],pure_h[h])
        assert nextwire<=127,(b,part,nextwire)
        def bundle(l,h):
            return sum(1<<lo[x+1] for x in bits(l)) | sum(1<<hi[H[t]] for t in bits(h))
        def fmt(m,q):return ' '.join(map(str,[q,*bits(m^(1<<q))]))
        for l,h,m,g,fan in pool:
            if not fan:continue
            # (L+G)(M+H) = LH+MG+LM+GH. The pure terms are corrected globally.
            X,Y=bundle(l,g),bundle(m,h)
            if not X&~Y:X,Y=Y,X
            x=next(bits(X&~Y));y=next(bits(Y))
            out=list(bits(fan));t=11+out[0]
            lines.append(f's {t} = {fmt(X,x)} * {fmt(Y,y)}'+(' > '+targets(fan^(1<<out[0])) if len(out)>1 else ''))
        lines.extend(f'e {i}' for i in reversed(range(q,nextwire)))
    lines.extend(f'e {i}' for i in reversed(range(start,q)))
    path.write_text('\n'.join(lines)+'\n')
    return dict(precision=b,cut=cut,mixed_products=[len(p) for _,p in job],meet_calls=sum(z[0] for z in stats),meet_improved=sum(z[1] for z in stats),ccx=sum(s.startswith('s ') for s in lines))
if __name__=='__main__':
    source,dest,bro=sys.argv[1:]
    b=int(bro)
    lib=ct.CDLL(str(Path('fast_meet.so').resolve()))
    fn=lib.hash_pairsearch
    P=ct.POINTER(ct.c_uint32);I=ct.c_int;A=ct.POINTER(I)
    fn.argtypes=[P,P,I,P,P,I,I,I,I,A,A];fn.restype=I
    out=Path(dest+'-plans');out.mkdir(exist_ok=True)
    words=np.load(source)['angle_words']
    delta=words.reshape(len(words),15,5).transpose(1,0,2).copy()
    delta[1:]^=delta[:-1]
    stats=[]
    for k,d in enumerate(delta):
        rec=compile_plan(d,b,out/f'angle_k_{k}.plan')
        rec.update(k=k);stats.append(rec);print(rec,flush=True)
    Path(dest+'.generator.json').write_text(json.dumps(stats,indent=2)+'\n')
    mod=specialize(b)
    mod.compile_folder(source,[out],dest)
