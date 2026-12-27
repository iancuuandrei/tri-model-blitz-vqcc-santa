"""SPDX-License-Identifier: Apache-2.0
Two-zone reversible DD correction at 36 wires. The low word has two guard bits.
Each correction row is an affine basis change, one narrow addition, then its inverse basis.
"""
import json,sys,os
from pathlib import Path
import numpy as np
from div12_dd_q36 import K,A,NW,_reclaim,apply_c1_patches
from bool_opt import _mcx_dirty_k
from main_m7_q36_v2 import C1
from round_pack import features
ROOT=Path(__file__).resolve().parent

def correction(cfg):
    T,M,B,free=features(2,cfg['hi'])
    for k,v in cfg['coef'].items():B+=v*free[k]
    vals=np.array(cfg['vals'])[(T+4096)>>(13-cfg['hi'])]
    for tag,diff in cfg.get('exc',[]):vals[((T+4096)>>(13-len(tag)))==int(tag,2)]+=diff
    return (B+vals)>>2,vals

def bits(mask):
    while mask:
        l=mask&-mask
        yield l.bit_length()-1
        mask^=l

def linforms(x,y,n):
    """Simultaneous affine interpolation of the specified rows over GF(2)."""
    base={}
    for t,out in zip(x,y):
        a,b=int(t)|(1<<n),int(out)
        while a:
            j=a.bit_length()-1
            if j not in base:base[j]=(a,b);break
            c,d=base[j];a^=c;b^=d
        if not a and b:return None
    sol={}
    for j in sorted(base):
        a,b=base[j]
        for k in bits(a^(1<<j)):b^=sol.get(k,0)
        if b:sol[j]=b
    return sol
def choose_tree(x,y,n):
    f=linforms(x,y,n)
    if f is not None:return ('leaf',f)
    best=None
    for j in range(n):
        test=((x>>j)&1).astype(bool)
        if not test.any() or test.all():continue
        score=0
        for b in (test,~test):
            count=np.bincount(y[b])
            score+=int(count.max())+0.001*min(int(b.sum()),len(x)//2)
            if np.count_nonzero(count)==1:score+=0.5*len(x)
        if best is None or score>best[0]:best=(score,j,test)
    assert best is not None
    _,j,m=best
    return (j,choose_tree(x[~m],y[~m],n),choose_tree(x[m]^(1<<j),y[m],n))
def reduce_support(x,y,n):
    # Drop a column only when no two legal inputs then disagree.
    ids=list(range(n));x=x.astype('i8')
    for j in reversed(range(n)):
        a=x&~(1<<j)
        order=np.argsort(a)
        if not np.any((np.diff(a[order])==0)&(np.diff(y[order])!=0)):
            ids.remove(j);x=a
    _,ix=np.unique(x,return_index=True)
    t=np.zeros(len(ix),'i8')
    for p,j in enumerate(ids):t|=((x[ix]>>j)&1)<<p
    return ids,t,y[ix]
def table_net(x,y,n,clean=3):
    ids,t,yy=reduce_support(x,y,n)
    assert np.array_equal(np.unique(x).size,np.unique(x*(1<<8)+y).size)
    import davio_fit
    return ids,davio_fit.solve(t,yy,len(ids),clean)
def emit_net(c,net,ins,outs,dirty):
    ids,tree=net;ws=[ins[i] for i in ids]
    def branch(tr,prefix):
        if tr[0]=='leaf':
            # Group equal output masks. All forms left at this leaf are affine.
            forms={}
            for ix,mask in tr[1].items():forms.setdefault(mask,[]).append(ix)
            for mask,run in forms.items():
                dest=[outs[i] for i in bits(mask)]
                if not dest:continue
                if not prefix:
                    for w in dest:
                        for i in run:
                            if i==len(ws):c.x(w)
                            else:c.cx(ws[i],w)
                    continue
                invert=len(ws) in run
                variables=[ws[i] for i in run if i!=len(ws)]
                # A literal fixed on this branch is a constant when the prefix fires.
                for w in list(variables):
                    if w in prefix:invert=not invert;variables.remove(w)
                if not variables and not invert:continue
                ls=list(prefix)
                if variables:
                    piv=variables[0]
                    for w in variables[1:]:c.cx(w,piv)
                    if invert:c.x(piv)
                    ls.append(piv)
                for w in dest[1:]:c.cx(dest[0],w)
                _mcx_dirty_k(c,ls,dest[0],[w for w in dirty if w not in ls and w not in dest])
                for w in reversed(dest[1:]):c.cx(dest[0],w)
                if variables:
                    if invert:c.x(piv)
                    for w in reversed(variables[1:]):c.cx(w,piv)
            return
        if tr[0]=='xor':
            _,j,inv,a,b=tr;w=ws[j]
            branch(a,prefix)
            if inv:c.x(w)
            if len(prefix)==1 and c.live<c.cap:
                t=c.and_compute(prefix[0],w)
                branch(b,[t]);c.and_erase(prefix[0],w,t)
            else:branch(b,prefix+[w])
            if inv:c.x(w)
            return
        j,a,b=tr;w=ws[j]
        # At a split combine the prefix and literal once, then switch to its sibling for free.
        if len(prefix)==1 and c.live<c.cap:
            t=c.and_compute(prefix[0],w)
            branch(b,[t]);c.cx(prefix[0],t);branch(a,[t]);c.cx(prefix[0],t)
            c.and_erase(prefix[0],w,t)
        else:
            c.x(w);branch(a,prefix+[w]);c.x(w)
            branch(b,prefix+[w])
    branch(tree,[])
def retire(c,ws,rebuild):
    """HMR now, recover the original bit on the reverse sweep, then repay its phase."""
    bid=len(c.blocks);c.blocks[bid]=None;c.ops.append(('BBEG',bid))
    mb=[c.hmr(w) for w in ws];c.free_(ws)
    c.ops.append(('BEND',bid))
    save=c.ops,c.live,list(c.free)
    c.ops=[]
    for w in ws:_reclaim(c,w)
    rebuild()
    for w,m in zip(ws,mb):c.z(w,m)
    c.blocks[bid]=c.ops
    c.ops,c.live,c.free=save
def row_masks(cfg):
    """Partition weighted linear forms into independent addition rows."""
    bysign={1:[[] for i in range(9)],-1:[[] for i in range(9)]}
    def add(mask,v):
        for j in bits(abs(v)&511):bysign[1 if v>0 else -1][j].append(mask)
    for i in range(1,12):add((1<<i)^4096,3<<(i-1))
    for i in range(12):
        for j in range(i+1,12):
            if i+j>=13:add((1<<i)^(1<<j),-(3<<(i+j-13)))
    for k,v in cfg['coef'].items():
        if k=='raw0':add(1,v)
        else:
            js=list(map(int,k.split('.')))
            add(sum(1<<j for j in js)^(4096 if len(js)==1 else 0),v*(1 if len(js)==1 else -1))
    out=[]
    for sign,cols in bysign.items():
        while any(cols):
            piv={};row=[None]*10
            start=next(i for i,ls in enumerate(cols) if ls)
            for j in [start,9]+list(range(start+1,9)):
                col=cols[start if j==9 else j]
                for f in list(col):
                    a=f
                    while a:
                        p=a.bit_length()-1
                        if p not in piv:piv[p]=a;break
                        a^=piv[p]
                    if a:
                        row[j]=f;col.remove(f);break
            out.append((sign,row))
    return out
def linearize(c,wires,forms):
    # Maintain a representation of each requested form in the current wire basis.
    rows=list(forms);used=set();ops=[];src=[]
    for i,r in enumerate(rows):
        if r is None:src.append(None);continue
        p=next(j for j in bits(r) if j not in used)
        used.add(p);src.append(wires[p])
        for j in bits(r^(1<<p)):
            c.cx(wires[j],wires[p]);ops.append((wires[j],wires[p]))
        for z in range(i+1,len(rows)):
            if rows[z] is not None and rows[z]&(1<<p):rows[z]^=r^(1<<p)
    return src,ops
def apply_rows(c,rows,T,R,guard=False):
    for sign,row in rows:
        nz=[i for i in range(len(R)) if row[i] is not None]
        if not nz:continue
        first=min(nz);w=R[first:]
        forms=row[first:len(R)]+[row[9]]
        a,ops=linearize(c,T,forms)
        if sign<0:
            for q in w:c.x(q)
        if guard:A.add_gidney(c,a[:-1],w,a[-1])
        else:
            assert NW.feasible(a[:-1],w,a[-1],c.cap-c.live),(len(w),c.live,c.cap)
            NW.block(c,a[:-1],w,a[-1])
        if sign<0:
            for q in w:c.x(q)
        for i,j in reversed(ops):c.cx(i,j)
def offset_net(vals,lo,width):
    x=np.arange(8192,dtype='i8')
    f=(vals>>lo)&((1<<width)-1)
    # High-order bits first to favour runs of equal values.
    key=sum(((x>>j)&1)<<(12-j) for j in range(13))
    return table_net(key,f,13,5-width)
def offset(c,T,net,outs,dirty):
    c.x(T[12]);emit_net(c,net,list(reversed(T)),outs,dirty);c.x(T[12])
def carry_net(T,L,C,bit):
    # T is the high part at the exact moment when the indicated carry is needed.
    M=np.where(T<0,~T,T)&4095
    k=((T<0).astype('i8')<<12)|((C&1)<<13)
    for j in range(6):k|=((L>>(5-j))&1)<<(14+j)
    k|=sum(((M>>j)&1)<<(11-j) for j in range(12))
    y=(C>>bit)&3
    # Greedy support on a projected table; preserve injectivity of the true correction.
    # Compact to exact distinct legal rows first.
    for use in (6,7,8,9,10,11,12):
        for low in (1,2,3,4,5,6):
            key=(k&((1<<use)-1))|((k>>12)&((1<<(low+2))-1))<<use
            z=np.unique(key*4+y)
            if np.any((z[:-1]>>2)==(z[1:]>>2)):continue
            ids,tree=table_net(z>>2,z&3,use+2+low)
            order=list(range(use))+list(range(12,14+low))
            return ([order[i] for i in ids],tree)
    raise RuntimeError('carry is ambiguous')
def apply_carry(c,T,L,c0,net,targets,v):
    for w in T[:12]:c.cx(T[12],w)
    emit_net(c,net,list(reversed(T[:12]))+[T[12],c0]+list(reversed(L)),targets,v+L+T[:4])
    for w in reversed(T[:12]):c.cx(T[12],w)
def carry_tables(h,P):
    P=np.asarray(P,dtype='i8')
    H=h[(P+(1<<18))>>6]
    T=P>>6;L=(P+H)&63;C=((P&63)+H)>>6
    assert C.min()>=0 and C.max()<32,(C.min(),C.max())
    assert np.array_equal(T<0,T+C<0)
    T1=T+(C&~7);T2=T+C
    return [carry_net(t,L,C,b) for t,b in ((T,3),(T1,3),(T1,1),(T2,1))]
def st_h1(c,P19,v,s3,f9,cfg,P):
    assert cfg['g']==2 and c.live==30
    h,vals=correction(cfg)
    assert h[4095]==0
    nets=carry_tables(h,P)
    L=P19[:6];T=P19[6:]
    g=c.alloc(2);c0=c.alloc(1)[0]
    dirty=v+s3+[f9]
    c.tag('LOW')
    net=offset_net(vals,0,2);rows=row_masks(cfg)
    offset(c,T,net,g,dirty)
    apply_rows(c,rows,T,g+L+[c0])
    def reb():
        offset(c,T,net,g,dirty)
        apply_rows(c,rows,T,g,True)
    retire(c,g,reb)
    c.tag('BIAS')
    R=L+[c0]
    for lo,width in ((2,3),(5,4)):
        n=offset_net(vals,lo,width)
        targets=c.alloc(width)
        def compute():offset(c,T,n,targets,dirty)
        compute()
        if width==4:C1.c1_add(c,targets,R[lo-2:],None)
        else:NW.block(c,targets,R[lo-2:],None)
        retire(c,targets,compute)
    for start,pre,post in ((3,nets[0],nets[1]),(1,nets[2],nets[3])):
        c.tag(f'CARRY_{start}')
        targets=c.alloc(2)
        apply_carry(c,T,L,c0,pre,targets,v)
        if start==3:NW.block(c,targets,T[3:12],None)
        else:NW.block(c,[c0]+targets,T[:12],None)
        retire(c,targets,lambda:apply_carry(c,T,L,c0,post,targets,v))
    c.cx(T[0],c0)
    if cfg['spec']['parity']:c.x(c0)
    return [c0]+L+T
def test(cfg):
    apply_c1_patches()
    c=K.Circ(n_fixed=30);c.cap=36;c.narrow=True;c.blocks={}
    v=list(range(7));s=list(range(7,10));f9=10;P19=list(range(11,30))
    P=np.unique(np.load(ROOT/'frontend_5.npz')['P']).astype('i8')
    U=st_h1(c,P19,v,s,f9,cfg,P)
    assert c.peak==36 and c.next==36 and c.live==31
    mir=K.Circ.mirror_blocks(c.ops,c.blocks)
    print(c.stage_counts(),c.toffolis_exp(),c.toffolis_exp(mir),len(c.ops),len(mir),flush=True)
    h,vals=correction(cfg)
    for seed in (1,3):
        data=P[::71] if seed==1 else P[::137]
        sim=K.Sim(len(data),36,seed=seed)
        sim.set_word(P19,data&((1<<19)-1))
        sim.set_word(v,data&127);sim.set_word(s,(data>>7)&7);sim.set_word([f9],(data>>10)&1)
        orig=sim.q.copy()
        ref=2*(data+h[(data+(1<<18))>>6])+(((data>>6)^cfg['spec']['parity'])&1)
        sim.run(c.ops)
        got=sim.get_word(U,signed=True)
        j=np.flatnonzero(got!=ref)
        print('H1 mismatches',len(j),np.c_[data[j[:10]],got[j[:10]],ref[j[:10]]],flush=True)
        assert not len(j)
        sim.run(mir)
        print('undo errors',np.sum(sim.q!=orig),np.sum(sim.sign),flush=True)
        assert np.array_equal(sim.q,orig) and not sim.sign.any()
if __name__=='__main__':test(json.loads(Path(sys.argv[1]).read_text()))
