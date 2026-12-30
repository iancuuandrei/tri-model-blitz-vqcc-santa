# SPDX-License-Identifier: Apache-2.0
"""A reversible, bounded-width permutation of the paired quotient tape.
No external support, pivot or orientation. Complete order reversal on the
word reference, physical network for gaps 1/2 and trailing zero pairs.
"""
from paired_gates import *
from double35 import expose
from unified import rem

def reverse_blocks(t):
    M,N=t.shape;off=np.zeros(N,np.int32);blocks=[]
    for i in range(0,M,2):
        ix=np.flatnonzero(off==i)
        if not len(ix):continue
        for ell,v in groups(first(t[i:,ix])):
            if ell==M-i:continue
            u=ix[v];length=2*ell+2
            assert length<=M-i
            blocks.append((i,length,u));off[u]=i+length
    target=np.zeros_like(t)
    for i,n,u in blocks:
        pos=off[u]-i-n
        for start,v in groups(pos):
            ix=u[v]
            target[start:start+n,ix]=t[i:i+n,ix]
    return target,off//2

def compact_and(s,controls,dst):
    # At most 13 controls. The late flags use a checkpoint on six.
    def ladder(ops,out):
        r=ops[0];stack=[]
        for x in ops[1:-1]:
            q=s.alloc(1);s.ccx(r,x,q);stack.append((q,r,x));r=q
        s.ccx(r,ops[-1],out)
        for q,a,b in reversed(stack):
            m=s.hmr(q);s.pay_cz(m[0],a,b);s.settle(m)
    if len(controls)-2<=len(s.spare):
        ladder(controls,dst);return
    q=s.alloc(1)
    ladder(controls[:6],q);ladder([q]+controls[6:],dst)
    ladder(controls[:6],q);s.release(q)
def testword(s,w,dst,negative=None,positive=None):
    assert (negative is None) or (positive is None)
    a=w if negative is None else w+[negative]
    for i in a:s.x(i)
    compact_and(s,a if positive is None else a+[positive],dst)
    for i in a:s.x(i)
def tags(s,words,h,old=None):
    back=old is not None
    f=old if back else []
    for i in (range(34,-1,-1) if back else range(35)):
        if not back and i<34:f.append(s.alloc(1))
        a,b=words[2*i:2*i+2];t=s.alloc(1)
        prev=f[i-1] if i else None
        testword(s,a,t,negative=prev)
        def flip():
            if i>=34:return
            s.cx(t,f[i]);testword(s,b,f[i],positive=t)
        if not back:flip()
        # t xor f_i is the indicator that both words are inactive.
        # The suffix XOR telescopes to the number of padded pairs.
        delta=(35-i)^(34-i)
        for j,q in enumerate(h):
            if (delta>>j)&1:
                s.cx(t,q)
                if i<34:s.cx(f[i],q)
        if back:flip()
        testword(s,a,t,negative=prev);s.release(t)
        if back and i<34:s.release(f[i])
    return f
def permute(s,words):
    start=s.t_count();h=s.alloc(6)
    f=tags(s,words,h)
    controls=s.t_count()
    blocks=[words[2*i]+words[2*i+1] for i in range(35)]
    for i,k in enumerate(f):cswap(s,k,blocks[i],blocks[i+1])
    for i in range(17):
        s.swap(blocks[i],blocks[34-i])
        s.swap([f[i]],[f[33-i]])
    end=s.alloc(1);q=f+[end]
    # The start flag of a two-pair block reverses at 33-i, not 34-i.
    # All public rotation strides are coprime to 35.
    t=s.t_count()
    for b,a in enumerate(h):
        path=[(i<<b)%35 for i in range(35)]
        assert len(set(path))==35
        for i,j in zip(path,path[1:]):
            cswap(s,a,blocks[i]+[q[i]],blocks[j]+[q[j]])
    price=s.t_count()
    s.release(end)
    tags(s,words,h,f)
    s.release(h);s.check_clean()
    assert price-t==6*34*25 and t-controls==34*24
    return dict(control=controls-start,swap=t-controls,rotate=price-t,
                clean=s.t_count()-price,T=s.t_count()-start)
def run(t,r):
    n=len(t);regs=[list(range(12*i,12*(i+1))) for i in range(70)]
    s=g.ExactGateSim(pack(t.T),n,49,840)
    before=s.v.copy();cost=permute(s,regs);equal(s,regs,r.T)
    mid=s.next_mid;ops=s.ops.copy();a=s.t_count()
    phase=ag.phase_probe(s,840);after=s.ops.copy()
    assert permute(s,regs)==cost
    rec=ag.measurement(s,before,phase,ops,mid,n,a,s.t_count()-a,after)
    rec.update(input_sha=sha(t),output_sha=sha(r),cost=cost)
    print('VERIFIED',n,rec['peak_Q'],a,cost,rec['sign_lane_pairs'],flush=True)
    return rec
def artificial():
    # Arbitrary zero second halves, including immediately before an actual stop.
    rng=np.random.default_rng(954)
    jobs=[]
    for m in range(36):
        for i in range(-1,m-1 if m>=2 else 0):
            t=blank(70,4);t[:2*m]=rng.integers(1,4096,size=(2*m,4))
            if i>=0:
                t[2*i]=0;t[2*i+2,:3]=0;t[2*i+3,1:]=0
            jobs.append(t)
    for m in range(2,36):
        v=blank(70,4)
        v[:2*m]=rng.integers(1,4096,size=(2*m,4))
        for i in range(0,m-1,2):
            v[2*i]=0;v[2*i+2]=0;v[2*i+3,2:]=0
        jobs.append(v)
    t=np.hstack(jobs);r,_=reverse_blocks(t)
    eq(reverse_blocks(r)[0],t)
    return run(t.T.astype(np.uint16),r.T.astype(np.uint16))

def check_output(s,A,B,P,deg):
    # W=P/f is the actual raw transfer. In exterior variable X, V P=1 mod D.
    for k,i in groups(deg):
        if not k:
            assert not s[:,i].any();continue
        f=A[:k+1,i];p=P[:k,i]
        eq(series(f,s[:,i],70),cut(p,70))
        V=B[:k,i][::-1];D=f[::-1];N=p[::-1]
        z=rem(prod(V,N),D)
        assert (z[0]==1).all() and not z[1:].any()
def main():
    check7();fast='--fast' in sys.argv
    rows={};tt=[];rr=[]
    art=artificial()
    for name in ('historical','directed','weighted'):
        src=data6()[COHORTS[name]]
        if fast and name=='weighted':src=src[-256:]
        hh=Hs('tape','reversal','denominator','numerator','supported_tape','supported_reversal')
        count=0
        for pos,s in pieces(src,4096):
            t,m=paired(s[:70],Counter());r,mm=reverse_blocks(t)
            eq(mm,m);eq(reverse_blocks(r)[0],t)
            a,b,k,ok,j=normal(t)
            v,p,k2,ok2,j2=normal(r)
            eq(a,v);eq(k,k2);eq(m,k);eq(ok,ok2);eq(j,j2)
            check_output(s[:70],a,b,p,m)
            for h,u in zip(hh.values(),(t,r,a,p,t[:,ok],r[:,ok])):h.update(canonical_bytes(u))
            count+=pop(ok);tt.append(t[:,ok].T.astype(np.uint16));rr.append(r[:,ok].T.astype(np.uint16))
        hashes=hexes(hh)
        if not fast:
            old=read(R9/'receipts'/'double35.json')['VERIFIED']['cohorts'][name]
            assert count==old['supported'] and hashes['tape']==old['hashes']['quotients']
        rows[name]=dict(rows=len(src),linked=count,hashes=hashes,failed=0)
        print('VERIFIED',name,len(src),count,flush=True)
    measured=run(np.vstack(tt),np.vstack(rr))
    assert art['cost']==measured['cost']
    finish9('rot35',dict(cohorts=rows,physical=measured,synthetic=art,
        scope='Permutation of the paired tape measured on ordinary and double blocks. Reversed numerator and determinant tested on all word inputs.'),
        dict(missing=['extraction of paired tape','gaps of length three or greater on wires','derivative division and scan','global gates'],
              full_T=None,full_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
