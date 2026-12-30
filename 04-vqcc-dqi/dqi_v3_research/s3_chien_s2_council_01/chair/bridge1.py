# SPDX-License-Identifier: Apache-2.0
"""At the second residue, bypass the B1 division by propagating two shears up to the final jet.
Inputs are the ones before source_to_payloads at depth 1. The first ancestor is still live.
This is isolated. The original code's emit_prefix, sequential and inverse call sites are unmodified contracts."""
from field_gate import *
from cross_move import algebra,prodK,rx,ev,div,run
ds=places()
tab=[algebra(ds,i) for i in range(7)]
d0,d1=ds[:2]
sep=d0^d1
root=M.sqrt(d1)+(1<<12)
weight=M.div(tab[0]['weights'][0],tab[0]['R0'])
top_trace=M.inv(prodK(d1^d for d in ds if d!=d1))
def cm(x,c):return M.mul(x&4095,c)^(M.mul(x>>12,c)<<12)
def cp(x,c):return prod24(x,c,d1)
def view(v,fn,out=24):
    z=[0]*out
    for i,b in enumerate(v):
        for j in bits(fn(1<<i)):z[j]^=b
    return z
def act(v,fn,out=24):
    cols=[fn(1<<i) for i in range(len(v))]
    assert len(v)==out and len(columns_inverse(cols))==out
    return view(v,fn,out)
def plus(a,b):return [x^y for x,y in zip(a,b,strict=True)]
def wtmul(x,c):return act(x,lambda y:cm(y,c))
def normal(x):return view(x,lambda y:cp(y,root))
def from_quad(x):
    aa,ab,ba,bb=[(x>>(12*i))&4095 for i in range(4)]
    v=aa^M.mul(d1,bb)^((ab^ba^bb)<<12)
    w=aa^M.mul(d0,bb)^((ab^ba^bb)<<12)
    # The first row used h_even + theta h_odd. Remove theta in the child's chart, before
    # multiplying in the distinct parent algebra. theta = X + sqrt(delta_1).
    t=M.sqrt(d1)
    ca=M.mul(t,aa)^M.mul(d1,ab)
    cb=aa^M.mul(t^1,ab)
    da=M.mul(t,ba)^M.mul(d1,bb)
    db=ba^M.mul(t^1,bb)
    correction=ca^M.mul(d0,db)^((cb^da^db)<<12)
    return v^(cm(w,weight)<<24)^(cm(correction,weight)<<48)
def from_three(x):
    aa,bb,uv=[(x>>(12*i))&4095 for i in range(3)]
    y=(aa^uv)<<12
    return (aa^M.mul(d1,bb)^y)^(cm(aa^M.mul(d0,bb)^y,weight)<<24)
QODD=tuple((a,b,from_quad(c)) for a,b,c in outer if from_quad(c))
QEVEN=tuple((a,b,from_three(c)) for a,b,c in triple if from_three(c))
def aux_check():
    for q in (1<<j for j in range(24)):
        for t in (1<<j for j in range(24)):
            target=cp(q,t)^(cm(prod24(q,t,d0),weight)<<24)
            second=cm(prod24(q,cp(t,root),d0),weight)
            for block,z in [(QODD,target^(second<<48)),(QEVEN,target)]:
                assert xor(w for a,b,w in block if a&q and b&t)==z
    print("VERIFIED cross-mapped tensors",len(QODD),len(QEVEN),flush=True)

def transpose(a):return list(map(list,zip(*a)))
def dot(a,b):return xor(M.mul(x,y) for x,y in zip(a,b,strict=True))
def mat(a,b):return [[dot(row,col) for col in transpose(b)] for row in a]
def mv(a,v):return [dot(row,v) for row in a]
def inverse(a):
    n=len(a)
    A=[row+[int(i==j) for j in range(n)] for i,row in enumerate(a)]
    for j in range(n):
        pos=next(i for i in range(j,n) if A[i][j])
        A[pos],A[j]=A[j],A[pos]
        A[j]=[M.div(v,A[j][j]) for v in A[j]]
        for k,r in enumerate(A):
            if k!=j and r[j]:A[k]=[x^M.mul(y,r[j]) for x,y in zip(r,A[j])]
    return [r[n:] for r in A]
@cache
def plan():
    # The first child contribution has already been folded into the parent.
    # Preserve the interpolation weights for all remaining children (not those of a new recursion).
    s=12
    a,b=[[[0]*s for j in range(s)] for _ in range(2)]
    for u,(d,w) in enumerate(zip(ds[2:],tab[0]['weights'][1:],strict=True)):
        for i in range(2):
            for j in range(2):
                v=prod24(1<<(12*i),1<<(12*j),d)
                a[2*u+i][2*u+j]=M.mul(w,v&4095)
                b[2*u+i][2*u+j]=M.mul(w,v>>12)
    t=mat(inverse(a),b);u=[1,0]*6
    cols=[]
    for p0 in range(s):
        x=[[v^(p0 if j==i else 0) for j,v in enumerate(row)] for i,row in enumerate(t)]
        cols.append(mv(inverse(x),u))
    change=transpose(cols)
    left=transpose(mat(a,change));right=inverse(change)
    left.append(mv(transpose(left),mv(right,u)))
    right.append([xor(c) for c in transpose(right)])
    for i in range(s):
        for j in range(s):
            z=[M.mul(l[i],r[j]) for l,r in zip(left,right)]
            assert xor(z[:s])==a[i][j]
            assert xor(M.mul(k,x) for k,x in enumerate(z[:s]))^z[s]==b[i][j]
    # Carry the actual 16 field coefficients of C0 into 12 forms and four untouched high words.
    rems=[]
    for j in range(16):
        rems.append([c for d in ds[2:] for c in (M.pmod([0]*j+[1],[d,1,1])+[0,0])[:2]])
    chart=mat(left[:-1],transpose(rems))+[[int(i==j) for i in range(16)] for j in range(12,16)]
    inverse(chart);inverse(right[:-1])
    return left,right

def form(a,co):return [xor(mul(c,w) for c,w in zip(co,a,strict=True) if c)][0]
def plug(c,others,q0,ops):
    # Fuse the linear operations on 12-bit words. Public charts and the 13th linear form are restored.
    cs=np.vstack([ev(c,d) for d in ds[2:]])
    vv=np.vstack(others)
    L,R=plan()
    tmp=[0]*24;inputs=[]
    for j,(l,r) in enumerate(zip(L,R,strict=True)):
        a=bits12(form(cs,l));b=bits12(form(vv,r))
        terms=[(x,y,(w^(M.mul(j,w)<<12)) if j<12 else w<<12) for x,y,w in base]
        accum(a,b,tmp,terms,ops)
        inputs.append((a,b,terms))
    sig=[0]*24
    accum(planes(q0),tmp,sig,tensor24(d0),ops)
    ops['HMR']+=24
    paid=tmp.copy()
    for a,b,terms in inputs:
        for x,y,w in terms:
            z=lin(a,x)&lin(b,y)
            for j in bits(w):paid[j]^=z
            ops['CZ_IF']+=w.bit_count()
    assert not any(paid)
    return sig

class Probe:
    def __init__(self):self.st={};self.ops=collections.Counter()
    def __call__(self,i,*xs):
        if i>=0:
            j,top,pre,den=xs
            if i<2:self.st[i,j]=(top,pre,den)
            return
        frames,A,V,ga,upper,slots=xs;ops=self.ops
        r0,q0,c,_=frames[0];r1=frames[1][0]
        r=planes(r1);q=planes(q0);r_parent=planes(r0);gamma=bits12(ga)
        # Input B1*eta at the intervention point, with both unscaled centre words still live.
        Z=[planes(self.st[1,j][1]) for j in range(2)]
        H=[planes(self.st[0,j][0]) for j in range(2)]
        Htop=bits12(upper)
        Z[0]=plus(Z[0],normal(Z[1]))
        holds=[]
        for j in (1,0):
            t=[0]*24
            accum(r,Z[j],t,tensor24(d1),ops)
            targets=wtmul(Z[j],sep)+H[j]+(H[0] if j==1 else [])
            accum(q,t,targets,QODD if j else QEVEN,ops)
            Z[j]=targets[:24];H[j]=targets[24:48]
            if j:H[0]=targets[48:]
            t=wtmul(t,sep)
            accum(r_parent,Z[j],t,tensor24(d1),ops)
            if j:Htop=plus(Htop,view(t[12:],lambda v:M.mul(top_trace,v),12))
            else:Z[1]=plus(Z[1],t)
            for k in (0,12):
                z=Z[j][k:k+12]
                accum(gamma,t[k:k+12],z,base,ops)
                Z[j][k:k+12]=z
            Z[j]=plus(Z[j],normal(t))
            holds.append(t);ops['HMR']+=24
        Z[0]=plus(Z[0],normal(Z[1]))
        self.fused_T=ops['CCX']
        # The original full cross at the root is used only on the inverse.
        for j in (0,1):
            got=plus(wtmul(H[j],tab[0]['R0']),plug(c,slots[j][2:],q0,ops))
            assert got==planes(self.st[0,j][1]),'short cross'
        self.cross_T=ops['CCX']-self.fused_T
        # Exact boundary of the Hermite gate at 1 on the old path.
        a=ev(A,d1);be=ev(V,d1)
        u,v=slots[0][1],slots[1][1]
        tv=rx(a,v,d1)
        orig=[rx(be,u,d1)^np.array([mul(d1,tv[1]),tv[0]^tv[1]]),rx(be,v,d1)^rx(a,u,d1)]
        assert Z==[planes(v) for v in orig] and Htop==bits12(upper^mul(top_trace,tv[1])),'jet output'
        # Inverse of the sequential jet, from the new outputs, not the reference eta.
        # This portion is untouched #76 arithmetic, checked on field words here.
        def decode(z):
            b=np.zeros((2,len(ga)),dtype=np.int32)
            for k,v0 in enumerate(z):
                b[k//12]^=np.unpackbits(np.frombuffer(v0.to_bytes((len(ga)+7)//8,'little'),np.uint8),bitorder='little')[:len(ga)].astype(np.int32)<<(k%12)
            return b
        def theta(z):return np.array([mul(M.sqrt(d1),z[0])^mul(d1,z[1]),z[0]^mul(1^M.sqrt(d1),z[1])])
        s=be^theta(a)
        o0,o1=map(decode,Z)
        red=div(o0^theta(o1),s,d1)
        odd=div(o1^rx(a,red,d1),s,d1)
        even=red^theta(odd)
        assert np.array_equal(even,u) and np.array_equal(odd,v)
        # These are precisely the available parity sources before undoing the top linear chart.
        phase(planes(a),planes(odd),holds[0],tensor24(d1),ops)
        phase(planes(a),planes(red),holds[1],tensor24(d1),ops)
        back=[rx(self.st[1,j][2],h,d1) for j,h in enumerate((even,odd))]
        for j in (0,1):assert np.array_equal(back[j],self.st[1,j][1])
        assert plus(Htop,bits12(mul(top_trace,rx(a,odd,d1)[1])))==bits12(upper)
        assert ops['HMR']==96
        self.sha=hashlib.sha256(b''.join(v.to_bytes((len(ga)+7)//8,'little') for v in chain(*Z,*H, Htop))).hexdigest()

def main():
    fast='--fast' in sys.argv
    aux_check();plan()
    from native76 import native
    a=native(fast);shaout=hashlib.sha256();digests=[]
    old=None;bad=0;slots=[]
    for pos in range(0,len(a),4096):
        probe=Probe();x=a[pos:pos+4096]
        out=run(x,[collections.Counter() for _ in range(8)],ds,tab,{},probe)
        shaout.update(out.tobytes());digests.append(probe.sha)
        ledger=dict(fused_T=probe.fused_T,short_cross_T=probe.cross_T,new_HMR=probe.ops['HMR'],checked_CZ_terms=probe.ops['CZ_IF'])
        if old is not None:assert ledger==old
        old=ledger
        if not pos or len(x)<4096:print("VERIFIED bridge",pos+len(x),ledger,flush=True)
    if fast:return
    assert shaout.hexdigest()==read(HOME/'receipts'/'cross_move.json')['VERIFIED']['sha_output']
    assert ledger['fused_T']==844 and ledger['short_cross_T']==1290
    before=571+297+1458;after=99+ledger['fused_T']+ledger['short_cross_T']
    assert before-after==93
    save("bridge1",dict(VERIFIED=dict(scope="Bit-level on the two new forward contractions and their HMR coefficients. Other unchanged calls, including the sequential inverse and its head restoration, are word references. No end-to-end net claim.",
         weighted=102400,historical=14,sha_input=sha(a),sha_output=shaout.hexdigest(),trace_sha256=hashlib.sha256(''.join(digests).encode()).hexdigest(),
         ledger=ledger,external_live=865,local_peak_Q=889,independent_sign_checks=ledger['new_HMR']*len(a),new_HMR_errors=0,local_value_errors=0,word_restoration_errors=0),
         PROJECTED=dict(baseline_subset_T=before,replacement_subset_T=after,static_difference_if_integrated=before-after,
            full_charged_T=None,net_saving=None,build=False,missing="Integration of unchanged call boundaries, all inverse masks, lowering, and global peak.")))
if __name__=="__main__":main()
