# SPDX-License-Identifier: Apache-2.0
"""Isolated round trip over original #76 S3 values. The control, masks and scratch of
the changed products are physical. Existing unaltered inverse routines are algebraic contracts."""
from lowered import *
from native76 import native
from cross_move import run

def nat(x):return np.array([x[0]^mul(shift(d1),x[1]),x[1]])
def primal(v,n):
    assert len(v)%12==0
    z=np.zeros((len(v)//12,n),np.int32)
    for k,t in enumerate(v):
        z[k//12]^=np.unpackbits(np.frombuffer(t.to_bytes((n+7)//8,'little'),np.uint8),bitorder='little')[:n].astype(np.int32)<<(k%12)
    return z

def putback(b,src,dst):
    # emit_prefix in the native chart. Measure the old product input.
    t=b.alloc_qubits(24)
    prod(b,src,dst,t,tensor24(2048))
    for i,j in zip(t,dst,strict=True):
        b.cx(i,j);b.cx(j,i);b.cx(i,j)
    m=b.alloc_bits(24)
    b.hmr(t,m);b.free(t)
    return m

def repay_linear(b,m,v):
    for i,q in zip(m,v,strict=True):b.due[i]^=q
    b.free(m)

def phase_contract(b,Bv,eta,out,m):
    # Check all output coefficients of the existing phase_lift interface.
    z0=Bv[0]^Bv[1];z1=Bv[1]
    n=rx(Bv,np.array([z0,z1]),2048)
    assert not n[1].any() and n[0].all()
    z=mul(I[n[0]],np.array([z0,z1]))
    expect=rx(z,out,2048)
    assert np.array_equal(expect,eta)
    repay_linear(b,m,planes(expect))

class Physical:
    def __init__(self):self.st={}
    def __call__(self,i,*xs):
        if i>=0:
            j,top,pre,den=xs
            if i<2:self.st[i,j]=(top,pre,den)
            return
        frames,orig,V,g,upper,slots=xs
        r0,q0,c,_=frames[0];r1=frames[1][0]
        n=len(g);b=Bits()
        # Seed the rest of the logical register with nonconstant witnesses.
        for j in range(13,865):b.v[j]=((j*78523)^191131)&((1<<n)-1)
        b.bind(ga,bits12(g));b.bind(H,bits12(upper))
        b.bind(flat(A[:2]),planes(r0));b.bind(flat(B[:2]),planes(q0))
        b.bind(flat(A[2:4]),planes(r1))
        den=self.st[1,0][2]
        b.bind(flat(B[2:4]),planes(den))
        for j in (0,1):
            b.bind(flat(h0[j]),planes(self.st[0,j][0]))
            b.bind(flat(h1[j]),planes(self.st[1,j][1]))
            for k in range(2,8):b.bind(flat(Y[j][2*k:2*k+2]),planes(slots[j][k]))
        allowed=flat(flat(h0+h1))+H
        before=b.others(allowed)
        masks=ingress(None,b,A[2:4],h1,(A[:2],B[:2],h0,d0),ga,H)
        assert before==b.others(allowed)
        assert b.hist['CCX']==844 and len(b.due)==48
        # The new source_return costs 99, attaches the old inverse norm to the new record.
        a_word=flat(A[2:4]);b_word=flat(B[2:4])
        native_change(b,a_word,d1);native_change(b,b_word,d1)
        old_r=putback(b,b_word,a_word)
        assert b.get(a_word)==planes(nat(ev(c,d1)))
        assert b.hist['CCX']==943
        native_change(b,b_word,d1);native_change(b,a_word,d1)
        # Standard chart restoration of the child. Direct use of the #76 parent chart.
        cc=setup()[0]
        cv=np.array([form(c,row) for row in cc])
        b.bind(flat(C),planes(cv))
        unchanged=b.others(flat(flat(h0)))
        short_cross(b,C,B[:2],Y)
        assert b.hist['CCX']==2233 and b.others(flat(flat(h0)))==unchanged
        assert len(b.due)==72
        for j in (0,1):assert b.get(flat(h0[j]))==planes(self.st[0,j][1])
        a=ev(orig,d1);e=ev(V,d1)
        u,w=slots[0][1],slots[1][1]
        tv=rx(a,w,d1)
        y0=rx(e,u,d1)^np.array([mul(d1,tv[1]),tv[0]^tv[1]])
        y1=rx(e,w,d1)^rx(a,u,d1)
        y=[primal(b.get(flat(p)),n) for p in h1]
        assert np.array_equal(y[0],y0) and np.array_equal(y[1],y1)
        assert b.get(H)==bits12(upper^mul(top_trace,tv[1]))
        # Standard sequential applied to actual reconstructed outputs. Existing body unexpanded.
        def theta(z):return np.array([mul(M.sqrt(d1),z[0])^mul(d1,z[1]),z[0]^mul(1^M.sqrt(d1),z[1])])
        s=nat(e^theta(a));an=nat(a)
        red=div(nat(y[0]^theta(y[1])),s,2048)
        odd=div(nat(y[1])^rx(an,red,2048),s,2048)
        b.bind(flat(A[:2]),planes(an));b.bind(flat(h1[0]),planes(red));b.bind(flat(h1[1]),planes(odd))
        untouched=b.v.copy()
        native_repay(b,flat(A[:2]),flat(h1[0]),flat(h1[1]),masks)
        assert b.v==untouched and len(b.due)==24
        assert np.array_equal(nat(red)^theta(nat(odd)),u) and np.array_equal(nat(odd),w)
        # Original reverse top_trace is charged. No credit for the 84 gates, check its value.
        assert plus(b.get(H),bits12(mul(top_trace,rx(a,nat(odd),d1)[1])))==bits12(upper)
        # Check the two emit_prefix calls at the entry of restore_divide_fused0(i=1).
        b.bind(b_word,planes(nat(den)));b.bind(a_word,planes(nat(ev(c,d1))))
        recovered=[red^nat(theta(nat(odd))),odd]
        pay=[]
        for j,z in enumerate(recovered):
            reg=flat(h1[j])
            b.bind(reg,planes(z))
            m=putback(b,b_word,reg)
            out=primal(b.get(reg),n)
            assert np.array_equal(out,nat(self.st[1,j][1]))
            pay.append((z,out,m))
        for z,out,m in pay:phase_contract(b,nat(den),z,out,m)
        rr=div(primal(b.get(a_word),n),nat(den),2048)
        assert np.array_equal(rr,nat(r1))
        repay_linear(b,old_r,planes(rr))
        assert not b.due and b.num_allocated_qubits==865 and b.peak==889
        # Negative control: omitting each individual payment is observable on the full sample.
        self.checks=[bool(v) for v in b.measured]
        self.rec=dict(ops=dict(b.hist),explicit_return_T=198,new_forward_subtotal=2233,
            max_local_mask_bits=b.peak_cl,peak_Q=b.peak,external_Q=865,mask_coefficients=b.issued)
        assert b.hist['CCX']==2431 and b.issued==b.hist['HMR']==168

def check_site():
    gen=(SRC/'polarized_gf16_kernels.py').read_text(encoding="utf-8-sig")
    txt=gen[gen.index('    def fwalk_unified('):gen.index("    f['final_cells'] = final_cells_fused0")]
    snippets=["child = fwalk_unified(","f['direct_cross'](b, c, q, Y, i, size, False)",
        "post_q = f['source_return']","f['xform'](b, c, r, B, d, True)","elif fused0:",
        "post_r = f['source_return']","post_r, up = f['source_to_payloads']",
        "for i in range(1, size):","for i in reversed(range(size)):","reverse_pair_fused0("]
    assert all(txt.count(x)==1 for x in snippets)
    assert sorted(txt.index(x) for x in snippets)==[txt.index(x) for x in snippets]
    assert txt.count('restore_divide_fused0(')==1
    post=(SRC/'apply_jet.py').read_text()
    assert "[-1,*range(1,8)]" in post and "'converter':273" in post
    return hashlib.sha256(txt.encode()).hexdigest()

def main():
    site=check_site();fast='--fast' in sys.argv
    a=native(fast);shaout=hashlib.sha256();last=None;seen=[False]*168
    for pos in range(0,len(a),8192):
        test=Physical();x=a[pos:pos+8192]
        out=run(x,[collections.Counter() for _ in range(8)],ds,tab,{},test)
        shaout.update(out.tobytes())
        if last is not None:assert last==test.rec
        last=test.rec;seen=[x or y for x,y in zip(seen,test.checks,strict=True)]
        if not pos or len(x)<8192:print('VERIFIED physical subset',pos+len(x),last,flush=True)
    if fast:return
    assert len(a)==102414 and all(seen)
    assert shaout.hexdigest()==read(HOME/'receipts'/'bridge1.json')['VERIFIED']['sha_output']
    save('lowered',dict(VERIFIED=dict(scope="Exact CX, CCX, HMR and native repayments on the new contractions, physical source_return prefix and two inverse prefixes. Unchanged sequential, phase_lift and other division internals are algebraic contracts only.",
        source_window_sha256=site,sha_input=sha(a),sha_output=shaout.hexdigest(),weighted=102400,historical=14,
        errors=0,isolated=last,coefficients_checked=len(a)*168,omission_controls=sum(seen)),
        PROJECTED=dict(local_static_difference_T=93,global_Q=None,charged_saving_T=None,net_saving=None,build=False)))
if __name__=='__main__':main()
