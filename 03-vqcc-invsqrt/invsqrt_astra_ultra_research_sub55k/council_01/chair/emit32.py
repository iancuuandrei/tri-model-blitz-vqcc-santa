# SPDX-License-Identifier: Apache-2.0
"""R32 on the new DIV1 cascade at Q36. The high phase selectors are a
two-register reversible circuit evaluated after the low two groups. Uses
the r=0 transition from Neon's internal experiment, with a different end
encoder. Converts the signed five-variable formulas to a short shared Z form."""
from rotation import *
from muxemit import project,change,gap
import textwrap
BLOCK='''                # Fetch the two low phases from the same boundary. Unswitch
                # only the first pair around F0. P1 uses the switched F1.
                def read0():
                    c.cswap(a,word[0],word[1])
                    c.ccx(b,word[2],word[0])
                    c.xor(word[0],a,b)
                def unread0():
                    c.xor(word[0],a,b)
                    c.ccx(b,word[2],word[0])
                    c.cswap(a,word[0],word[1])
                read0()
                c.cx(b,a); c.cx(l,a)
                e=a
                S,T=c.alloc(2)
                # S = Z + e b = b + (1+e)(1+b)Q. T is temporary.
                c.x(e);c.x(b)
                c.and_compute(e,b,T)
                c.x(b);c.x(e)
                c.ccx(T,ynb,S);c.cx(b,S)
                c.x(e);c.x(b);c.and_erase(e,b,T,free=False);c.x(b);c.x(e)
                # P0 = U + e(1+U+b) + S V.
                c.cx(u20,T)
                c.xor(u20,ONE,b)
                c.ccx(e,u20,T)
                c.xor(u20,ONE,b)
                c.ccx(S,yb,T)
                def emit_low(low,angle):
                    c.cswap(h,low,T)
                    c.zp(low,angle)
                    c.cswap(h,low,T)
                emit_low(word[0],l3_info['ang_A0'])
                m0=c.hmr(T)
                c.z(u20,m0);c.z(e,m0);c.cz(e,u20,m0);c.cz(e,b,m0);c.cz(S,yb,m0)
                c.ccx(e,b,S)
                # S=Z. N0 = V + e(V+b) + Z + Z U V.
                c.xor(T,yb,S);c.cx(b,yb);c.ccx(e,yb,T);c.cx(b,yb)
                xor_prod3_dirty(c,S,u20,yb,T,dw)
                emit_low(word[0],l3_info['ang_B0'])
                c.cx(l,a);c.cx(b,a)
                unread0()
                c.cx(l,a);c.cx(b,a)
                c.cx(S,T);c.ccx(S,yb,T)
                emit_low(word[1],l3_info['ang_A1'])
                m1=c.hmr(T)
                c.z(yb,m1);c.cz(e,yb,m1);c.cz(e,b,m1)
                c.cz(S,yb,m1);c.ccz(S,u20,yb,m1)
                m2a=c.hmr(S)
                c.x(e);c.x(b);c.x(ynb)
                c.z(e,m2a);c.ccz(e,b,ynb,m2a)
                c.x(ynb);c.x(b);c.x(e)
                c.free_([S,T])
                c.cx(l,a);c.cx(b,a)
'''
def create(tag='c32a'):
    meta=read('key12_basis');fit=load('signed_key12_1')['tests']['inflight'];z=project(tag,'key12')
    prior=(BASE/'neon/exp13d_l3_real_emitter.py').read_text(encoding='utf-8-sig')
    body=prior[prior.index('    def custom_route('):prior.index('    orig_route = router.route')]
    body=gap(body,'                c.cx(b, a); c.cx(l, a)\n                e56 = a','                c.cswap(b, v20, word[24])',BLOCK)
    body=gap(body,'        def xor_p3(', '        first(True)', '')
    body=body.replace('def custom_route','def route').replace('router.settle_seven','settle_seven')
    body=body.replace('        assert len(c.free) == 2','        l3_info=coeff["l3"]\n        assert len(c.free) == 2')
    body=textwrap.dedent(body)
    f=z/'router.py';s=f.read_text()
    helper=prior[prior.index('def xor_prod3_dirty'):prior.index('def route_l3_unconstrained')]
    f.write_text(gap(s,'def route(', 'def settle_seven', helper+body),'utf8',newline='\n')
    d=fit['mods'];a=dict(ang_mid=[(1<<(30+i))+d[i]for i in range(28)],ang_A0=(1<<58)+d[28],ang_B0=-(1<<58)+(1<<28)+d[29],ang_A1=3*(1<<58)+d[30],ang_B1=-3*(1<<58)+(1<<29)+d[31])
    f=z/'angles.py'
    s=f.read_text().split('def fit():')[0]
    cfg=dict(codes=[0,1,2],mode=4,l3=a,charge=fit['price'],margin=fit['min_margin'],rotations=32)
    f.write_text(s+'def fit():\n    return '+repr(cfg)+'\n','utf8',newline='\n')
    f=z/'bm.py';s=gap(f.read_text(),'    # The low quotient sign','    c.extra = []','')
    f.write_text(s,'utf8',newline='\n')
    f=z/'build.py';s=f.read_text();i=s.index('    expected = np.zeros');j=s.index('def simplify(',i)
    xp='''    f0=(w&1)*(k<5)
    f1=((w>>1)&1)*(k<5)
    v0=(w>>30)&7
    a,b,d=[v0>>i&1 for i in range(3)]
    p=b&d;z=p&a
    b0=b^d^z^f0;b1=d^f1
    v=((w>>2)&((1<<28)-1))|((a^p^f0)<<28)|(b0<<29)|((b^p^z^f1)<<30)|(b1<<31)
    from exception import offset
    expected=(((w&~3)|b0|(b1<<1)).astype(np.uint64)<<28)+(offset(x).astype(np.uint64)<<61)
    for i,m in enumerate(MODS):expected+=(((v>>i)&1)*m).astype(np.uint64)
    assert np.array_equal(expected,s.ang+(s.sign.astype(np.uint64)<<63)),"signed selector drift"

'''.replace('MODS',repr(d))
    f.write_text(s[:i]+xp+s[j:],'utf8',newline='\n')
    meta.update(parent='key12',rotation_test=fit)
    (BASE/f'receipts/{tag}_basis.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':create(*sys.argv[1:])
