# SPDX-License-Identifier: Apache-2.0
"""Clean-source fused second division. The old HO and DIV2 are never emitted."""
from burst import *
import re
def emit(z):
    (z/'feedback.py').write_text('''# SPDX-License-Identifier: Apache-2.0
from core import *

def value(q,D):
    E=((2*q+1)<<11)-2*(D>>7)-1
    V=2*D+1
    sign=(D<0).astype(np.int64)
    U=-sign
    for j in range(1,20):
        r=j+1
        rounding=(E>>(j-sign))&1
        V=V+(2*sign-1)*((E>>r)+rounding)
        width=20-j
        assert np.all((V>=-(1<<(width-1)))&(V<1<<(width-1)))
        sign=(V<0).astype(np.int64)
        U=2*U+1-sign
    return U

def combined_div(c,D,v):
    # #69 uses Q36 through the pre-DIV2 interface. Introduce a private
    # 11-bit copy of the signed high part of D and keep it through MAIN.
    assert c.cap==36 and c.live==28 and len(D)==18
    c.cap=c.next=47
    c.free+=list(range(46,35,-1))
    c.tag('FUSED_RECIPROCAL')
    mid=c.alloc(11)
    for i,w in enumerate(mid):
        c.cx(D[7+i],w)
        if i<10:c.x(w)
    E=[ONE]+mid+v+[ONE]
    lo,sign=c.alloc(2)
    c.x(lo);c.cx(D[-1],sign)
    u=[lo]+D+[sign]
    assert len(c.free)==6
    for j in range(1,20):
        s=u[20-j]
        win=u[:20-j]
        for w in win:c.xor(w,ONE,s)
        # Exact virtual rounding carry, maj(a,b,a XOR z)=a XOR z(a XOR b).
        # Swap the order at j=1, since E0 is a constant.
        if j==1:
            a,b=ONE,E[1]
            plus(c,[a]+E[2:], [b]+win,s)
            c.xor(b,s,ONE)
        else:
            a,b=E[j],E[j-1]
            c.xor(s,a)
            plus(c,[a]+E[j+1:],[b]+win,s)
            c.xor(s,a)
            c.cx(s,b)
        for w in win:c.xor(w,ONE,s)
    c.flip(u[:-1])
    return u
''',encoding='utf-8',newline='\n')
    f=z/'build.py'
    replace(f,'    P=div2(c,D,v)\n    U=h1(c,P)','    from feedback import combined_div\n    U=combined_div(c,D,v)')
    replace(f,'s = K.Sim(len(x), 36)','s = K.Sim(len(x), 47)')
    f=z/'oracle.py'
    replace(f,'    k,q,P,_,_=adjust_pre_div2(x)\n    h=correction()\n    u=2*P+h[(P>>7)+2048]','    from feedback import value\n    k,q,P,D,_=adjust_pre_div2(x)\n    u=value(q,D)')
    f=z/'angles.py'
    replace(f,'    k,q,p,_,_=adjust_pre_div2(x)\n    y,_=main(q,2*p+correction()[(p>>7)+2048])','    from feedback import value\n    k,q,p,D,_=adjust_pre_div2(x)\n    y,_=main(q,value(q,D))')
    f=z/'scale.py'
    replace(f,'    h_cor = correction()\n    u = 2 * P + h_cor[(P >> 7) + 2048]','    from feedback import value\n    u = value(q_in,D_in)')
    a,b,_,_=json.loads((BASE/'receipts/post_feedback.json').read_text())['post']
    replace(f,'(1203308483, 1499788860, 220579636)',repr(tuple(a)))
    replace(f,'(1462809590, 1365052160, 362454663)',repr(tuple(b)))
    for f in (z/'affine_erase.py',z/'clifford.py'):
        s=f.read_text()
        f.write_text(re.sub(r'\b3[67]\b',lambda m:str(int(m[0])+11),s),encoding='utf-8',newline='\n')
if __name__=='__main__':
    cert=json.loads((BASE/'receipts/fused_bounds.json').read_text())['polished'][2]
    assert cert['params']==[10,1,1,2]
    z=combined(sys.argv[1],False)
    rotate(z,cert=cert['fit'])
    emit(z)
