# SPDX-License-Identifier: Apache-2.0
"""Variable-aperture signed divider. Each early sign has separate forward
and inverse liveness. Omitted digits can be measured as soon as the
last row reading them finishes."""
from core import *
import carry,bm
from functions import toggle, mcx

def vbits(v):return {f'v{j}':v[j] for j in range(6,-1,-1)}

def divide(c,U,v,aperture,keep,undo_keep=None,stream=None):
    if undo_keep is None:undo_keep=keep
    assert 20<=undo_keep<=keep<=aperture-1
    assert 21<=aperture<=c.cap-11
    c.tag('BM_HEAD')
    reg=U+c.alloc(aperture-len(U))
    src=[ONE]+v+[ONE]
    for w in reg[20:]:c.cx(U[19],w)
    for t in (18,17):
        win=reg[t:]
        c.flip(win);carry.add(c,src,win);c.flip(win)
    s=c.alloc()[0]
    saved=[]
    def retire(j):
        if j<=undo_keep:return
        x,y=reg[j+1],reg[j]
        def predicate():
            c.x(y)
            toggle(c,x,vbits(v)|{f'b{j-1}':y},[f'b{j}'],reg[:9],True)
            c.x(y);c.x(x)
        if j>keep:
            c.erase_later(x,predicate)
            assert x==reg.pop()
        else:
            m=c.bit()
            def restore():
                predicate();c.z(x,m)
            c.install(len(c.ops),restore,c.free+c.extra)
            c.extra.append(x)
            saved.append((x,m))
    for t in range(16,aperture-11,-1):
        vv=vbits(v)|{f'r{t}_{aperture}':reg[-1]}
        goals=[f's{t}']+([f's{t+1}'] if t<16 else [])
        toggle(c,s,vv,goals,reg[:9],t==16)
        row(c,s,src,reg[t:])
    reg.append(s)
    retire(aperture-1)
    c.tag('BM')
    for t in range(aperture-11,-1,-1):
        row(c,reg[t+10],src,reg[t:t+10])
        retire(t+9)
        if stream is not None and t==stream.cut:
            stream.emit(c,v,reg)
            # The upper stored signs have no remaining phase consumers.
            # HMR now, settle their phases when the inverse reaches the cut.
            undo_keep=keep=20
            for j in range(len(reg)-2,20,-1):retire(j)
            stream.record['free_after']=len(c.free)
    c.tag('BM_TAIL')
    for j in range(1,8):
        s=reg[10-j]
        if j==2:ref=s
        low=int(j==7)
        win=reg[low:10-j]
        sub=src[j+low:]
        for w in win:c.xor(w,ONE,s)
        if j in (3,4):
            a,b=src[j-2],src[j-1]
            c.xor(s,a,ref)
            carry.add(c,[a]+sub,[b]+win,s)
            c.xor(s,a,ref);c.xor(b,s,ref)
        elif j==5:
            a,b=src[3],src[4]
            c.xor(a,s,ref)
            if len(c.free)>=2:
                carry.add(c,[ONE]+sub,[b]+win,a)
                c.xor(b,ONE,a)
            else:
                carry.add(c,sub,win,a)
                c.x(a)
                for i in reversed(range(len(win))):
                    mcx(c,[a,b]+win[:i],win[i],reg[6:]+v[4:])
                c.x(a)
            c.xor(a,s,ref)
        else:
            if j==2:c.x(s)
            carry.add(c,sub,win,s if j<=2 else src[j+low-1])
            if j==2:c.x(s)
        for w in win:c.xor(w,ONE,s)
    c.extra=[]
    def finish():
        for w,m in saved:c.ops.append(('HMR',w,m))
    return reg,finish

if __name__=='__main__':
    from numeric import frontend,main
    from h1 import correction
    from scale import CODE
    carry.activate()
    for q in (35,34,33,32):
        try:
            c=Tape(q);c.alloc(8)
            U=list(range(20));v=list(range(20,27))
            r,finish=divide(c,U,v,q-11,20)
            def vals(x):
                k,a,p=frontend(x)
                p^=np.array(CODE)[np.maximum(0,k-7)]
                return a,2*p+correction()[(p>>7)+2048]
            def init(s,x):
                a,u=vals(x)
                s.set_word(v,a)
                s.set_word(U,u)
            def ref(x):
                y,b=main(*vals(x))
                return [(~y<<2)|(b&3)]
            test(c,[r],ref,init,3000)
        except Exception:
            import traceback;traceback.print_exc()

