# SPDX-License-Identifier: Apache-2.0
"""A four-row measured continued-root tail. Use the extra freed spot from
step 16 to retain the adaptive carry from step 14 through measurement."""
from muxemit import *
BODY='''        # The continued root now takes the first discarded bit in rows
        # 16 and 17. Keep the two virtual carry-ins for 14 and 15 and the
        # first arithmetic carries for rows 15 through 17 on five lines.
        kept = {}
        for j in (14,15,16,17):
            a,p,dig,bits,neg=_step_params(j)
            low=[r[-5],r[-4]]
            for w in low:c.xor(w,ONE,a)
            c.flip(neg)
            if j<16:
                x,y=dig(-7),dig(-6)
                c.cx(x,y)
                c.cx(sig[6],a)
                cb=c.and_compute(a,y)
                c.cx(sig[6],a);c.cx(x,y)
                c.cx(x,cb)
            else:cb=dig(-6)
            c.cx(cb,bits[0]);c.cx(cb,low[0])
            if j>14:
                carry=c.and_compute(bits[0],low[0])
                c.cx(cb,carry)
                c.xor(low[1],bits[1],carry)
            else:
                carry=None
                c.ccx(bits[0],low[0],low[1])
                c.xor(low[1],bits[1],cb)
            c.cx(cb,low[0]);c.cx(cb,bits[0])
            c.xor(low[0],bits[0],cb)
            c.flip(neg)
            for w in low:c.xor(w,ONE,a)
            kept[j]=(cb,carry)
        c.z(r[-5],b0)
        c.z(r[-4],b1)
        for j in (17,16,15,14):
            a,p,dig,bits,neg=_step_params(j)
            cb,carry=kept[j]
            tgt=[r[k] for k in range(p,15-j)]
            debts=debts_tail[j]
            virtual=int(j<16)
            for w in tgt:c.xor(w,ONE,a)
            c.flip(neg);c.flip(tgt)
            if virtual:c.z(cb,debts[1])
            n=virtual+int(carry is not None)
            remaining={s-n:m for s,m in debts.items() if s>n}
            if carry is not None:
                c.z(carry,debts[n])
                NW.game_add(c,bits[1:],tgt[1:],carry,remaining,len(c.free))
                c.xor(tgt[0],bits[0],cb)
            else:
                NW.game_add(c,bits,tgt,cb,remaining,len(c.free))
            c.flip(tgt)
            if carry is not None:
                c.cx(cb,carry);c.cx(cb,bits[0]);c.cx(cb,tgt[0])
                c.and_erase(bits[0],tgt[0],carry)
                c.cx(cb,tgt[0]);c.cx(cb,bits[0])
            if virtual:
                x,y=dig(-7),dig(-6)
                c.cx(x,cb);c.cx(x,y)
                c.cx(sig[6],a)
                c.and_erase(a,y,cb)
                c.cx(sig[6],a);c.cx(x,y)
            c.flip(neg)
            for w in tgt:c.xor(w,ONE,a)
'''
def patch(z):
    f=z/'front.py'
    s=f.read_text()
    i=s.index('    # Bundle DIV1')
    s=s[:i].replace('for j in range(1, 15):','for j in range(1, 14):')+s[i:]
    s=gap(s,'    # Bundle DIV1','    bundle_start = len(c.ops)','    # Carry the first two low columns across four reverse additions.\n')
    s=s.replace('for j in range(15, 18):','for j in range(14, 18):').replace('for j in range(7, 15):','for j in range(7, 14):')
    s=s.replace('if j <= 16:','if j <= 15:')
    s=gap(s,'        kept = {}','    c.install(bundle_start, restore_bundle)',BODY+'\n')
    f.write_text(s,newline='\n')
    change(z/'vendor/imodel.py',[('elif j <= 16:','elif j <= 15:'),('rows 7..16 take','rows 7..15 take'),('row 17 takes','rows 16 and 17 take')])
def make(tag='key12',src='wvp1_winner',cls='wpre1_hit',postid=None,parent='key11'):
    if not postid:postid='stump65_'+src
    info=read(src)['winner'];st=read(postid);pre=read(cls)
    assert st['name']==src and pre['carry']==1
    assert len(info['fit']['support'])==34
    m=read(parent+'_basis')
    z=project(tag,parent)
    patch(z)
    stencil(z,info)
    p,q=post(z,st)
    f=z/'scale.py'
    s=gap(f.read_text(),'# First reverse DIV2 carries','# Astra #69',f"""# Coordinate masks for the new sixteenth continued-root step.
# The shared decoder uses three restored DIV2 carries.
PRE_FI = {tuple(pre['fi'])!r}
PRE_NINE = {tuple(pre['h0'])!r}
PRE_EIGHT = {tuple(pre['h1'])!r}

""")
    f.write_text(s,newline='\n')
    m.update(model=info,POST_Q1=p,POST_Q2_STUMP=q,div1_j16=True,from_calibration=src,pre=pre,parent=parent)
    write(tag+'_basis',m)
def test():
    z=project('trial16','key11');patch(z)
    src=z/'price.py'
    src.write_text('''from core import *
from front import front_start,div1
import json
c=Tape(36);c.variant='root'
F,d,v=front_start(c)
D=div1(c,d,v)
print(c.summary(),c.live,'tail',c.toffolis_exp(),c.toffolis_exp(c.rev(c.ops)))
''',encoding='utf8')
if __name__=='__main__':
    if len(sys.argv)>1 and sys.argv[1]=='trial':test()
    else:make(*sys.argv[1:])
