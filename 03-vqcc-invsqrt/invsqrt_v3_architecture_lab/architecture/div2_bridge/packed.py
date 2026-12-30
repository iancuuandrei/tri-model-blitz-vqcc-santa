# SPDX-License-Identifier: Apache-2.0
"""Single 4-bit offset spanning the six final DIV2 rows. The propagate XOR
of the adder is emitted as each signed decision is retired. The baseline
runs the same transform after folding scale with no DIV2 register pressure.
"""
from build import *
from erase import erase,lookup_clean
W0=TRIPLE//3
MIN=W0.reshape(256,32).min(1)
NIBBLE=W0-np.repeat(MIN,32)
assert (NIBBLE>=0).all() and (NIBBLE<=16).all()
assert np.flatnonzero(NIBBLE==16).tolist()==[4096,4128]
NIBBLE=NIBBLE&15

def exception(c,T,word):
    # Exactly two t cells, sharing all address bits except t[5].
    # Their missed term is 3*16/2 = 24. Ripple two controlled powers.
    addr=T[:5]+T[6:]
    c.flip(addr[:-1])
    for bit in (4,3):
        for j in range(len(word)-1,bit-1,-1):
            cs=addr+word[bit:j]
            bank=dirty(c,cs+[word[j]],len(cs)-2)
            product(c,cs,word[j],bank)
    c.flip(addr[:-1])

def recell(c,U,sigma,overflow):
    # On a current-cell candidate let a=e(t'), in 0..16. An old preimage
    # without local overflow exists iff parity matches and z >= 3*a.
    # A parity mismatch forces z < 48, so adding 32 to the threshold works.
    assert not c.free or sigma not in c.free
    addr=U[7:];z=U[1:7]
    c.free_([sigma]);tmp=c.alloc(4)
    if sigma in tmp:
        # Keep sigma available as the final clean line, not as table data.
        j=tmp.index(sigma);tmp[j]=c.alloc()[0];c.free_([sigma])
    assert c.free==[sigma]
    load(c,addr,tmp,NIBBLE);c.reclaim([sigma])
    c.cx(tmp[0],U[0])
    c.flip(z+[sigma])
    add0(c,tmp,z+[sigma]);add0(c,tmp[1:],z+[sigma])
    exception(c,addr,z+[sigma])
    add0(c,U[:1],z[5:]+[sigma])
    c.flip(z+[sigma])
    add0(c,U[:1],z[5:]);exception(c,addr,z)
    add0(c,tmp[1:],z);add0(c,tmp,z)
    c.cx(tmp[0],U[0])
    # Overflow into bit 12 is sigma AND (updated j == 0). Reset it
    # exactly while we need one clean lookup line, then put it back.
    def toggle():
        cs=U[7:12]+[sigma]
        c.flip(cs[:-1])
        product(c,cs,overflow,dirty(c,cs+[overflow],4))
        c.flip(cs[:-1])
    toggle();c.free_([overflow])
    erase(c,addr,tmp,NIBBLE);c.reclaim([overflow])
    toggle();c.free_(tmp)

class Packing:
    def __init__(self,point=-3):
        self.point=point
        self.early=[]
    def row(self,c,D,i):
        if i==self.point:
            c.tag('DIV2_LOCAL_CODE')
            c.flip(D[6:-1])
            self.a=c.alloc(4);lookup_clean(c,D[6:],self.a,NIBBLE,load)
            c.flip(D[6:-1]);c.tag('DIV2_SUFFIX')
        # A previously consumed sign is free for its propagate XOR.
        if i<=-7 and i<=self.point:
            for j in range(3,-1,-1):
                if min(-10+j,self.point)==i or (j==0 and i==-9):
                    self.early.append(len(c.ops));c.cx(self.a[j],D[j])
    def undo(self,c,at):
        assert len(self.early)==4
        # The scale and residual phase repairs use the unmasked digits.
        # Move the four XORs up to the start of the return.
        return c.rev([c.ops[j] for j in self.early])+c.rev([g for j,g in enumerate(c.ops[:at]) if j not in self.early])
    def finish(self,c,P,fused):
        if not fused:
            c.tag('DIV2_LOCAL_CODE')
            self.a=c.alloc(4);lookup_clean(c,P[6:],self.a,NIBBLE,load)
        a=self.a;U=a[:1]+P
        c.tag('DIV2_LOCAL_ADD')
        sigma=c.alloc()[0]
        dest=P[:6]+[sigma]
        start=len(c.ops)
        add0(c,a,dest)
        if fused:
            # Remove the four propagates already emitted inside the divider.
            assert c.ops[start:start+4]==[('CX',s,t,None) for s,t in zip(a,P)]
            del c.ops[start:start+4]
        add0(c,a[1:],dest)
        exception(c,P[6:],dest)
        vanish(c,P[6:],a[1:],NIBBLE>>1)
        c.tag('DIV2_CELL')
        carry=c.alloc()[0]
        plus(c,[],P[6:11]+[carry],cin=sigma)
        c.tag('RECOVER_CELL')
        retire(c,U,sigma,lambda c,U,t:recell(c,U,t,carry))
        c.tag('DIV2_BLOCK')
        for j in (9,6,3,0):
            bits=c.alloc(3);tab=(3*MIN>>j)&7
            lookup_clean(c,P[11:],bits,tab,load)
            add0(c,bits,U[j:12]+[carry])
            vanish(c,P[11:],bits,tab)
        c.tag('INC8')
        plus(c,[],U[12:],cin=carry)
        c.tag('RECOVER_BLOCK')
        retire(c,U,carry,compare_block)
        assert len(c.free)==6
        return U

def compare_block(c,U,carry):
    addr=U[:1]+U[12:]
    tab=carry_thresholds()
    word=U[1:12]
    cuts=((8,3),(4,4),(0,4))
    for j,k in cuts:
        reg=c.alloc(k);d=tab>>j
        load(c,addr,reg,d)
        minus(c,reg,word[j:]+[carry])
        if j==0:add0(c,reg,word)
        erase(c,addr,reg,d);c.free_(reg)
    for j,k in reversed(cuts[:-1]):
        reg=c.alloc(k);d=tab>>j
        load(c,addr,reg,d);add0(c,reg,word[j:])
        erase(c,addr,reg,d);c.free_(reg)

def run():
    ap=argparse.ArgumentParser()
    ap.add_argument('--late',action='store_true');ap.add_argument('--sample',type=int,default=1024)
    ap.add_argument('--measure',action='store_true');ap.add_argument('--folder',type=str)
    ap.add_argument('--point',type=int,choices=range(-8,-2),default=-8)
    opt=ap.parse_args()
    c,p,u,groups,doc=create(not opt.late,Packing(opt.point))
    doc['variant']='packed_late' if opt.late else 'packed'+str(-opt.point)
    totals(c,doc)
    if opt.sample:verify(c,p,u,groups,opt.sample)
    doc['sample']=opt.sample
    if not opt.measure:emit(c,doc,opt.folder or doc['variant'])
if __name__=='__main__':run()
