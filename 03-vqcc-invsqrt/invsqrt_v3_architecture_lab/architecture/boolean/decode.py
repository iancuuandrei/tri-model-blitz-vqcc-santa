"""Reversible decoder. Reuse D itself as a rounded signed residual and
the spare sign wire as the high carry of a word that is undone at width 11.
"""
from emit import *

def compose_chi():
    data=np.load(HOME/'limits.npz')
    lo,hi=data['lo'],data['hi']
    b=wrap(np.arange(512),9)
    pred=((3*(2*b+1)**2+128)>>8)[:,None]+4*np.where(b[:,None]<0,-1,1)*np.arange(2)
    error=np.clip(pred,lo,hi)-pred
    return [(int(b[i]),int(j),int(error[i,j])) for i,j in np.argwhere(error!=0)]

def reroll(c,D,bot):
    # Signed fake residue is -1 or 0. D[0] is the original sign.
    c.cx(D[0],bot)
    y=[bot]+D[:10]
    for j in range(9):
        word=y[:j+2]; s=D[j+1]
        flipby(c,s,word)
        if j==0:
            add_constant(c,word,1)
            add_constant(c,word,1,V[6])
        else:
            add0(c,V[7-j:] if j<8 else V,word if j<8 else word[1:])
            add_constant(c,word,1<<j)
            if j<7:add_constant(c,word,1,V[6-j])
            else:add_constant(c,word,1)
        flipby(c,s,word)
    return y

def conditional_step(c,keys,code,word,direction):
    # Condition is restored before the scratch slot is used again.
    def step(t):add_constant(c,word,direction,t)
    conditional(c,keys,code,step)

def biased(c,m,e9,Y):
    # Y <- Y + chi - 2d + 8 - 4*[-(b+1)d mod 4].
    # b is a signed 9-bit word. Only three rounded-square
    # coefficients require an extra increment on the valid input set.
    square(c,m,Y,256,1)
    flipby(c,m[-1],Y[2:])
    add_constant(c,Y[2:],1,e9)
    flipby(c,m[-1],Y[2:])
    for value,bit,amt in compose_chi():
        conditional_step(c,m+[e9],(value&511)+(bit<<9),Y,amt)
    diff(c,V,Y[2:])
    add_constant(c,Y,-514+8)
    # (-b-1)*d mod 4 has low bit ~b0 and high bit
    # ~b1 XOR ((~b0) AND d1).
    c.x(m[0]);c.x(m[1])
    c.ccx(m[0],V[0],m[1])
    diff(c,m[:2],Y[2:])
    c.ccx(m[0],V[0],m[1])
    c.x(m[0]);c.x(m[1])

def address_delta(c,m,sign,U):
    # U = W-ceil((d+c)/8) mod 128. Restore the top 5 bits of a by
    # adding ceil((d+c)/8) - ceil((2*s*d+c)/8).
    flipby(c,sign,U)
    add0(c,V[2:],U)
    add_constant(c,U,32)
    flipby(c,sign,U)
    keys=m[:2]+V[:2]+[sign]
    vals=np.arange(32,dtype=np.int64)
    b=vals&3;d=2*((vals>>2)&3)+1;s=vals>>4
    rem=((2*b+1)*d)&7
    adjust=(d+rem+7)//8-(2*s*d+rem+7)//8
    for amount in np.unique(adjust):
        if not amount:continue
        w=c.alloc()[0];at=cut(c)
        xor_fn(c,keys,[w],(adjust==amount).astype(np.int64))
        undo=back(c,at)
        add_constant(c,U,int(amount),w)
        c.ops.extend(undo);c.free_([w])

def low_correction(c,m,j,dst,root=None):
    # Write -K/2 mod 4 directly. No full square or correction
    # register is present anywhere in this decoder.
    at=cut(c)
    inputs=addr(c,m,j)
    undo=back(c,at)
    vector(c,inputs,dst,lambda t,_:-t,root=root)
    c.ops.extend(undo)
    c.ccx(m[8],dst[0],dst[1])
    folded(c,m)
    x=2*np.arange(128,dtype=np.int64)+1
    v=-((3*x*x+64)>>7)
    t=c.alloc()[0]
    at=cut(c)
    xor_fn(c,m[:7],[t],v&1)
    undo=back(c,at)
    c.ccx(t,dst[0],dst[1]);c.cx(t,dst[0])
    c.ops.extend(undo);c.free_([t])
    xor_fn(c,m[:7],dst[1:],(v>>1)&1)
    folded(c,m)

def low_votes(c,D,mid):
    # Subtract addends mod 4. Input D contains ~E.
    c.flip(mid)
    a,b=mid
    def add(u,v):
        c.ccx(u,a,b);c.cx(u,a)
        if v is not None:c.cx(v,b)
    # ceil((d>>6)/2) = 2 + d7 + d6.
    c.x(b)
    add(V[5],None);add(V[6],None)
    ds=[ONE]+V+[ONE]
    for j in range(8):
        s=D[j+1];c.x(s)
        if j==6:
            add(s,None)
            c.ccx(s,V[0],b)
        elif j==7:c.cx(s,b)
        else:
            k=6-j
            # Add (d>>k) and its rounding digit separately.
            for u in [ds[k],ds[k-1]]:
                if u==ONE:add(s,None)
                else:
                    t=c.and_compute(s,u)
                    add(t,None)
                    c.and_erase(s,u,t)
            c.ccx(s,ds[k+1],b)
        c.x(s)
    c.flip(mid)

def recovery(cap=36,root=None):
    # Start with exactly three output positions and three clean wires.
    c=blank(cap,[0,34,35,1,2,13]+list(range(36,cap)),'DEC_REENTER')
    c.reclaim([1,2,13])
    mid=[1,2];sign=13
    bot,e9=c.alloc(2)
    at=cut(c)
    m=D[10:]
    c.flip(m)
    c.xor(e9,ONE,D[9])
    word=reroll(c,D,bot)
    restore=back(c,at)
    c.tag('DEC_THRESHOLD')
    c.cx(word[-1],sign)
    biased(c,m,e9,word+[sign])
    c.x(sign)
    c.tag('DEC_ADDRESS')
    at=cut(c)
    address_delta(c,m,sign,word[4:])
    add_ctrl(c,sign,m)
    undo=back(c,at)
    c.tag('DEC_LOW')
    low_correction(c,m,word[6:11],mid,root)
    c.ops.extend(undo)
    c.tag('DEC_RESTORE')
    at=cut(c)
    biased(c,m,e9,word)
    c.ops[at:]=back(c,at)
    c.ops.extend(restore)
    c.free_([bot,e9])
    c.tag('DEC_VOTES')
    low_votes(c,D,mid)
    return c

def check_decoder(c,x):
    k,n,q,d,g=inputx(x)
    out,z,a,K0,R,T,r,_,_=first9(g,d,True,rule())
    sim=K.Sim(len(x),c.cap,seed=1337)
    sim.set_word(D,out);sim.set_word(V,q);sim.set_word(F,k)
    init=sim.q.copy()
    at=0
    for t,(idx,key,_) in enumerate(c.tags):
        stop=c.tags[t+1][0] if t+1<len(c.tags) else len(c.ops)
        sim.run(c.ops[idx:stop])
        if key=='DEC_THRESHOLD':
            bad=np.flatnonzero(sim.q[13]!=(R<0))
            assert not len(bad),('sign',len(bad),x[bad[:5]])
        if key=='DEC_ADDRESS':
            got=sim.get_word(D[5:10],True)
            bad=np.flatnonzero(got!=(a>>5))
            assert not len(bad),('address',len(bad),[(int(x[o]),int(got[o]),int(a[o]>>5)) for o in bad[:4]])
        if key=='DEC_LOW':
            v=sim.get_word([1,2])
            bad=np.flatnonzero(v!=((-(K0>>1))&3))
            assert not len(bad),('K_low',len(bad),x[bad[:5]])
    init[13]=R<0;init[1]=(r&2)!=0;init[2]=(r&4)!=0
    assert np.array_equal(init,sim.q) and not sim.sign.any(),np.sum(sim.q!=init,axis=1)
if __name__=='__main__':
    c=recovery()
    print(c.summary(),price(c),len(c.ops),flush=True)
    for x in test_batches('--all' in sys.argv):check_decoder(c,x)
    print('decoder OK')

