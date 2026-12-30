# SPDX-License-Identifier: Apache-2.0
"""Compress the last quotient update into a single parity-controlled product.
Both alternatives keep all nineteen P and all twenty U positions."""
from words import *
from angle_lp import solve_lp,full_fit,subset_sum,worst_rows
from collections import Counter
def route(y,k):
    z=observable(y,k)
    kc=np.minimum(k,7)
    return (z&-2)|((y^kc^(kc>>1))&1)
def valid(p,u):
    from residue import carry_pair
    from verify_logic import run
    from scale import cols
    c=(u>>8)-(p>>7)
    key=((u>>8)^(u>>23))>>6
    args=cols(key,5)+[c&1]
    a,b=run(carry_pair,dict(zip(carry_pair['inputs'],args)))
    return (u>=-(1<<19))&(u<(1<<19))&((u^p)>=0)&((a^((u>>7&1)&b))==((c>>1)&1))
def decode(x,w):
    h=w[x-1];q=h['q'].astype(I);p=h['P'].astype(I)
    D=h['D'].astype(I);k=h['k'].astype(I)
    # Recover the low bit from the initial parity and every signed addend.
    s=1-((p>>1)&1);v=q&127
    val=(1-((p>>8)&1))^(v&1)
    for j in range(12,18):
        t=1-((p>>(19-j))&1)
        a,b=(((2*q+1)>>(j-12))&1),(((2*q+1)>>(j-11))&1)
        val^=t*(a^b)^a^(((2*q+1)>>(j-10))&1)
    a=(q>>5)&1;b=(q>>6)&1
    h1=a^(s&(a^b));xp=val^1^s
    f=xp|h1
    # Standalone oracle for the last adder before the quotient is read.
    vv=D*2
    for j in range(1,18):
        fd=9-j; t=(vv<0).astype(I)
        assert np.all(t==(1-(p>>(19-j)&1) if j>=2 else p>>18&1)),j
        if j<=9:amount=(2*q+1)<<(fd+1)
        elif j==10:amount=2*(q+t)
        elif j==11:amount=2*((q>>1)+(q&1))
        else:
            if j==12:vv+=((1-(p>>8&1))^(q&1))
            amount=((2*q+1)>>(j-10))+np.where(t,((2*q+1)>>(j-11))&1,((2*q+1)>>(j-12))&1)
        vv=M._wrap(vv+(2*t-1)*amount,20-j)
    assert np.all((vv&1)==val) and np.all(s==(vv<0))
    assert np.array_equal(((vv>>1)&1)^f^1,p&1)
    # variables little endian xp,s,d6,d7,d5,d4,d3,d2,d1
    return xp|(s<<1)|(a<<2)|(b<<3)|(((v>>4)&1)<<4)|(((v>>3)&1)<<5)|(((v>>2)&1)<<6)|(((v>>1)&1)<<7)|((v&1)<<8)
def p0f(key):
    x=key&1;s=(key>>1)&1;a=(key>>2)&1;b=(key>>3)&1
    return x|(a^(s&(b^a)))
def design(w,x,p):
    q=w['q'][x-1].astype(I);k=w['k'][x-1].astype(I)
    u=2*p+correction()[(p>>7)+2048]
    y,r=main(q,u)
    ok=valid(p,u)&(y>=2**25)&(y<2**26)
    return route(y,k).astype(U),ok
def err(w,W,x):
    t=refs()[x-1,0];return ((W<<28)+(w['oct'][x-1].astype(U)<<61)-t).view(I)
def get_tables(w):
    f=BASE/'scratch/dlast.bin';dt=np.dtype([('key','<u2'),('W0','<u8'),('W1','<u8'),('ok','u1')])
    if not f.exists():
        a=f.with_suffix('.tmp')
        with a.open('wb') as out:
            for x in chunks(65536):
                h=w[x-1];t=np.empty(len(x),dtype=dt)
                t['key']=decode(x,w);t['W0']=route(h['Y'].astype(I),h['k'].astype(I))
                t['W1'],t['ok']=design(w,x,h['P'].astype(I)^1)
                t.tofile(out)
        a.replace(f)
    return np.memmap(f,mode='r',dtype=dt,shape=(N,))
def info():
    w=get();t=get_tables(w)
    cert=json.loads((BASE/'receipts/phase_stream_candidates.json').read_text())['full_checks']['y0^k0^k1']
    mods=cert['mods'][:]
    mods[0]-=1<<28
    a=np.full((2,512),2**62,I)
    count=np.zeros((2,512),I);bad=np.zeros(512,I)
    for x in chunks(65536):
        h=t[x-1];k=h['key']
        np.add.at(bad,k,1-h['ok'])
        for j in (0,1):
            W=h['W'+str(j)]
            s=refs()[x-1,1].view(I)-np.abs(err(w,W,x)+subset_sum(W,mods))
            np.minimum.at(a[j],k,s)
            np.add.at(count[j],k,s<0)
    assert a[0].min()==61576744,a[0].min()
    print('margins',a[0].min(),a[1].min(),'sensitive',np.count_nonzero(count[1]),'bad',np.sum(count[1]),'illegal',np.sum(bad),flush=True)
    for n in range(4,10):
        p=np.minimum.reduce(a[1].reshape(-1,1<<n))
        print('bits',n,'need',sum(p<0),'free45',sum(p>45000000),'min',p.min(),flush=True)
    write('dlast',dict(n=N,truth=p0f(np.arange(512)).tolist(),margin=a.tolist(),fails=count.tolist(),invalid=bad.tolist()))
if __name__=='__main__':info()
