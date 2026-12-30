# SPDX-License-Identifier: Apache-2.0
"""Only the highest coordinate crosses a shift in advance.
Circuit synthesis of the lower word through the pivot is not supplied."""
from local4 import *
from stream import solve2,product2,shift,unshift,Ledger,dotpair,data,windows
from live import live
from tree_ranks import append
def low(x):
    y=np.zeros_like(x);y[0]=x[0];return y
def taps(z):
    # Possible intermediate scalars from the paid six-position prefix.
    # No extra tail dependence. Not given at the final cut.
    d,a,b,e,p,s=(z[k] for k in ('d','a','b','e','p','s'))
    return mul(a[0],e[5]),mul(d[0],p[0]),mul(b[0],p[3]),s[0]
def transfer(c,z,ff,tt,initial,back):
    d,a,H,P,S=z['d'],z['a'],z['e'][:6],z['p'][:4],z['s'][:2]
    g,h=ff
    left,right,third,last=taps(z)
    G0,V0=low(H[4:6]),low(P[2:4])
    if not back:
        v=dotpair(c,'lead',sh(np.vstack((H,tt)),1),a[:8])
        v[1]^=c.times('advance_G1',left,right)
        v^=dotpair(c,'cross',d[1:6],P)
        w=solve2(c,'scale',d,v,initial)
        r=shift(c,'shift2',g,w,P[3],G0)
        eq(r,z['s'][2:4])
        r[1]^=c.times('advance_V1',third,last)
        return shift(c,'shift3',h,r,S[1],V0)
    r=unshift(c,'shift3',h,tt,S[1],V0)
    r[1]^=c.times('advance_V1',third,last)
    eq(r,z['s'][2:4])
    w=unshift(c,'shift2',g,r,P[3],G0)
    v=product2(c,'scale',d,w,initial)
    v^=dotpair(c,'cross',d[1:6],P)
    v[1]^=c.times('advance_G1',left,right)
    v^=dotpair(c,'lead',a[1:8],H)
    return solve2(c,'undo',a,v)
def witness(m):
    # Use the actual *modified* states at the two joins. Also measure
    # what happens if one insists on keeping a second, inverse scalar.
    ix=np.flatnonzero(fixture(m)[:102400,0])[-2048:]
    x=live(m)[ix].T.astype(np.int32)
    d,q,e=ag.decode(x,m)
    a,qa,p=ag.forward(d,q,e,1);b,qb,s=ag.forward(a,qa,p,1)
    v=views(fixture(m)[ix].T);g=v['f2'];h=v['f3']
    wp=p[:6].copy();wp[5]^=mul(I[g[0]],e[5])
    rp=s[:4].copy();rp[3]^=mul(I[h[0]],p[3])
    first=ag.encode(a,qa,np.vstack((wp,e[8:])))
    second=ag.encode(b,qb,np.vstack((rp,e[8:])))
    def diag(j,old,f):
        seen={};append(seen,j.astype('<u2'));base=len(seen)
        append(seen,old.astype('<u2'));carry=len(seen)
        append(seen,f.astype('<u2'));one=len(seen)
        append(seen,I[f[:1]].astype('<u2'));two=len(seen)
        return dict(base=base,with_low=carry,low_and_multiplier=one,plus_inverse=two,
            state_sha=sha(j.astype('<u2')))
    return dict(sample=2048,indices_hash=sha(ix.astype('<u4')),
                first=diag(first,e[4:5],g),second=diag(second,p[2:3],h))
def test(m):
    tally=None;h=Hs('output','restore');active=0;n_total=0
    for pos,x in pieces(data(m),4096):
        w=windows(x);sel=w['flag'];n=len(sel);active+=pop(sel);n_total+=n
        u=views(fixture(m)[pos:pos+n].T.astype(np.int32))
        eq(sel,u['active']);out=u['T'].copy();rst=out.copy()
        if sel.any():
            z={k:a[:,sel] for k,a in w.items() if k!='flag'}
            ff=[u[k][:,sel] for k in ['f2','f3']]
            c=Ledger();v=Ledger()
            out[:,sel]=transfer(c,z,ff,out[:,sel],m==18,False)
            rst[:,sel]=transfer(v,z,ff,out[:,sel],m==18,True)
            cur=dict(fwd=c.counts(),back=v.counts())
            if tally is None:tally=cur
            else:assert tally==cur
        eq(out,u['Y']);eq(rst,u['T'])
        h['output'].update(canonical_bytes(out));h['restore'].update(canonical_bytes(rst))
    return dict(rows=n_total,active=active,ledger=tally,hashes=hexes(h),errors=0,witness=witness(m))
def main():
    tab={m:test(m) for m in (18,28)}
    fw,rev=[sum(r['ledger'][k]['products'] for r in tab.values()) for k in ('fwd','back')]
    inv=sum(r['ledger'][k]['inverses'] for k in ('fwd','back') for r in tab.values())
    assert (fw,rev,inv)==(48,54,7)
    fees=[]
    for p in (0,66,78,102,114):
        cost=42*(fw+rev)+p*inv
        fees.append(dict(inverse_T=p,T_both=cost,score_B=project4(cost),margin=room4()-cost))
    for k,r in tab.items():
        assert r['hashes']==rec4('retime')['VERIFIED']['sites'][str(k)]['hashes']
        print('VERIFIED',k,r['witness'],flush=True)
    print('PROJECTED',fees)
    done4('split',dict(sites=tab,scope='Conditional streams on one earlier coordinate. Rank is necessary, never sufficient for synthesis.'),
        dict(screen=fees,forward_M=fw,reverse_M=rev,total_I=inv,complete_Q=None,HMR=None,
             missing=['temporal access to four scalar taps','lifetime and phase of low carry','inverse-free shift or space for it','remaining tree'],
             new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
