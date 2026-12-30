# SPDX-License-Identifier: Apache-2.0
"""Move offsets across the previous step. No claim that all taps are free."""
from local4 import *
from stream import solve2,product2,shift,unshift,Ledger,dotpair,data,windows
from live import live
from tree_ranks import append
def port(z):
    d,a,b,e,p,s=(z[k] for k in ('d','a','b','e','p','s'))
    # These taps are defined by the old prefix transform, not by the new tail.
    # Charge their availability separately from every use of a tap.
    return prod(d[:2],p[:2])[:2],prod(a[:2],e[4:6])[:2],prod(b[:2],p[2:4])[:2],s[:2]
def transfer(c,z,ff,tt,initial,back):
    d,a,H,P,S=z['d'],z['a'],z['e'][:6],z['p'][:4],z['s'][:2]
    f2,f3=ff
    dp,ag0,bv,s=port(z);zero=blank(2,H.shape[1])
    if not back:
        v=dotpair(c,'lead',sh(np.vstack((H,tt)),1),a[:8])
        v^=product2(c,'advance_G',dp,ag0)
        v^=dotpair(c,'cross',d[1:6],P)
        w=solve2(c,'scale',d,v,initial)
        # G is not read below this line.
        r=shift(c,'shift2',f2,w,P[3],zero)
        rb=r^product2(c,'advance_V',bv,s)
        # V is not read below this line.
        y=shift(c,'shift3',f3,rb,S[1],zero)
        eq(r,z['s'][2:4])
        return y
    rb=unshift(c,'shift3',f3,tt,S[1],zero)
    r=rb^product2(c,'advance_V',bv,s)
    eq(r,z['s'][2:4])
    w=unshift(c,'shift2',f2,r,P[3],zero)
    v=product2(c,'scale',d,w,initial)
    v^=dotpair(c,'cross',d[1:6],P)
    v^=product2(c,'advance_G',dp,ag0)
    v^=dotpair(c,'lead',a[1:8],H)
    return solve2(c,'undo',a,v)
def witness(m):
    # A single bit for the supplied activation flag is constant on this sample.
    # Do NOT count it in the rank. Every other occupied word is included.
    k=np.flatnonzero(fixture(m)[:102400,0])[-2048:]
    x=live(m)[k].T.astype(np.int32)
    d,q,e=ag.decode(x,m)
    a,qa,p=ag.forward(d,q,e,1);b,qb,s=ag.forward(a,qa,p,1)
    c,qc,y=ag.forward(b,qb,s,1)
    u=views(fixture(m)[k].T)
    eq(y[:2],u['Y']);eq(p[:6],windows(data(m)[k].T)['p'])
    G,V=e[4:6],p[2:4]
    # At a deferred step, only the selected low residual actually advances.
    # Use both the six-word and the extended eight-word versions.
    r={}
    for width in (6,8):
        def state(den,cof,res,i):
            return ag.encode(den,cof,np.vstack((res[:width-2*i],e[width:])))
        j1=state(a,qa,p,1);j2=state(b,qb,s,2);j3=state(c,qc,y,3)
        def rk(*xs):
            seen={}
            for mat in xs:append(seen,mat.astype('<u2'))
            return len(seen)
        tab={}
        for i,j,old,f in [(1,j1,G,u['f2']),(2,j2,V,u['f3'])]:
            tab[i]=dict(base=rk(j),with_old=rk(j,old),old_and_shift=rk(j,old,f),
                        shift_alone=rk(j,f),old_shift_inv=rk(j,old,f,I[f[:1]]))
        tab[3]=dict(base=rk(j3),both_old=rk(j3,G,V),both_old_both_f=rk(j3,G,V,u['f2'],u['f3']))
        r[width]=tab
    return dict(sample=2048,indices_hash=sha(k.astype('<u4')),joint_ranks=r)
def check(m):
    tally=None;h=Hs('output','restore');active=0
    for pos,x in pieces(data(m),4096):
        w=windows(x);sel=w['flag'];n=len(sel);active+=pop(sel)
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
    return dict(rows=103078,active=active,ledger=tally,hashes=hexes(h),errors=0,witness=witness(m))
def main():
    tab={m:check(m) for m in (18,28)}
    fw,rev=[sum(r['ledger'][k]['products'] for r in tab.values()) for k in ('fwd','back')]
    inv=sum(r['ledger'][k]['inverses'] for k in ('fwd','back') for r in tab.values())
    assert (fw,rev,inv)==(56,62,7)
    fees=[]
    for p in (0,66,114):
        cost=42*(fw+rev)+p*inv
        fees.append(dict(inverse_T=p,T_both=cost,score_B=project4(cost),margin=room4()-cost))
    for k,r in tab.items():print(k,r['witness'],flush=True)
    print(fees)
    done4('retime',dict(sites=tab,scope='Word identities given the tapped values. Rank witnesses use the fixed scaled row layouts, not arbitrary nonlinear access.'),
        dict(screen=fees,forward_M=fw,reverse_M=rev,total_I=inv,complete_Q=None,HMR=None,
             missing=['overlap of Dp and AG','overlap of BV and S','reversible action, branch controls and signs'],
             new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
