# SPDX-License-Identifier: Apache-2.0
"""A two-word future column through successive adjacent residuals.
Counts actual arithmetic separately for the two directions. Reference
operands are provided across stages, not assumed physically accessible."""
from local4 import *
from middle4 import Ledger,dotpair,mul2
from stream_data import data,windows
def solve2(c,tag,U,X,initial=False):
    L=c.reciprocal(tag,U[0]) if not initial else None
    y0=X[0] if initial else c.times(tag,X[0],L)
    y1=X[1]^c.times(tag,U[1],y0)
    if not initial:y1=c.times(tag,L,y1)
    return np.stack((y0,y1))
def product2(c,tag,U,X,initial=False):
    if initial:return np.stack((X[0],X[1]^c.times(tag,U[1],X[0])))
    return mul2(c,tag,U[:2],X)[:2]
def shift(c,tag,F,X,head,carry):
    return dotpair(c,tag,np.vstack((head,X)),F)^carry
def unshift(c,tag,F,R,head,carry):
    x=R^carry
    x[0]^=c.times(tag,F[1],head)
    return solve2(c,tag,F,x)
def apply(c,z,p2,p3,T,initial,back):
    d,a,H,P,S=z['d'],z['a'],z['e'][:6],z['p'][:4],z['s'][:2]
    # a=d1, p=E1, s=E2, T=E0[6:8] or E3[:2].
    # Each low lift reads a different row, and writes the same two targets.
    if not back:
        v=dotpair(c,'step1_middle',sh(np.vstack((H,T)),1),a[:8])
        v^=dotpair(c,'step1_cross',d[1:6],P)
        w=solve2(c,'step1_scale',d,v,initial)
        r=shift(c,'step2',p2,w,P[3],H[4:6])
        y=shift(c,'step3',p3,r,S[1],P[2:4])
    else:
        r=unshift(c,'step3',p3,T,S[1],P[2:4])
        w=unshift(c,'step2',p2,r,P[3],H[4:6])
        v=product2(c,'step1_scale',d,w,initial)
        v^=dotpair(c,'step1_cross',d[1:6],P)
        v^=dotpair(c,'step1_middle',a[1:8],H)
        y=solve2(c,'step1_undo',a,v)
    return y,w,r
def test(m,cohort):
    hf=Hs('input','output','restore')
    total=0;counts=None;active=0
    x=data(m)[COHORTS[cohort]];v=fixture(m)[COHORTS[cohort]]
    for pos,f in pieces(x,4096):
        w=windows(f);sel=w['flag'];n=len(sel);total+=n
        p=views(v[pos:pos+n].T.astype(np.int32))
        # The two tables have independently chosen off-branch dummy ports.
        src=p['T'];out=src.copy();rst=out.copy()
        eq(src[:,sel],w['e'][6:8,sel])
        eq(sel,p['active'])
        if sel.any():
            z={k:a[:,sel] for k,a in w.items() if k!='flag'}
            f2=p['f2'][:,sel];f3=p['f3'][:,sel]
            eq(f2,ratio(z['b'],z['a']));eq(f3,ratio(z['c'],z['b']))
            c=Ledger();u=Ledger()
            Y,E1,E2=apply(c,z,f2,f3,src[:,sel],m==18,False)
            out[:,sel]=Y
            eq(Y,z['y']);eq(Y,p['Y'][:,sel])
            eq(E1,z['p'][4:]);eq(E2,z['s'][2:])
            T,B1,B2=apply(u,z,f2,f3,Y,m==18,True)
            eq(B1,E1);eq(B2,E2)
            rst[:,sel]=T;active+=pop(sel)
            fees=dict(forward=c.counts(),reverse=u.counts())
            if counts is None:counts=fees
            else:assert fees==counts
        eq(out,p['Y']);eq(rst,src)
        for h,a in zip(hf.values(),(src,out,rst)):h.update(canonical_bytes(a))
    return dict(rows=total,active=active,unchanged=total-active,errors=0,counts=counts,hashes=hexes(hf))
def main():
    sites={}
    for m in (18,28):
        sites[str(m)]={k:test(m,k) for k in ('directed','historical','weighted')}
    counts=[s['weighted']['counts'] for s in sites.values()]
    fw=sum(x['forward']['products'] for x in counts);rev=sum(x['reverse']['products'] for x in counts)
    inv=sum(x[t]['inverses'] for x in counts for t in ('forward','reverse'))
    assert (fw,rev,inv)==(44,50,7),counts
    for s in sites.values():
        for r in s.values():
            assert r['counts']==s['weighted']['counts']
            assert r['hashes']['input']==r['hashes']['restore']
    screen=[]
    for cost in (0,66,78,102,114):
        T=42*(fw+rev)+cost*inv
        screen.append(dict(T_per_inverse=cost,T_both=T,remaining_300_T=room4()-T,whole_B=project4(T)))
    print('VERIFIED data movement with side operands',fw,rev,inv,'PROJECTED',screen)
    done4('stream',dict(sites=sites,weighted=102400,historical=14,directed=664,
             scope='Word identities across an entire left solve. Temporaries H4,H5,P2,P3 and operands spanning multiple steps are not free local inputs.'),
        dict(screen=screen,forward_M=fw,reverse_M=rev,total_I=inv,amount_saved_M=180-fw-rev,
        complete_Q=None,HMR=None,net_saving=None,new_score=None,build=False))
if __name__=='__main__':main()
