# SPDX-License-Identifier: Apache-2.0
"""Exact obstruction and boundary defect for moving q through direct_cross in #76."""
from fixtures76 import *
from itertools import combinations
def rank(rows):
    piv={}
    for a in rows:
        a=list(a)
        for i in range(len(a)):
            x=a[i]
            if not x:continue
            if i not in piv:
                piv[i]=[M.div(v,x) for v in a];break
            a=[u^M.mul(x,v) for u,v in zip(a,piv[i])]
    return len(piv)
def algebra(ds,i):
    # All quadratics M_j=X^2+X+delta_j. Projections are in the common polynomial coordinates.
    tail=ds[i+1:];delta=ds[i];s=2*len(tail)
    poly=[1]
    for d in tail:poly=M.pmul(poly,[d,1,1])
    assert len(poly)==s+1
    R0=M.pmod(poly,[delta,1,1])
    assert len(R0)==1 and R0[0]
    def rem(j,d):return (M.pmod([0]*j+[1],[d,1,1])+[0,0])[:2]
    def mv(a,b,d):
        u,v=a;x,y=b
        return M.mul(u,x)^M.mul(d,M.mul(v,y)),M.mul(u,y)^M.mul(v,x)^M.mul(v,y)
    def sq(a):return M.mul(a,a)
    def sumx(xs):
        a=0
        for v in xs:a^=v
        return a
    weights=[M.div(R0[0],M.mul(delta^d,prodK(d^k for k in tail if k!=d))) for d in tail]
    cby=[[rem(j,d) for j in range(s+2)] for d in tail]
    cols=[[],[]]
    for l,d in enumerate(tail):
        for basis in ([1,0],[0,1]):
            z=[mv(x,basis,d) for x in cby[l]]
            for v in (0,1):
                cols[v].append([M.mul(weights[l],mv(q,y,delta)[v]) for q in ([1,0],[0,1]) for y in z])
    # Literal point forms used by xform_gf16 for E.
    g=next(t for t in range(2,4096) if sq(sq(t))^t^1==0)
    pts=[sumx(prodK([g]*j) for j in range(4) if x>>j&1) for x in range(1,16)][:s+1]
    assert len(set(pts))==s+1
    e=[]
    for t in pts:
        x=[prodK([t]*j) for j in range(s+2)]
        e.append(x+[M.mul(t,f) for f in x])
    recover=[[mv(q,rem(j,delta),delta)[v] for q in ([1,0],[0,1]) for j in range(s+2)] for v in (0,1)]
    both=cols[0]+cols[1]
    print("ranks",i,s,rank(both),rank(e+both),rank(e+recover),rank(e+recover+cols[1]),rank(e+recover+both))
    assert rank(both)==2*s and rank(e+both)==2*s+3
    assert rank(e+recover)==s+3 and rank(e+recover+cols[1])==s+3
    assert rank(e+recover+both)==2*s+3
    # In the independent scalar-product model there are 2s+3 q*C products, plus at least 2s+1 for the two payloads, jointly.
    # At full flattening rank the 2-by-s matrix times s-by-2 matrix tensor cannot have a rank-one left slice.
    # Credit both post-products, the entire q*C residue restoration, and even an HMR on its output.
    old=42*(s+1)+99+2*(min(42*(s+1),99*(s//2))+99)
    floor=42*(2*s+3)+42*(2*s+1)
    return dict(level=i,tail_words=s,root_delta=delta,R0=R0[0],weights=weights,qC_for_two_outputs=rank(both),
        with_e=rank(e+both),e_with_restored_head=rank(e+recover),available_high_row=rank(e+recover+cols[1])==rank(e+recover),
        new_independent_directions=s,baseline_including_generous_residue=old,restricted_floor=floor,optimistic_margin_T=old-floor)
def prodK(seq):
    z=1
    for v in seq:z=M.mul(z,v)
    return z
def rx(a,b,d):
    t=mul(a[1],b[1])
    return np.array([mul(a[0],b[0])^mul(d,t),mul(a[1],b[0])^mul(a[0],b[1])^t])
def ev(a,d):return divmod2(a,d)[0]
def div(a,b,d):
    n,c=ratio(a,b,d);assert c.all()
    return mul(n,I[c])
def run(batch,stats,ds,table,extra,probe=None):
    D,N=batch[:,:36].T.astype(np.int32),batch[:,36:].T.astype(np.int32)
    a,v=S[D[1::2]],S[D[::2]]
    lead=I[a[-1]];assert lead.all()
    ga=mul(v[-1],lead);upper=mul(S[N[-1]],lead)
    b=(v^mul(a,ga))[:-1]
    Y=[(S[N[::2]]^mul(upper,a))[:-1],S[N[1::2]]]
    frames=[]
    for i,d in enumerate(ds):
        r,c=stress.step(a,b,d);q,e=stress.step(b,c,d)
        heads=[];low=[]
        for z in Y:
            hh,t=stress.step(z,c,d)
            heads.append(hh);low.append(t)
        assert np.array_equal(ev(b,d),rx(q,ev(c,d),d))
        stats[i]['C_high_zero']+=int((c[-1]==0).sum())
        stats[i]['B_high_zero']+=int((b[-1]==0).sum())
        stats[i]['q1_zero']+=int((q[1]==0).sum())
        frames.append((r,q,c,heads))
        a,b,Y=c,e,low
    assert b[0].all()
    # Recreate the centre on the actual two rows, then roll back through the same cross interface.
    tau=[mul(y[0],I[b[0]]) for y in Y]
    sig=[np.zeros_like(t) for t in tau]
    slots=[[None]*8 for _ in range(2)]
    for i in reversed(range(8)):
        r,q,c,h=frames[i];d=ds[i]
        for j in (0,1):
            top=h[j]^mul(q,tau[j])
            sig[j]^=top[1]
            tau[j]^=mul(r[1],sig[j])
            if i==7:
                slots[j][i]=div(top,rx(ev(c,d),q,d),d)
                continue
            z=np.zeros_like(top);zq=np.zeros_like(top);fix=np.zeros_like(top[0])
            rec=table[i]
            for l,w in enumerate(rec['weights'],i+1):
                Cj=ev(c,ds[l])
                p0=rx(Cj,slots[j][l],ds[l])
                z^=mul(p0,w)
                zq^=mul(rx(rx(q,Cj,ds[l]),slots[j][l],ds[l]),w)
                fix^=mul(w,mul(d^ds[l],p0[1]))
            ref=rx(q,z,d)
            correction=mul(q[1],fix)
            assert np.array_equal(zq[1],ref[1]) and np.array_equal(zq[0]^correction,ref[0])
            a0=mul(top,rec['R0'])
            den=rx(ev(c,d),q,d)
            if probe is not None:probe(i,j,top,a0^ref,den)
            slot=div(a0^ref,den,d)
            wrong=div(a0^zq,den,d)
            errs=(slot!=wrong).any(axis=0)
            assert np.array_equal(errs,correction!=0)
            stats[i]['payloads']+=len(errs)
            stats[i]['uncorrected_differences']+=int(errs.sum())
            if i==0 and j==0 and errs.any() and not extra:
                ix=int(np.flatnonzero(errs)[0])
                extra.update(level=i,row=j,q=q[:,ix].tolist(),naive=zq[:,ix].tolist(),required=ref[:,ix].tolist(),defect=int(correction[ix]),slot=slot[:,ix].tolist(),wrong=wrong[:,ix].tolist(),input=batch[ix].tolist())
            slots[j][i]=slot
    # Independent end condition: D' K = product_i(M_i)^2 N mod D.
    L=[1]
    for d in ds:L=M.pmul(L,[d,1,1])
    def reconstruct(terms):
        coeff=np.zeros((16,len(D[0])),np.int32)
        for i,d in enumerate(ds):
            b0,r0=M.pdivmod(L,[d,1,1]);assert not M.trim(r0)
            v0=M.pmod(b0,[d,1,1]);assert len(v0)==1 and v0[0]
            coeff^=stress.prod(np.array(b0,dtype=np.int32)[:,None],mul(M.inv(v0[0]),terms[i]))
        return coeff
    A,V=S[D[1::2]],S[D[::2]]
    if probe is not None:probe(-1,frames,A,V,ga,upper,slots)
    ep=[];op=[];tv=[]
    for i,d in enumerate(ds):
        a,b=ev(A,d),ev(V,d)
        u,t=slots[0][i],slots[1][i]
        vv=rx(a,t,d)
        ep.append(rx(b,u,d)^np.array([mul(d,vv[1]),vv[0]^vv[1]]))
        op.append(rx(a,u,d)^rx(b,t,d))
        tv.append(vv)
    B=np.array(L,dtype=np.int32)[:,None]
    E=stress.plus(reconstruct(ep),stress.prod(B,np.array([upper^mul(ga,tau[0])^reconstruct(tv)[-1],tau[1]])))
    O=stress.plus(reconstruct(op),mul(B,tau[0]^mul(ga,tau[1])))
    out=np.zeros_like(N);out[::2]=mul(E,E);out[1::2]=mul(O,O)
    check=stress.plus(stress.prod(stress.lift(D[1::2]),out),stress.prod(stress.lift(mul(B,B)),N))
    assert not stress.divide(check,mul(D,I[D[-1]]))[1].any()
    return out.T.astype(np.uint16)
def main():
    fast='--fast' in sys.argv
    from native76 import native
    a=native(fast);ds=places()
    table=[algebra(ds,i) for i in range(7)]
    shaout=hashlib.sha256();batches=[];witness={}
    nreg=len(a)-14
    for x in [a[:nreg],a[nreg:]]:
        vals=[collections.Counter() for i in range(8)]
        for t in range(0,len(x),2048):
            out=run(x[t:t+2048],vals,ds,table,witness)
            shaout.update(out.tobytes())
        batches.append([dict(v) for v in vals])
    margin=sum(max(0,v['optimistic_margin_T']) for v in table)
    print("VERIFIED cross defect",nreg,14,[v['optimistic_margin_T'] for v in table],batches[0][0],witness['defect'],flush=True)
    if fast:return
    save("cross_move",dict(VERIFIED=dict(scope="Exact field flattenings, reconstructed #76 S3 words, two payloads, seven levels, final modular equality. No physical candidate.",weighted=nreg,historical=14,sha_input=sha(a),sha_output=shaout.hexdigest(),results=batches,witness=witness,corrected_errors=0,modular_errors=0),
        PROJECTED=dict(model="Reassociate q*C completely before both y contractions, same scalar semantics including E and head, scalar products at 42 T separately charged",levels=table,one_side_optimistic_T=margin,optimistic_both_if_perfect_symmetry_T=2*margin,net_saving=None,build=False)))
if __name__=="__main__":main()
