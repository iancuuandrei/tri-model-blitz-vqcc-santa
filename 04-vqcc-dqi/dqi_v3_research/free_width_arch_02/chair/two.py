# SPDX-License-Identifier: Apache-2.0
"""Connect Astra's two physical prefix cells to the compact right-child solver.
No F moments, including at the matched output and inverse. Aligned ports only."""
from base import *
from compact import solve,recover
from hybrid import extract
from pivot import TestSim
from astra_cell import check as ac
def one(n):return np.ones((1,n),np.int32)
def rank4(p):
    return np.where(p[2]!=0,2,(p[0]!=0).astype(np.int32))
def fraction(p,k):
    a,h,t,w=p
    if k==1:return a[None],np.vstack([one(len(a)),h])
    assert k==2 and t.all()
    U=np.vstack([a,np.where(a==0,t,mul(a,w))])
    V=np.vstack([one(len(a)),h^np.where(a==0,0,w),np.where(a==0,w,mul(h,w)^mul(t,I[a]))])
    return U,V
def rows(p):
    a,h,t,w=p;u,v=fraction(p,2)
    q=np.vstack([np.where(a==0,0,I[t]),np.where(a==0,I[t],mul(h,I[t]))])
    b=mul(a,I[t])[None]
    marker=plus(prod(u,q),prod(v,b));marker[2]^=1
    assert not marker.any()
    return u,v,q,b
def transfer(p,x):
    # Replace the eight gate outputs by the joint convergent plus the
    # discrepancies required by the next step. x also has the untouched tail.
    a,b=p[:4],p[4:]
    s=rank4(a);t=np.where(s==2,rank4(b),0)
    state=x.copy()
    for j,ix in groups(s+t):
        l=a[:,ix];r=b[:,ix]
        if j==0:
            state[:4,ix]=l[[0,2,1,3]]
            continue
        if j==1:
            state[:4,ix]=l
            continue
        u,v,q,g=rows(l)
        if j==2:
            # H0=H1=0.  D/A = 1+v1*z + O(z²).
            assert not r[[0,2]].any()
            state[4:8,ix]=np.vstack([r[0],r[2],r[1],r[3]^mul(v[1],r[1])])
        else:
            un,vn=fraction(r,j-2)
            u,v=ac.join(u,vn,g,un),ac.join(v,vn,q,un)
            if j==3:
                # The local discrepancy starts with zero. D/A has constant one.
                assert not r[2].any()
                state[6:8,ix]=r[2:]
        state[:2*j,ix]=np.vstack((u,v[1:]))
    return state,s+t
def make_compact(d,q,e):
    _,h,t,w=ac.first(d,q,e)
    gap=(e[0]==0)&(e[1]==0)
    return np.vstack([e[0],np.where(gap,e[2],h),t,np.where(gap,e[3],w)])
def inverse_border(d,q,e):
    # e is reconstructed only from the final right pair and the left inputs.
    first=make_compact(d,q,e)
    second=e[4:8].copy()
    ids=first[2]!=0
    if ids.any():
        u,v,b,p=rows(first[:,ids])
        D,Q=d[:,ids],q[:,ids]
        x=ac.join(D,v,Q,u)
        y=ac.join(D,b,Q,p)
        tail=series(prod(x,e[:8,ids])[4:8],D,4)
        second[:,ids]=make_compact(x,y,tail)
    return np.vstack([first,second])
def run(src,local=False):
    ranks=collections.Counter();stats=collections.Counter()
    hs=[hashlib.sha256() for _ in range(5)]
    cohort={k:[hashlib.sha256() for _ in range(3)] for k in ('weighted','historical','directed')}
    cost=None;mask=0
    for pos,s in pieces(src,4096):
        N=len(s[0]);control=np.empty((70,N),np.uint16)
        raw=np.empty_like(control);m=np.empty(N,np.int32)
        for ids,n,d,p1,q,e in packets(s):
            m[ids]=len(n)
            control[:,ids]=ac.packet(d,q,e)
            raw[:,ids]=np.vstack([d[1:],q,e])
        sim=TestSim(control,49,840);before=sim.v.copy()
        log=ac.program(sim,'twice')
        p=extract(sim.v[:96],N).astype(np.int32)
        assert before[96:]==sim.v[96:]
        gate_words=control.copy();gate_words[:8]=p
        gate_expected=np.empty_like(p)
        outputs=blank(70,N);exports=blank(70,N)
        for k,sub in groups(m):
            ids=np.arange(N)[sub];r=35-k
            d=np.vstack([one(len(ids)),raw[:k,ids]])
            q=raw[k:2*k,ids].astype(np.int32)
            x=np.vstack([p[:,ids],raw[2*k+8:,ids]])
            mid,labels=transfer(p[:,ids],x)
            ranks.update(map(int,labels))
            for step,ix in groups(labels):
                sel=ids[ix];D,Q=d[:,ix],q[:,ix]
                u,v=solve(D,Q,mid[:,ix],stats,labels[ix],start_size=4)
                outputs[:r,sel]=u;outputs[35:35+r,sel]=v[1:]
                exports[:,sel]=np.vstack([D[1:],Q,u,v[1:]])
                e=recover(D,Q,u,v)
                eq(e,raw[2*k:,sel])
                gate_expected[:,sel]=inverse_border(D,Q,e)
        eq(gate_expected,p)
        phase=0
        for bit in range(1,96,7):
            phase^=sim.v[bit];sim.z_ext(bit,sim.one)
        rev=ac.program(sim,'twice',True)
        sim.check_clean()
        assert sim.v==before and sim.phase==phase and log==rev
        assert sim.peak==889 and sim.t_count()==12124 and sim.hmr_checked_lanes==N*2248
        mask+=sim.hmr_checked_lanes
        if cost is not None:assert cost==log
        cost=log
        for h,x in zip(hs,(control,gate_words,outputs,exports,raw)):h.update(ac.dig(x))
        name='weighted' if local and pos<102400 else 'historical' if local else 'directed'
        # 25 x 4096 = 102400, so weighted and historical never share a chunk.
        if local or len(src)==631:
            for h,x in zip(cohort[name],(control,gate_words,exports)):h.update(ac.dig(x))
        if not pos:print('VERIFIED combined',len(src),dict(ranks),cost,flush=True)
    return dict(rows=len(src),first_degrees=[ranks[i] for i in range(5)],T_both=12124,peak_Q=889,
        parts_forward=cost,HMR_checks=mask,padded_sha=hs[2].hexdigest(),cohorts={k:[a.hexdigest() for a in v] for k,v in cohort.items()
        if (local and k!='directed') or (not local and k=='directed' and len(src)==631)},
        value_errors=0,phase_errors=0,dirty_scratch=0,inverse_word_errors=0)
def main():
    src=source()
    x=run(extras());y=run(small(src),True)
    print('VERIFIED',x,y,flush=True)
    if '--fast' in sys.argv:return
    g=read(ROUND/'receipts'/'window.json')['VERIFIED']
    f=read(ROUND/'astra_cell'/'receipt.json')['VERIFIED']
    assert x['padded_sha']==g['designed']['child_padded_sha']
    assert y['padded_sha']==g['local']['child_padded_sha']
    for k in ('weighted','historical'):
        m=f['cohorts'][k]['sha256']
        assert y['cohorts'][k]==[m['input'],m['twice'],f['cohorts'][k]['word_output_sha256']]
    write('two',dict(scope='Physical first two cells with aligned inputs, decoded by a word-only continuation on E. Return recomputed from final u,v. No charge inferred for decoding, routing or internal steps.',
        weighted=102400,historical=14,source_hash=sha(src),designed=x,local=y,HMR_checks=x['HMR_checks']+y['HMR_checks']),
        dict(full_T=None,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
