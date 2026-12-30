# SPDX-License-Identifier: Apache-2.0
r"""One diagonal of residuals in the ordinary DQI prefix 0 -> 9.
Run only with python -I -B ..\guard.py check.py from the assigned folder.
Apache-2.0 kernels for 0 -> 7, field arithmetic and exact HMR simulator
are imported read-only. Neither gate program receives reference data.
"""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import seven as j
from astra_seven import check as core
from pivot import xorprod, payprod
from rows35 import wire_layout, make, clear, pack, equal, pa, row, row2
from unit import mask
from hwalk import encodeH


np, ag, mul, sq = j.np, j.ag, j.mul, j.sq
HERE = Path(__file__).resolve().parent
C, TARGET, N, WIDTH = 852, 20346, 103078, 8192

def tmp(s,x,y,squared=False):
    a=s.alloc(12)
    if squared: ag.times_square(s,x,y,a)
    else: xorprod(s,x,y,a)
    return a

def forget(s,x,y,a,squared=False):
    ms=s.hmr(a)
    if squared: ag.times_square(s,x,y,ms,True)
    else: payprod(s,x,y,ms)
    s.settle(ms)

def pair(s,r,coeff,out):
    for x,z in zip(coeff,out,strict=True):
        ag.times_square(s,r,x,z)

def field_terms(s,r,pairs,exponent,pay):
    # XOR sum (x*y)^(2^e) into a word, or pay its signs bilinearly.
    ops=ag.square_ops()*exponent
    for x,y in pairs:
        if ops:
            s.apply_linear(x,ops)
            s.apply_linear(y,ops)
        (payprod if pay else xorprod)(s,x,y,r)
        if ops:
            s.apply_linear(y,ops[::-1])
            s.apply_linear(x,ops[::-1])

def diagonal(s,d,q,h,r,pay=False):
    """W_i=e_i[7-i]. All source words are pre-pivot. One helper at most."""
    i=len(q)
    k=7-i
    assert 1<=i<=6
    def terms(j):
        return [(d[t],h[j-t]) for t in range(min(i,j)+1)]
    field_terms(s,r,terms(k),0,pay)
    if i==1:
        # q=1 so e2^2 contributes a sum of squares plus e0^4.
        field_terms(s,r,terms(2),1,pay)
        field_terms(s,r,terms(0),2,pay)
        return
    for j0 in range(k//2):
        a=k-2-2*j0
        if a>=i: continue
        assert j0<=1
        e=s.alloc(12)
        field_terms(s,e,terms(j0),0,False)
        ag.times_square(s,e,q[a],r,pay)
        signs=s.hmr(e)
        field_terms(s,signs,terms(j0),0,True)
        s.settle(signs)

def erase_diag(s,d,q,h,r):
    ms=s.hmr(r)
    diagonal(s,d,q,h,ms,True)
    s.settle(ms)

def project_low(s,d,q,p,dst):
    # (d*q mod z^2) p^2; p is already zero on every bypass.
    if len(q)==1:
        pair(s,p,d,dst)
        return
    a=tmp(s,p,d[0],True)
    xorprod(s,a,q[0],dst[0])
    xorprod(s,a,q[1],dst[1])
    forget(s,p,d[0],a,True)
    a=tmp(s,p,d[1],True)
    xorprod(s,a,q[0],dst[1])
    forget(s,p,d[1],a,True)

def first(s,h,packet,back,bill):
    # g_{-1}=0, d1=0. Only S7 enters the new calculation.
    x,y=h[:2]
    if not back: packet=make(s,x)
    v=tmp(s,packet,y,True)
    if back: pa.pair_move(s,packet,x,y,v)
    def extend():
        s.capture=False
        t=s.t_count()
        z=tmp(s,packet,h[7])
        pair(s,z,h[:4],h[14:18])
        forget(s,packet,h[7],z)
        bill['projection']=s.t_count()-t
        s.capture=True
    if not back: extend()
    for k in (range(1,7) if back else range(6,0,-1)):
        pair(s,h[k],[packet,v],h[2*k:2*k+2])
    if back: extend()
    else: pa.pair_move(s,packet,x,y,v)
    pa.erase_y(s,packet,y,v)
    if back:
        clear(s,x,packet)
        return None
    return packet

def project(s,d,q,h,u,bill):
    """An XOR involution. W_i alone generates both correction pairs.
    p=W/d0, a=p/d0, w=a/H0. Keep one protected word when changing
    reciprocals. All uses of w, p, a vanish on the disabled lanes.
    """
    i=len(q)
    block=h[14-2*i:18-2*i]
    x,y=h[:2]
    t=s.t_count()
    r=s.alloc(12)
    diagonal(s,d,q,h,r)
    p=tmp(s,u,r)
    erase_diag(s,d,q,h,r)
    bill['source']=s.t_count()-t
    t=s.t_count()
    project_low(s,d,q,p,block[2:])
    a=tmp(s,u,p)
    forget(s,d[0],a,p)
    clear(s,d[0],u)
    ri=pa.rcpt(s,x,False)
    w=tmp(s,ri,a)
    forget(s,x,w,a)
    bill['prepare']=s.t_count()-t
    t=s.t_count()
    z=tmp(s,d[0],w)
    pair(s,z,h[:2],block[:2])
    if i<6:
        # g_{i+1} plus M_i² g_i collapses to two scaled pairs.
        pair(s,z,h[2:4],block[2:])
        forget(s,d[0],w,z)
        z=tmp(s,d[1],w)
        pair(s,z,h[:2],block[2:])
        forget(s,d[1],w,z)
    else:
        # End condition g_7=0: (d0*y*w/x)^2 (x,y). In particular
        # h[2:4] is NOT read as a source on this row.
        forget(s,d[0],w,z)
        b=tmp(s,ri,w)
        forget(s,x,b,w)
        pa.unrcpt(s,x,ri,False)
        z=tmp(s,y,b)
        zz=tmp(s,d[0],z)
        pair(s,zz,h[:2],block[2:])
        forget(s,d[0],z,zz)
        forget(s,y,b,z)
        ri=pa.rcpt(s,x,False)
        w=tmp(s,x,b)
        forget(s,ri,w,b)
    bill['updates']=s.t_count()-t
    t=s.t_count()
    a=tmp(s,x,w)
    forget(s,ri,a,w)
    pa.unrcpt(s,x,ri,False)
    u=make(s,d[0])
    p=tmp(s,d[0],a)
    forget(s,u,p,a)
    bill['recover_scale']=s.t_count()-t
    t=s.t_count()
    ms=s.hmr(p)
    r=s.alloc(12)
    diagonal(s,d,q,h,r)
    payprod(s,u,r,ms)
    s.settle(ms)
    erase_diag(s,d,q,h,r)
    bill['recover_source']=s.t_count()-t
    bill['projection']=sum(bill.values())
    return u

def change(s,d,q,h):
    """X <-> H, before and after the final two existing H rows."""
    p,close=mask(s,C,h[0])
    project_low(s,d,q,p,h[2:4])
    close()


def references(n):
    # Reference only: reconstruct the FULL e diagonal from original moments.
    _,steps=wire_layout()
    src=np.ones((n,71),np.uint16)
    flags=np.zeros(n,np.uint16)
    state=np.zeros((9,n,20),np.uint16)
    hv=np.zeros((n,4),np.uint16)
    extra=[]
    defective=0
    for pos,v,sel,A,B,T,D,Q in j.batches7():
        if pos>=n: break
        count=min(n-pos,len(sel))
        hit=sel[:count]
        sl=slice(pos,pos+count)
        flags[sl]=hit
        src[sl,1:]=v['S'][:,:count].T
        state[:,sl,:19]=src[sl,:19]
        hv[sl]=src[sl,15:19]
        if not hit.any(): continue
        ix=np.flatnonzero(hit)+pos
        w=j.subset(v,np.flatnonzero(hit))
        S=w['S']
        size=len(ix)
        defective+=j.pop(A[7,:size]==0)
        W=[]; Z=[]; G=[]; F=[]; base=[]
        for i in range(10):
            d,q=j.rows6(w,i)
            if i==7:
                j.eq(d,A[:,:size]);j.eq(q,B[:,:size])
            if i==9:
                j.eq(d,D[:,:size]);j.eq(q,Q[:,:size])
                base.append((d,q,d[:0]))
                continue
            e=np.stack([np.bitwise_xor.reduce(mul(d,S[i+r:2*i+r+1][::-1]),axis=0)
                        for r in range(18-2*i)])
            h=encodeH(d,q,e)
            if i<=7:
                W.append(e[7-i])
            if i<7:
                Z.append(e[8-i])
                f=w['f'][i]
                F.append(f)
                g=mul(f,sq(j.I[f[0]]))
                j.eq(g,mul(h[:2],sq(d[0])))
                G.append(g)
            if i==7:
                X=ag.solve(e,d,4)
                hv[ix]=h.T
                j.eq(h[2:]^X[2:],mul(G[6],sq(W[7])))
            base.append((d,q,h))
        part=S[14:18].copy()
        vecs={k:[] for k in ('neighbours','W','alpha','main','Z','coeff','aux')}
        for i in range(7):
            f,g=F[i],G[i]
            p=mul(g,sq(W[i-1])) if i else j.blank(2,size)
            c=mul(g,sq(mul(f[1],W[i])))
            z=mul(g,sq(W[i+1]))
            j.eq(p^c^z,mul(f,sq(Z[i])))
            if i: vecs['neighbours'].append(p)
            vecs['neighbours'].append(z)
            if i:
                vecs['W'].append(W[i][None,:])
                vecs['Z'].append(Z[i][None,:])
            k=mul(g,sq(f[1]))
            if i: k^=G[i-1]
            if i<6: k^=G[i+1]
            a=mul(f,sq(W[i]))
            b=mul(k,sq(W[i]))
            part[:2]^=a
            part[2:]^=b
            vecs['alpha'].append(a)
            vecs['main'].append(c)
            vecs['coeff'].append(k)
            vecs['aux'].append(g)
            state[i,ix,15:19]=part.T
        j.eq(part,X)
        for k in range(1,10):
            d,q,h=base[k]
            r=max(0,14-2*k) if k<8 else 2*(9-k)
            di,qi,hi=steps[k]
            phys=[a[0]//12 for a in di+qi+hi[:r]]+[19]
            state[k-1][np.ix_(ix,phys)]=np.vstack((d,q,h[:r],j.I[d[0]])).T
        if pos<WIDTH:
            # Include holes as zeroes; ranks below are restricted to active lanes.
            extra.append((ix[ix<WIDTH],{k:np.vstack(a)[:,:int((ix<WIDTH).sum())].astype(np.uint16)
                                        for k,a in vecs.items()}))
    return src,flags,state,hv,extra,defective

class Trace(pa.g.ExactGateSim):
    """Observe baseline products for the rank witness. No gate access to these."""
    capture=False
    def ccx(self,i,j,k):
        if self.capture:
            self.products.append((self.sample & self.v[i]) & self.v[j])
        super().ccx(i,j,k)

def gates(n):
    src,flags,state,hv,extra,defective=references(n)
    words,steps=wire_layout()
    c=int.from_bytes(np.packbits(flags,bitorder='little').tobytes(),'little')
    s=Trace(pack(src.T)+[c],n,36,853)
    orig=s.v.copy()
    s.sample=c&((1<<WIDTH)-1)
    def compare(k,t,height='X'):
        expected=pack(state[k-1].T if height=='X' else hcut.T)
        for z,reg in enumerate(words[:19]+[t]):
            for b,wire in enumerate(reg):
                diff=s.v[wire]^expected[12*z+b]
                assert not diff,(k,height,z,b,diff.bit_count())
        assert s.live==865 and s.v[228:853]==orig[228:853]
        assert s.phase==phase and not s.hmr_targets and not s.hmr_paid
        assert all(not s.v[z] for z in s.spare)
    hcut=state[6].copy()
    hcut[:,15:19]=hv
    def run(t,back):
        stamps={}
        s.products=[]
        for i in (range(8,-1,-1) if back else range(9)):
            d,q,h=steps[i]
            if back: compare(i+1,t)
            b={}
            start=s.t_count()
            if i==7 and not back:
                change(s,d,q,h)
                b['change']=s.t_count()-start
                compare(7,t,'H')
            if 1<=i<7 and not back:
                t=project(s,d,q,h,t,b)
            s.capture=i<7
            if i==0:
                t=first(s,h,t,back,b)
            elif i<5:
                t=core.step(s,d,q,h,t,back)
            elif i in (5,7):
                t=row2(s,d,q,h[0],h[1],t,back,h[2:4])
            else:
                t=row(s,d,q,h[0],h[1],t,back)
            s.capture=False
            if 1<=i<7 and back:
                t=project(s,d,q,h,t,b)
            if i==7 and back:
                compare(7,t,'H')
                mark=s.t_count()
                change(s,d,q,h)
                b['change']=s.t_count()-mark
            if not back: compare(i+1,t)
            b['total']=s.t_count()-start
            b['core']=b['total']-b.get('projection',0)-b.get('change',0)
            stamps[str(i)]=b
        return t,stamps,s.products

    phase=0
    t,fw,F=run(None,False)
    clear(s,steps[9][0][0],t)
    s.check_clean()
    f=s.t_count()
    result=src.copy()
    result[:,:19]=state[8,:,:19]
    equal(s,words,result.T)
    assert s.v[C]==c and s.phase==0
    ops=s.ops.copy()
    mid=s.next_mid
    phase=ag.phase_probe(s,853)
    after=s.ops.copy()
    t=make(s,steps[9][0][0])
    t,bw,B=run(t,True)
    assert t is None
    r=ag.measurement(s,orig,phase,ops,mid,n,f,s.t_count()-f,after)
    assert not s.hmr_paid
    for tab,cc,edge,ref in [(fw,F,39,7083),(bw,B,69,7143)]:
        assert len(cc)==sum(tab[str(k)]['core'] for k in range(7))==ref-edge
        assert tab['7']['core']+tab['8']['core']==1653
        assert tab['7']['change']==222
    assert sum(a['total'] for a in fw.values())+39==f
    assert sum(a['total'] for a in bw.values())+69==r['return_T']
    r.update(forward_rows=fw,return_rows=bw,forward_close_T=39,return_open_T=69,
             active=j.pop(flags),off=j.pop(flags==0),active_A7_zero=defective,
             active_cohorts={tag:j.pop(flags[sl]) for tag,sl in j.COHORTS.items() if tag!='all'},
             input_sha=j.sha(src),control_sha=j.sha(flags),output_sha=j.sha(result),
             checked_both_senses=list(range(1,10)),cut_sha={str(i+1):j.sha(a) for i,a in enumerate(state)},
             H_at_7_sha=j.sha(hcut))
    if n==N:
        old=j.rec6('recent')['VERIFIED']['sites']['7']
        assert r['control_sha']==old['control_sha'] and r['output_sha']==old['rows_E']['output_hash']
        assert (r['active'],r['off'],defective)==(102209,869,28)
    print('GATES',n,f,r['return_T'],r['peak_Q'],r['sign_lane_pairs'],flush=True)
    return r,(src[:WIDTH].copy(),state[6,:WIDTH].copy(),extra,s.sample,F,B)




def add_vectors(basis,vecs):
    for x in vecs:
        while x:
            k=x.bit_length()
            y=basis.get(k)
            if y is None:
                basis[k]=x
                break
            x^=y
    return len(basis)

def witness(src,cut,parts,sample,F,B):
    """Grant every CCX product of the existing 0..7 kernels at all times.
    Work on real lanes, with a constant row, so this is a binary affine test.
    """
    assert len(src)==WIDTH
    vec={}
    for key in parts[0][1]:
        a=np.zeros((len(parts[0][1][key]),WIDTH),np.uint16)
        for ix,w in parts: a[:,ix]=w[key]
        vec[key]=[x&sample for x in pack(a)]
    assert len(vec['alpha'])==len(vec['main'])==14*12
    ans=dict(first_weighted=WIDTH,active_sample=sample.bit_count(),
             active_bits_sha=j.sha(np.frombuffer(sample.to_bytes(WIDTH//8,'little'),np.uint8)),
             directions={})
    for key,entry,products in [('forward',src,F),('return',np.column_stack((cut,src[:,19:])),B)]:
        base={}
        data=add_vectors(base,[sample]+[sample&v for v in pack(entry.T)])
        before=add_vectors(base,products)
        # p_i and z_i gratis: relocating either of the two cross-time
        # summands has no effect in the quotient by this enlarged space.
        all_free=add_vectors(base,vec['neighbours'])
        pr=base.copy()
        diag=add_vectors(pr,vec['W'])
        first=add_vectors(pr,vec['alpha'])
        second=add_vectors(pr,vec['main'])
        both=add_vectors(pr,vec['Z'])
        coeff=add_vectors(pr,vec['coeff'])
        aux=add_vectors(pr,vec['aux'])
        delta=second-all_free
        dirs=dict(inputs_plus_constant=data,ccx_count=len(products),
                  all_core_products=before,plus_free_neighbours=all_free,
                  plus_W=diag,plus_first_pair=first,plus_central_part=second,
                  plus_Z=both,plus_shifted_coefficients=coeff,plus_g=aux,
                  mixed_delta_bits=delta,mixed_min_M=(delta+11)//12,
                  direct_delta_bits=both-all_free,
                  direct_min_M=(both-all_free+11)//12,
                  single_diagonal_per_row_with_coefficients_delta_bits=coeff-(both-second)-all_free,
                  single_diagonal_per_row_with_coefficients_min_M=(coeff-(both-second)-all_free+11)//12)
        ans['directions'][key]=dirs
        print('RANK',key,dirs,flush=True)
    for model in ('mixed','direct','single_diagonal_per_row_with_coefficients'):
        m=sum(d[model+'_min_M'] for d in ans['directions'].values())
        ans[model+'_both_M']=m
        ans[model+'_closed_floor_T_at_42']=14226+2*1653+42*m
    ans['scope']=('Unchanged 0→7 and H pivots 7→9. Each row makes W and updates both accumulator pairs. '
        'Direct forms Z too. Mixed may redistribute the neighbour terms of any subset of the seven rows. '
        'The last model also exposes the shifted coefficient pair. Bound only for added field products '
        'with affine binary maps and no extra nonlinear primitives. Free X/H conversion in these floors.')
    return ans

def write(file,obj):
    (HERE/file).write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False,indent=2)+'\n',encoding='utf-8')

def main():
    r,data=gates(N)
    rank=witness(*data)
    a,b=r['forward_T'],r['return_T']
    old=14226
    proj=[sum(d.get('projection',0) for d in r[key].values())
          for key in ('forward_rows','return_rows')]
    assert proj[0]==proj[1]
    assert a+b==old+2*1653+sum(proj)+444
    assert a==7083+proj[0]+222+1653 and b==7143+proj[1]+222+1653
    scope='DQI 0→9 pe S brut, control comun furnizat pentru nouă trepte unitare, identitate la c=0. Pachet închis.'
    price=dict(target_exclusive_T=TARGET,total_T=a+b,over_threshold_T=a+b-TARGET,
               passes=a+b<TARGET,base_0_to_7_T=old,base_7_to_9_H_T=3306,
               exclusive_room_for_extension_T=TARGET-old-3306,projection_each_T=proj[0],
               X_H_each_T=222,masked_X0_each_T=12,low_product_each_T=210,
               price_above_closed_0_to_7_T=a+b-old,packet_close_plus_open_T=108)
    width=dict(data_words=71,word_bits=12,control=1,extra_bits_including_packet=36,
               persistent_new_words=0,repurposed_suffix_words=4,
               local_W_words=1,scratch_bits_with_packet=24,peak_Q=r['peak_Q'])
    v=dict(scope=scope,measured=r,cost=price,width=width,rank_word_model=rank)
    missing=['Generarea controlului, opririle și salturile, rutarea coerentă.',
             'Integrarea celorlalte tăieturi, a ieșirii și a S3, lățimea globală.',
             'Limita de rang nu acoperă schimbarea nucleului, acumulările grupate sau porți binare arbitrare.']
    p=dict(build=False,net_saving=None,complete_Q=None,new_score=None,
           complete_T=None,missing=missing,rank_model_gates=None,rank_model_HMR=None,
           rank_model_global_Q=None)
    summary={k:r[k] for k in ('rows','active','off','active_A7_zero','forward_T','return_T',
                             'peak_Q','sign_lane_pairs','output_sha')}
    summary.update(price)
    summary['rank_mixed_closed_floor_T_at_42']=rank['mixed_closed_floor_T_at_42']
    hand=dict(track='astra_look',scope=scope,verified=summary,projected=p,
              missing=missing,build=False,net_saving=None)
    write('receipt.json',dict(VERIFIED=v,PROJECTED=p))
    write('handoff.json',hand)
    print('VERIFIED',price,flush=True)

if __name__=='__main__': main()

