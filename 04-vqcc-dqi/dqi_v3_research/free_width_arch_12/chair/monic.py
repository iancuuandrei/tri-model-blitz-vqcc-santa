# SPDX-License-Identifier: Apache-2.0
"""A directly monic padded input leaves exactly 70 data registers. The implicit
leading coefficient is actually allocated on the turnaround and is charged
against the width. Test all monomial masks even on long upstream gaps.
"""
from deferred import *
from full_path import no_scratch,scan
from dense_scan import reference,inspect_scan

def monic_edge(s,A,B,V,up,rev):
    if not up:
        linear(s,'pack',V,False,rev);linear(s,'top',V,False,rev)
    for i,b in enumerate(B[:-1]):
        xorprod(s,A[-1],b,A[i])
        fanproduct(s,b,V[-1],tuple(map(int,mp.TOP[:,i])),V[:-1],up!=rev)
    if up:
        linear(s,'top',V,True,rev);linear(s,'pack',V,True,rev)

def raw(s,w,back):
    d=w[:36];payload=w[36:]
    if not back:sqrt_words(s,w)
    for x,y in zip(payload[:34:2],d[1:35:2],strict=True):xorprod(s,payload[34],y,x)
    if back:sqrt_words(s,w,True)
    no_scratch(s)

def exit_row(s,w,back):
    d=w[:36];payload=w[36:]
    if back:sqrt_words(s,w)
    def last():
        for x,y in zip(d[2::2],payload[1:34:2],strict=True):xorprod(s,x,y,payload[-1])
    if not back:last()
    triangle(s,d[::-1][1:],payload[:34],1,back)
    if back:last()
    if not back:sqrt_words(s,w,True)
    no_scratch(s)

def cases_monic(quick):
    src,p=dw.data()
    cachefile=ROOT12/'tmp'/'K12.bin'
    assert digest(cachefile)==read(ROOT12/'receipts'/'quadratic.json')['VERIFIED']['fixture_sha256']
    K=np.memmap(cachefile,dtype='<u2',mode='r',shape=(103078,35))
    start=0;buffers=[[],[],[]];stats={};roots=0
    for name in ('historical','directed','weighted'):
        actual=data6()[COHORTS[name]]
        l=len(actual);take=np.arange(l)
        if quick and name=='weighted':take=np.arange(0,l,79)
        ct=Counter();hh=Hs('monic_DP','D_K','raw')
        for ix in range(0,len(take),2048):
            sample=take[ix:ix+2048]
            mask=sample+start
            rr=actual[sample,:70].T.astype(np.int32)
            D=src[mask,:36].T.astype(np.int32)
            r=I[D[35]]
            d=mul(D,r);a=mul(p[mask].T,r)
            assert (d[35]==1).all()
            # The input pair is independently consistent with the raw series.
            n=len(sample);rec=blank(70,n)
            rec[:35]=a[::-1]
            for t in range(70):
                k=min(35,69-t)
                if k:rec[t+1:t+k+1]^=mul(d[34::-1][:k],rec[t])
            eq(rec,rr)
            h=first(d);m=35-h
            x=np.vstack((d[:35],a));y=np.vstack((d,K[mask].T))
            ct['rows']+=len(m);ct['roots']+=int(m.sum())
            ct['initial_scale_not_unit']+=int((r!=1).sum())
            roots+=int(m.sum())
            for hb,z in zip(hh.values(),(x,y,rr)):hb.update(canonical_bytes(z))
            for dst,z in zip(buffers,(x,y,rr[[0,11,45,69]])):dst.append(z.T.astype(np.uint16))
        start+=l
        stats[name]=dict(counts=dict(ct),hashes=hexes(hh))
    x,y,v=(np.vstack(z) for z in buffers)
    return x,y,v,stats,roots

def front(s,x,back):
    if back:
        s.x(x[35][0]);s.release(x[35])
    else:
        z=s.alloc(12);s.x(z[0])
        return x[:35]+[z]+x[35:]

def program_monic(t,want,raw_data,roots,scanner,cap=877):
    n=len(t);regs=[list(range(12*i,12*(i+1))) for i in range(70)]
    s=g.ExactGateSim(pack(t.T),n,cap-840,840)
    before=s.v.copy();parts={}
    def charge(key,op,*args,**kw):
        t=s.t_count();result=op(s,*args,**kw)
        parts[key]=s.t_count()-t
        return result
    d=front(s,regs,False)
    p=order(d)
    charge('inlet',raw,d,False)
    charge('common',late,d,False,edge=monic_edge)
    charge('outlet',exit_row,p,False)
    midwire=p[:36]+p[36:][::-1]
    equal(s,midwire,want.T);no_scratch(s)
    pending=s.hmr_targets.copy(),s.hmr_paid.copy()
    a=s.t_count();mid=s.next_mid;ops=s.ops.copy()
    if scanner is None:phase,extra=ag.phase_probe(s,852),dict(scan_T=0,scan_masks=0,nonzero_points=0)
    else:phase,extra=scanner(s,midwire[:36],midwire[36:],raw_data,roots)
    parts['scan']=s.t_count()-a
    equal(s,midwire,want.T)
    assert (s.hmr_targets,s.hmr_paid)==pending
    after=s.ops.copy();mid2=s.next_mid
    charge('undo_outlet',exit_row,p,True)
    charge('undo_common',late,d,True,edge=monic_edge)
    charge('undo_inlet',raw,d,True)
    front(s,d,True)
    assert s.v==before and s.phase==phase
    s.check_clean()
    assert s.hmr_checked_lanes==s.next_mid*n and sum(parts.values())==s.t_count()
    rec=dict(rows=n,peak_Q=s.peak,forward_T=a,return_T=s.t_count()-a-parts['scan'],total_T=s.t_count(),parts=parts,
         HMR_forward=mid,HMR_return=s.next_mid-mid2,pending_at_entry=len(pending[0]),sign_lane_pairs=s.hmr_checked_lanes,
         forward_ops=dict(ops),scan_ops=dict(after-ops),return_ops=dict(s.ops-after),input_sha=sha(t),output_sha=sha(want),
         failed_values=0,failed_phases=0,unclean_scratch=0,**extra)
    print('VERIFIED',n,rec['peak_Q'],rec['total_T'],parts,rec['sign_lane_pairs'],extra,flush=True)
    return rec

def verify_monic(dense):
    check7();quick='--fast' in sys.argv
    x,y,v,stats,hits=cases_monic(quick)
    print('PORT',{k:a['counts'] for k,a in stats.items()},flush=True)
    if dense:
        oracle=reference(quick);n=oracle[2];roots=int(oracle[1].sum())
        assert len(x)==n+678 and stats['weighted']['counts']['rows']==n
        ans=program_monic(x[-n:],y[-n:],oracle,roots,inspect_scan)
    else:ans=program_monic(x,y,v,hits,None if '--probe' in sys.argv else scan)
    assert ans['peak_Q']==877 and ans['total_T']==118432+ans['scan_T']
    if quick:return
    assert ans['scan_T']==45045 and ans['pending_at_entry']==1632
    if dense:
        control=read(ROOT12/'receipts'/'quad_dense.json')['VERIFIED']['physical']
        for k in ('rows','phase_sha','phase_negative','root_incidents','mask_sha','support_sha','selector_lane_pairs','payload_basis_lane_pairs'):
            assert ans[k]==control[k],k
    finish12('monic_dense' if dense else 'monic',dict(cohorts=stats,physical=ans,
       scope='Starts with 35 free coefficients of monic padded D and 35 of P already supplied, including their common normalization. Real scan. No preparation cost measured.'),
       dict(build=False,net_saving=None,new_score=None,missing=['monic input generation directly from raw moments','nonzero multiple of Q','official control ledger and global qualification']))
if __name__=='__main__':verify_monic(False)
