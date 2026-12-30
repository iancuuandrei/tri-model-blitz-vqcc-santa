# SPDX-License-Identifier: Apache-2.0
"""Single circuit from the paired tape through the fixed quadratic Sylvester
core. All 55 upstream directed cases are admitted. The new K is compared at
its actual representative, and at every nonzero point against original errors.
"""
from quadratic import *
from full_path import paired,normal
from joint_short import program
from dense_scan import reference,inspect_scan

def cases(quick):
    cachefile=ROOT12/'tmp'/'K12.bin'
    assert digest(cachefile)==read(ROOT12/'receipts'/'quadratic.json')['VERIFIED']['fixture_sha256']
    K=np.memmap(cachefile,dtype='<u2',mode='r',shape=(103078,35))
    src,p=dw.data()
    start=0;buffers=[[],[],[]];stats={};roots=0
    for name in ('historical','directed','weighted'):
        actual=data6()[COHORTS[name]]
        l=len(actual)
        take=np.arange(l)
        if quick and name=='weighted':take=np.arange(0,l,79)
        ct=Counter();hh=Hs('tape','D_K','P_D','S')
        for ix in range(0,len(take),2048):
            sample=take[ix:ix+2048]
            mask=sample+start
            raw=actual[sample,:70].T.astype(np.int32)
            t,m=paired(raw,Counter())
            A,B,k,first,jumps=normal(t);eq(m,k)
            d=src[mask,:36].T.astype(np.int32);eq(A[::-1],d)
            sep=ref.sqrt_table[d];a=sep[::2];b=sep[1::2]
            second,j,n=eligible(b,rem(a,b))
            keep=first
            ct['rows']+=len(m);ct['supported']+=pop(keep)
            ct['additional']+=pop(first&~second);ct['excluded']+=pop(~first)
            ct['paired_doubles']+=int(jumps[keep].sum());ct['terminal_doubles']+=int(j[keep].sum())
            pp=p[mask].T;out=np.vstack((d,K[mask].T))
            roots+=int(m[keep].sum())
            for hb,v in zip(hh.values(),(t,out,np.vstack((pp,d)),raw)):hb.update(canonical_bytes(v[:,keep]))
            for dst,y in zip(buffers,(t,out,raw[[0,11,45,69]])):dst.append(y[:,keep].T.astype(np.uint16))
        start+=l
        stats[name]=dict(counts=dict(ct),hashes=hexes(hh))
    x,y,v=(np.vstack(z) for z in buffers)
    if not quick:
        assert stats['weighted']['counts']['supported']==102400 and stats['historical']['counts']['supported']==14
        assert stats['weighted']['counts']['paired_doubles']==731 and stats['weighted']['counts']['terminal_doubles']==356
    return x,y,v,stats,roots


def verify(dense):
    check7();quick='--fast' in sys.argv
    x,y,v,stats,hits=cases(quick)
    print('PORT',{k:a['counts'] for k,a in stats.items()},flush=True)
    if dense:
        oracle=reference(quick);n=oracle[2];roots=int(oracle[1].sum())
        assert len(x)==n+69 and stats['weighted']['counts']['supported']==n
        ans=program(x[-n:],y[-n:],oracle,roots,True,solve_gates,inspect_scan)
    else:
        ans=program(x,y,v,hits,'--probe' not in sys.argv,solve_gates)
    if quick:return
    q=read(ROOT12/'receipts'/'quadratic.json')['VERIFIED']
    for k in ('weighted','historical'):
        assert stats[k]['hashes']['D_K']==q['cohorts'][k]['hashes']['D_K']
    assert stats['directed']['counts']['additional']==22
    src=read(R11/'receipts'/('short_dense.json' if dense else 'joint_short.json'))['VERIFIED']['physical']
    if dense:
        for k in ('rows','input_sha','phase_sha','phase_negative','root_incidents','mask_sha','support_sha','selector_lane_pairs','payload_basis_lane_pairs'):
            assert ans[k]==src[k],k
    assert ans['scan_ops']==src['scan_ops'] and ans['peak_Q']==889
    # Public monomial controls depend on the lane index, hence their bit
    # counts can change when additional directed rows are inserted.
    for k,v0 in ans['parts'].items():
        if k not in ('common','undo_common'):assert v0==src['parts'][k]
    assert ans['parts']['common']==q['physical']['forward_T']
    assert ans['parts']['undo_common']==q['physical']['return_T']
    delta=src['total_T']-ans['total_T']
    assert delta>0
    finish12('quad_dense' if dense else 'joint_quad',
       dict(cohorts=stats,physical=ans,local_drop_vs_short_T=delta,
       scope='Same tape and 4095 points. New equivalent K and fixed-place solve. All rows except unsupported upstream gaps; dense phase on weighted set.'),
       dict(build=False,net_saving=None,new_score=None,missing=['physical paired tape preparation','nonzero multiple of Q','longer synthesis gaps','official masks and global qualification']))
if __name__=='__main__':verify(False)
