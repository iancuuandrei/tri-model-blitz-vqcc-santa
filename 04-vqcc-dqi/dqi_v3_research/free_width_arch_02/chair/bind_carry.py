# SPDX-License-Identifier: Apache-2.0
"""Bind a projective left-to-parent sweep to an independent normalized
discrepancy implementation, the physical interleaving, and the child output."""
from base import *
from window import forward,unwind,affine
from sweep import join
def two_tags(x):
    return np.vstack([x[::2],x[1::2]])
def hashadd(h,x):h.update(x.T.astype('<u2').tobytes())
def audit_cohort(src,term,child,sample=False):
    a=hashlib.sha256();b=hashlib.sha256()
    gaps=collections.Counter();snap={8:dict(parts=[],count=0)} if sample else None
    for pos,s in pieces(src):
        z=blank(70,s.shape[1]);export=blank(70,s.shape[1])
        for ids,n,d,p1,q,e in packets(s):
            m=len(q);r=35-m
            y,h,_=forward(d,q,e,snap)
            gaps.update(h)
            z[:,ids]=y
            decoded,pair=unwind(y)
            eq(decoded,join(d,q,e))
            child_pack=np.vstack([d[1:],q,pair[:r],pair[35:35+r]])
            export[:,ids]=child_pack
        if term is not None:
            hashadd(term,z)
            standard=blank(70,s.shape[1])
            for ids,n,d,p1,q in convergents(s[:36],18):
                m=len(n);r=35-m
                standard[:r,ids]=export[2*m:2*m+r,ids]
                standard[35:35+r,ids]=export[2*m+r:,ids]
            hashadd(child,standard)
        hashadd(a,two_tags(z));hashadd(b,export)
    info=dict(rows=len(src),terminal_sha256=a.hexdigest(),export_sha256=b.hexdigest(),steps={str(i):u for i,u in gaps.items()})
    if sample:
        # A26 (without its constant), B26 and the initial E in the same row.
        raw=np.vstack(snap[8]['parts'])
        narrow=raw[:,:86]
        assert narrow.shape==(2048,86)
        rank=affine(narrow)
        assert rank==1032
        info.update(rank_at_eight_without_old_D=rank,rank_rows=len(narrow),rank_matrix_sha=sha(narrow))
    return info
def main():
    owner=ROUND/'astra_carry'
    receipt=read(owner/'receipt.json')
    v=receipt['VERIFIED'];g=v['words']['cohorts']
    assert v['hashes']['check.py']==digest(owner/'check.py')
    assert v['hashes']['shared.py']==digest(ROUND/'shared.py')
    src=source()
    tx=hashlib.sha256();cx=hashlib.sha256()
    items={}
    for k,data in (('directed',directed()),('historical',src[102400:]),('weighted',src[:102400])):
        if k=='weighted':
            tx=hashlib.sha256();cx=hashlib.sha256()
        item=audit_cohort(data,tx if k=='weighted' else None,cx if k=='weighted' else None,k=='weighted')
        items[k]=item
        for key in ('terminal_sha256','export_sha256','steps'):assert item[key]==g[k][key],(k,key)
        print('VERIFIED independent match',k,item,flush=True)
    # Canonical output hashes cover weighted followed by the historical rows.
    audit_cohort(src[102400:],tx,cx)
    ref=read(ROUND/'receipts'/'window.json')['VERIFIED']['local']
    assert tx.hexdigest()==ref['final_DQ_sha'] and cx.hexdigest()==ref['child_padded_sha']
    assert v['overlap']['ranks']['with_old_E_low']==items['weighted']['rank_at_eight_without_old_D']
    assert v['overlap']['ranks']['all']==1236
    assert v['degree']['rows']==103045 and v['gate']['active_tested']['weighted']==102400
    assert v['gate']['signed_checks']+v['degree']['HMR_checks']==1191475760
    assert v['degree']['kernel']['peak_Q']==889 and v['degree']['kernel']['forward_T']==2396
    cost=receipt['PROJECTED']['model']['weighted']['mean_T_both_two_triangular_only']
    assert 151488<cost<151489
    write('bind_carry',dict(scope='Independent discrepancy recurrence matches both member layouts on every common input. The six hashes refer to two layouts for three cohorts, not additional tests.',
          source_hash=sha(src),cohorts=items,member_sha=digest(owner/'receipt.json'),own_final_DQ=tx.hexdigest(),own_child=cx.hexdigest(),
          common_cases=103045,hash_differences=0),
          dict(only_two_transforms_mean_T=cost,net_saving=None,new_score=None,build=False))
if __name__=='__main__':main()
