# SPDX-License-Identifier: Apache-2.0
"""Join the eight submissions by data, not by adding their local tariffs."""
from base import *
from sweep import join
from window import unwind
def feed(hasher,mat):hasher.update(mat.T.astype('<u2').tobytes())
def compare(label,src,all_hashes,cohorts):
    def arrays():
        for pos,s in pieces(src,4096):
            n=s.shape[1]
            z=blank(70,n);nd=blank(70,n)
            for ids,num,d,_,q in convergents(s,35):
                k=len(q)
                z[:,ids]=join(d,q,blank(70-2*k,len(ids)))
                nd[:k,ids]=num;nd[35:35+k,ids]=d[1:]
            frame,uv=unwind(z)
            export=blank(70,n)
            for ids,_,d,_,q,e in packets(s):
                r=35-len(q)
                eq(frame[:,ids],join(d,q,e))
                export[:,ids]=np.vstack((d[1:],q,uv[:r,ids],uv[35:35+r,ids]))
            if label in ('weighted','historical'):
                v=np.vstack((np.ones((1,n),np.int32),uv[35:]))
                assert not uv[18:35].any() and not v[19:].any()
                for key,m in zip(('U','V','UV1','UV','ND','DQ'),(uv[:18],v[:19],np.vstack((uv[:35],v)),uv,nd,z)):
                    feed(all_hashes[key],m)
            yield z,nd,uv,export
    hs={k:hashlib.sha256() for k in ('A_Q','ND','UV','defect','export')}
    for z,nd,uv,export in arrays():
        for label2,x in zip(hs,(np.vstack((z[::2],z[1::2])),nd,uv,np.vstack((z[1::2],z[::2][::-1])),export)):
            feed(hs[label2],x)
    cohorts[label]={k:h.hexdigest() for k,h in hs.items()}
def main():
    src=source()
    tags=read(ROUND/'COUNCIL.json')
    assert len(tags)==8 and all(v['status']=='delivered' for v in tags.values())
    v={k:read(ROUND/k/'receipt.json')['VERIFIED'] for k in tags}
    w=read(ROUND/'receipts'/'window.json')['VERIFIED']
    carry=v['astra_carry']['words']['cohorts'];join_stats=v['astra_join']['sample'];cell=v['astra_cell']['cohorts']
    d=v['neon_defects'];sc=v['neon_schur'];mdl=v['neon_module']['word_algorithms_zero_Fr']
    tree=v['neon_tree']['word_tree'];par=v['neon_parity']
    combined={k:hashlib.sha256() for k in ('U','V','UV1','UV','ND','DQ')}
    rows=[('directed',directed()),('extras',extras()),('historical',src[102400:]),('weighted',src[:102400])]
    cohorts={}
    for label,fixture in reversed(rows):
        compare(label,fixture,combined,cohorts)
        print('VERIFIED regenerated',label,len(fixture),flush=True)
    for label,ref in [('weighted','weighted_102400'),('historical','historical_14'),('directed','directed_631')]:
        c=cohorts[label]
        assert c['A_Q']==carry[label]['terminal_sha256']==join_stats[label]['parent_A_Q_sha256']
        assert c['export']==carry[label]['export_sha256']==cell[label]['word_output_sha256']
        assert c['ND']==sc['cohorts'][ref]['merged_NA_sha256']
        assert c['UV']==sc['cohorts'][ref]['right_uv_sha256']
        if label!='directed':assert c['defect']==d['word_automaton'][ref]['merged_DQ_frame_sha256']
    assert cohorts['extras']['defect']==d['word_automaton']['directed_plus_targeted_664']['merged_DQ_frame_sha256']
    assert cohorts['extras']['UV']==w['designed']['child_padded_sha']
    out={k:g.hexdigest() for k,g in combined.items()}
    assert out['DQ']==w['local']['final_DQ_sha']
    assert out['UV']==w['local']['child_padded_sha']
    assert out['U']==tree['U_sha256'] and out['V']==tree['V_sha256']
    assert out['UV1']==mdl['local_uv_sha256']
    assert out['ND']==tree['DN_sha256']==par['combined_local_merged_NA_sha256']==mdl['local_merged_AN_sha256']
    assert out['ND']==sc['lifting_merged_reference_sha256']==read(OLD/'receipts'/'lifting.json')['VERIFIED']['merged_sha256']
    print('VERIFIED eight contributors, same outputs in different coordinates',out)
    write('bind_all',dict(scope='Reference whole convergents followed by reverse walk without a child series. Exact byte layout comparisons of deterministic output digests, including old lifting.',
        weighted=102400,historical=14,source_hash=sha(src),cohorts=cohorts,combined=out,
        contributors=list(tags),different_digests=0),
        dict(full_T=None,complete_Q=None,new_score=None,net_saving=None,build=False))
if __name__=='__main__':main()
