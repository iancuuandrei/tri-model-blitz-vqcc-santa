# SPDX-License-Identifier: Apache-2.0
"""Census of replaceable products in frozen #76. Correct at additive tensor granularity."""
from transport import b,src,lab,root,sha,collections,json
def main():
    census,_=b.count()
    assert census==b.read(lab/'binary_divsteps_01'/'receipts'/'census.json')['VERIFIED']
    rows=b.ledger()
    S=collections.Counter()
    for stage,t,path,attr in rows:
        if stage not in ('extract','extract_return'):continue
        if path[-2:]!=['instrumentation.py:120/selected','field_tensor.py:159/accumulate_product']:continue
        tag=path[-3]
        if tag in ('aligned_native.py:52/altered','rank_one_endpoint.py:46/update',
                   'polarized_gf16_kernels.py:1565/_joint_half_jb186','r2_early.py:36/joint'):
            S[stage+' '+tag]+=t
    def count(k,n):
        t=sum(v for name,v in S.items()if k in name)
        assert t%n==0
        return t//n
    ac=count('aligned_native.py',166);ep=count('rank_one_endpoint.py',84)
    jb=count('polarized_gf16_kernels.py',186);sh=count('r2_early.py',186)
    assert (ac,ep,jb,sh)==(360,20,20,4),(S,ac,ep,jb,sh)
    active={'mul12':census['active_after_jet12'],'mul24':census['active_after_jet24']}
    sites={'mul12':active['mul12']+ac+2*ep,'wr12':2*ac+3*jb+3*sh,'mul24':active['mul24']}
    assert sites=={'mul12':3331,'wr12':792,'mul24':523}
    assert (2*62+42)*ac+84*ep+186*(jb+sh)==sum(S.values())
    assert 42*sites['mul12']+62*sites['wr12']+99*sites['mul24']==42*active['mul12']+99*active['mul24']+sum(S.values())
    doc=b.read(b.OLD/'RESULTS.json')
    b0=doc['official_mean_score']/1e9
    weight=b0/doc['official_mean_T']
    proj=[]
    for a,c,d in [(41,62,99),(40,62,99),(40,61,99),(39,62,99),(38,60,96),(37,60,96),(36,60,96),(35,60,96)]:
        cost=(42-a)*sites['mul12']+(62-c)*sites['wr12']+(99-d)*sites['mul24']
        proj.append({'mul12':a,'wr12':c,'mul24':d,'saved_if_linear':cost,'score_B':b0-weight*cost})
    seed=src/'stack/fixed_input/runs/20261119T020200Z-return-payments'
    doc={'CERTIFIED':{'official_score_B':b0,'mean_T':doc['official_mean_T'],'reference':'#76'},
         'VERIFIED':{'separate_after_jet':active,'nested_T':S,'eligible_scalar_factors':sites,'aligned':ac,'endpoints':ep,
                     'jb':jb,'short':sh,'evidence_zip_sha256':sha(b.OLD/'evidence.zip'),
                     'source_sha256':{f.name:sha(f)for f in [src/'instrumentation.py',src/'r2_early.py',src/'polarized_gf16_kernels.py',
                       seed/'rank_one_endpoint.py',seed/'aligned_native.py',seed/'minorcircuit_22187.json']}},
         'PROJECTED':{'B_per_T':weight,'scenarios':proj,
          'assumption':'Same Q=889, no errors, unchanged paid controls, HMR and cache. No double-counting a direct aligned166 replacement. No alternative rank witnessed here.'}}
    print(json.dumps(doc,indent=2))
    (root/'results'/'expanded_census.json').write_text(json.dumps(doc,indent=2)+'\n')
if __name__=='__main__':main()
