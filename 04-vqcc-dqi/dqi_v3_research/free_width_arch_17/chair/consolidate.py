# SPDX-License-Identifier: Apache-2.0
"""Cross-check both ports, the baseline and the exact gates on the same fixtures."""
from power_four import *
from math import isclose

def collect():
    cert=read(R14/'RESULTS.json')['CERTIFIED']
    assert cert==read((LAB/'free_width_arch_16')/'RESULTS.json')['CERTIFIED']
    files={k:ROOT/'receipts'/(k+'.json') for k in ('hybrid','principal','ratio','windows')}
    assert set(files)=={q.stem for q in (ROOT/'receipts').glob('*.json')}
    docs={k:read(f) for k,f in files.items()}
    for doc in docs.values():
        p=doc['PROJECTED']
        assert p['build'] is False and p['new_score'] is p['net_saving'] is p['exact_T'] is p['exact_Q'] is None
    h=docs['hybrid']['VERIFIED'];old=read(R14/'max_foldjet'/'receipt.json')['VERIFIED']
    assert sum(a['rows'] for a in h['cohorts'].values())==h['total_rows']==103732
    assert sum(a['accepted_R14'] for a in h['cohorts'].values())==102944
    for name,q in h['cohorts'].items():
        r=old['cohorts'][name]
        assert q['rows']==r['rows'] and q['failed']==0
        for key in ('raw','tape','restored'):assert q['sha'][key]==r['sha256'][key]
    assert h['cohorts']['weighted']['sha']['tape']==read(R14/'max_ratio'/'receipt.json')['VERIFIED']['cohorts']['weighted']['sha256']['tape']
    for k,j in h['ports'].items():
        r=read(R14/'receipts'/(k+'.json'))['VERIFIED']['physical']
        assert (r['rows'],r['input_sha'])==(j['rows'],j['input_sha'])
    assert h['cohorts']['weighted']['sha']['mixed4']==h['ports']['joint_four_dense']['input_sha']
    basic=docs['principal']['VERIFIED']['physical']
    improved=docs['ratio']['VERIFIED']['physical']
    for record,w in [(basic,34155),(improved,19899)]:
        assert record['peak_Q']==840 and record['rows']==102400
        for sense in ('forward','return'):
            assert record[sense+'_T']==record[sense+'_ops']['CCX']==w
            assert record['HMR_'+sense]==record['sign_lane_pairs']==0
        assert record['unclean_scratch']==record['failed_phases']==record['failed_values']==0
    assert all(improved[k]==basic[k] for k in ('input_sha','output_sha'))
    assert 2*(basic['forward_T']-improved['forward_T'])==docs['ratio']['VERIFIED']['comparison_to_principal_T']==28512
    costs=docs['ratio']['PROJECTED']['regular_profiles']
    for n in range(4,33,4):
        pre=docs['principal']['VERIFIED']['profiles'][str(n)]
        for p,row in pre.items():
            terms=sum(max(0,(k-1)//int(p)) for k in range(1,n))
            assert row['products']==terms and row['expected_T']==99*terms
        assert costs[str(n)][0]<=sum(a['expected_T'] for a in pre.values())
    assert 2*sum(v[0] for v in costs.values())==docs['ratio']['PROJECTED']['eight_regular_blocks_both_T']==135828
    windows=docs['windows']['VERIFIED'];cost=0;live=0
    assert set(windows['lengths'])==set(costs)
    for k,item in windows['lengths'].items():
        r=item['gates'];assert r['peak_Q']==840 and r['rows']==102400
        assert r['failed_values']==r['failed_phases']==r['unclean_scratch']==0
        assert r['HMR_forward']==r['HMR_return']==r['sign_lane_pairs']==0
        assert r['forward_ops']['CCX']==r['return_ops']['CCX']==r['forward_T']==r['return_T']==costs[k][0]
        assert item['active']+item['zero_spectators']==r['rows']
        live+=item['active'];cost+=r['forward_T']+r['return_T']
    assert windows['lengths']['32']['active']==102400
    assert live==windows['active_across_windows']==h['cohorts']['weighted']['schedule']['quad']==757078
    assert cost==windows['both_T_across_separate_runs']==135828
    baseline=docs['principal']['PROJECTED']['eight_regular_blocks_both_T']
    assert baseline==202752
    assert len(read(R14/'RESULTS.json')['replayed'])==2
    return dict(schema='free_width_arch_17/1',CERTIFIED=cert,
        VERIFIED=dict(mixed=h,isolated_windows=windows,powers=basic,common_ratio=improved,removed_first_unit_T=28512,
                      receipts={k:digest(f) for k,f in files.items()}),
        PROJECTED=dict(regular_costs=costs,both_eight_regular_T=135828,baseline_eight_regular_T=baseline,
             missing=['charged input normalization, short frames, synthesis of all branches, HMR signs and routing',
                'coherent exceptional synthesis, global cost and validation'],
             scope='Independent prices for the principal series only. The mixed tape is available on words. Gate tests at eight independent windows. No connected raw-moment input schedule yet.',
             build=False,new_score=None,net_saving=None,full_T=None,full_Q=None,official_run=False,upload=False),
        replayed={})
if __name__=='__main__':
    dest=ROOT/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['VERIFIED']['receipts']),'programs',doc['VERIFIED']['removed_first_unit_T'],flush=True)
