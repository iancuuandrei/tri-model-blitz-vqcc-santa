# SPDX-License-Identifier: Apache-2.0
"""Isolate the linear operations removed by the direct change of chart."""
from decision63 import root,read,store
def stage(f):
    return {r['stage']:r for r in read(f+'/stack/full.resources.json')['stages'] if 'converter' in r['stage']}
if __name__=='__main__':
    a,b=stage('hoist'),stage('chart')
    an,bn=[read(f+'/receipts/isolation63.json')['proposed_places']for f in ('hoist','chart')]
    assert an==bn and read('chart/stack/scan_fusion_calls.json')==read('hoist/stack/scan_fusion_calls.json')
    c=read('chart/stack/fusion_counts.json')
    for s,r in a.items():
        assert all(r[k]==b[s][k]for k in ('entry','exit','peak','hmr','static_T','unconditional_T','conditional_T','CCX'))
        assert r['ops']>b[s]['ops']
    assert read('chart/receipts/walk63.json')==read('hoist/receipts/walk63.json')
    report=dict(places=an,hoist=a,chart=b,
                basis_maps=c['verified_chart_maps'],checked_basis_columns_both_directions=c['verified_chart_basis_columns'],
                old_ops=sum(x['ops']for x in a.values()),new_ops=sum(x['ops']for x in b.values()),
                raw_T_change=0,peak_Q_change=0,hmr_change=0)
    report['removed_ops']=report['old_ops']-report['new_ops']
    report['fraction_removed']=report['removed_ops']/report['old_ops']
    store('chart_compare63.json',report)
    for k in ('basis_maps','checked_basis_columns_both_directions','old_ops','new_ops','removed_ops','fraction_removed'):
        print(k,report[k])
