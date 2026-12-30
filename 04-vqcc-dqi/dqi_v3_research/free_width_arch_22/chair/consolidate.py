# SPDX-License-Identifier: Apache-2.0
"""Cross-check the digit map, separated kernels, phases, geometry and budgets."""
import sys,json,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def members():
    docs={};items={}
    for tag,a in read(ROOT/'COUNCIL.json').items():
        if not a['replayed']:continue
        assert a['status']=='delivered'
        assert (a['executed_model'],a['setting']) in (('gpt-6.3-astra','max'),('gemini-4-neon-xhigh','xhigh'),('gemini-4-neon','xhigh'))
        folder=ROOT/tag
        for key,path in [('script_sha256','check.py'),('receipt_sha256','receipt.json')]:assert digest(folder/path)==a[key]
        hand=read(folder/'handoff.json')
        for d in (read(folder/'receipt.json')['PROJECTED'],hand):
            assert d['build'] is False and d['net_saving'] is None
        docs[tag]=hand;items[tag]=dict(report=tag+'/REPORT.md',handoff_sha256=digest(folder/'handoff.json'),**a)
    return docs,items

def collect():
    cert=read(ROOT.parent/'free_width_arch_20'/'RESULTS.json')['CERTIFIED']
    assert cert['Q']==889 and cert['official_score']==306231705417.759
    docs,items=members()
    files={x:ROOT/'receipts'/(x+'.json') for x in ('central','paired','dual')}
    assert set(files.values())==set((ROOT/'receipts').glob('*.json'))
    data={}
    for tag,f in files.items():
        doc=read(f);p=doc['PROJECTED']
        assert not p['build'] and p['net_saving'] is p['new_score'] is p['full_Q'] is p['full_T'] is None
        data[tag]=doc['VERIFIED']
    c,a,b=[data[k] for k in files]
    assert c['total']==a['simulated_rows']==b['simulated_rows']==103732
    assert a['cohorts']==b['cohorts'] and a['calls_per_variant']==b['calls']==3301456
    assert a['sign_lane_pairs']==2*b['sign_lane_pairs']==2*24*3301456
    assert c['ports']['joint_four_dense']['rows']==102400 and c['ports']['joint_four']['rows']==102944
    source=read(ROOT.parent/'free_width_arch_13'/'receipts'/'odd.json')['VERIFIED']['cohorts']
    for name,v in c['cohorts'].items():
        w=b['cohorts'][name]
        assert w['rows']==v['rows'] and v['failed']==w['failed']==0
        assert w['tape_sha']==v['hashes']['tape']==source[name]['hashes']['tape']
        assert v['hashes']['raw']==v['hashes']['restored']==source[name]['hashes']['raw']
        assert sum(v['blocks'].values())==w['tests']==sum(w['clocks'].values())
    assert all(str(t) in c['cohorts']['synthetic']['blocks'] for t in range(1,36,2))
    assert c['cohorts']['weighted']['blocks']=={'1':3178965,'stops':99582}
    assert b['cohorts']['weighted']['tests']==3278547
    assert digest(ROOT.parent.parent/'dqi_astra68_kernel_forge_aligned_depth2'/'kernel68.py')==a['library_hash']
    assert digest(ROOT.parent/'source76'/'polarized_gf16_kernels.py')==b['library_hash']
    totals=[0,0,0];summary=[]
    for i in range(35):
        key=str(i);r=i+1;peak=36*r+24
        tri=[a['kernels'][key]['separate'],a['kernels'][key]['lift'],b['kernels'][key]]
        for k,fee in enumerate((168,161,154)):
            rec=tri[k];op=rec['ops']
            assert rec['Q']==peak and op['HMR']==op['CZ']==24
            assert rec['T']==op['CCX']==r//2*fee+r%2*84
            totals[k]+=rec['T']
        summary.append(dict(degree=i,projected_input_overflow_Q=max(0,peak-889),Q=peak,T=tri[-1]['T']))
    assert totals==[52920,50778,48636]
    assert a['isolated_reduction_T']==2142 and b['isolated_reduction_T']==4284
    return dict(schema='free_width_arch_22/1',CERTIFIED=cert,
        VERIFIED=dict(cohorts=c['cohorts'],control=c['ports'],tests=b['cohorts'],totals_T=totals,positions=summary,
            projection_instances_per_variant=b['calls'],signs_per_variant=b['sign_lane_pairs'],receipts={x:digest(f) for x,f in files.items()},
            isolated_reduction_T=4284,maximum_local_Q=1284),
        PROJECTED=dict(build=False,net_saving=None,new_score=None,full_T=None,full_Q=None,
                       missing=['joint physical storage of original moments and moving prefix','remaining updates, control, phase and qualification'],
                       official_run=False,upload=False),
        replayed=items)
if __name__=='__main__':
    dest=ROOT/'RESULTS.json';doc=collect()
    if '--freeze' in sys.argv:dest.write_text(json.dumps(doc,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    else:assert read(dest)==doc
    print('VERIFIED',len(doc['replayed']),'member replays',flush=True)
