# SPDX-License-Identifier: Apache-2.0
from local154 import *
import re
m,engine=init()
def data(p):return m.json_at(here/p)
def sha(p):return m.sha(here/p)
def fmt(x):return f'{x:,.9f}'
def check_time(label):
 s=Path('linux_'+label+'_time.txt').read_text()
 assert 'Exit status: 0' in s
 return int(re.search(r'Maximum resident set size \(kbytes\): (\d+)',s)[1])*1024
replay=data('replay.json')
layout=data('layout.json')
build=data('linux/build.json')
shapes=data('shapes.json')
smoke=data('smoke_results.json')
audit=data('audit.json')
assert all(d['status']=='PASS' for d in (replay,layout,build,shapes,smoke,audit))
assert not smoke['torch_imported']
assert len(build['layouts'])==len(layout['layouts'])==len(m.arm_specs())==11
assert layout['script_sha256']==build['script_sha256']==sha(v2)
assert build['source_sha256']==m.hashlib.sha256(m.CPP.encode()).hexdigest()
raw_hash=replay['inputs']['FCIDUMP']
assert audit['FCIDUMP']==raw_hash==smoke['inputs']['FCIDUMP']
assert audit['hash']==replay['inputs']['math']
reference=255449772.35
original_hash=sha(original)
assert original_hash=='724f736f7441f474947e97ed52c90421eb2e88f21a37717c88719f830afdc79a'
v153=next(root.glob('chem_v10_153_*'))/'price_table_v153.json'
if v153.exists():assert m.PRICE_SOURCES['v153']==sha(v153)
prices='The merged #153 table was absent at handoff. No partial shard is treated as an exact price. Missing sizes use the nearest A and the H16 ratio.' if 'v153' not in m.PRICE_SOURCES else 'All eight #153 address counts are embedded for the seven measured loader types. Missing soft-leader units scale separately from the nearest #150 measurement.'
arms=['H1_L14','H1_L13','H2B3','H4full','H1_softlead_m24','H4full_L13','H6_5xL12']
runs={}
passed=[]
rows=[]
bases={}
comparisons=[]
for t in replay['tasks']:
 i=t['stiffpack']
 v=i['car5_metrics']
 assert v['passes'] and i['bit_identical'] and i['max_diff']==0 and i['mHa_delta']==[0,0]
 bases[t['name']]=dict(source=t['path'],sha256=t['sha256'],metrics=t['metrics'],**i)
for name in arms:
 options=[]
 for sub in ('strike','paired','extra'):
    parent=Path(sub)/name
    path=parent/'record.json'
    if not path.exists():continue
    run=data(path)
    kind=parent.as_posix()
    assert run['complete'] and run['inputs']['FCIDUMP']==raw_hash
    assert run['peak_rss_bytes']<=240000000
    if sub=='strike':
        assert all(k in run['stages'] for k in ('projected','regrow98','rematch','coupled','basis147','fixed147_0','fixed147_1'))
        assert run['stages']['regrow98']['detail'][0]['kind']=='bank98'
        assert set(run['stages']['projected']['detail']['edge_order'][:25])==set(range(25))
    st=run['best']
    win=run['stages'][st]
    assert audit['runs'][kind][st]['sha256']==win['sha256']
    stages={k:v['metrics'] for k,v in run['stages'].items()}
    passed.extend([(kind,k) for k,v in stages.items() if v['passes']])
    v=win['metrics']
    est=m.estimate(tuple(run['shape']),v['lambda_eff'],run['spec'])
    assert est['projected_ccx']==win['projection']['projected_ccx']
    assert run['dlls']==m.dlls
    runs[kind]=dict(record=path.as_posix(),sha256=sha(path),shape=run['shape'],peak_rss_bytes=run['peak_rss_bytes'],
        selected=st,best_hash=win['sha256'],selected_metrics=v,layout=win['layout'],stages=stages,
        projected_ccx=est['projected_ccx'],score=None,chemistry='PASS' if v['passes'] else 'MISS')
    options.append((m.key(win),kind))
 _,kind=min(options,key=lambda pair:pair[0])
 r=runs[kind]
 v=r['selected_metrics']
 assert 'strike/'+name in runs
 comparisons.append((m.key(dict(metrics=v)),kind))
 rows.append(f"| {r['shape'][2]} | [{name}]({r['record']}) | {kind.split('/')[0]} / {r['selected']} | {fmt(v['e1_mHa'])} | {fmt(v['e2_mHa'])} | {r['projected_ccx']:,.0f} | {r['peak_rss_bytes']:,} |")
assert len(runs)==11 and not passed and len(audit['runs'])==11
winner=min(comparisons)[1]
v=runs[winner]['selected_metrics']
assert winner.endswith('H2B3')
ck=smoke['tasks']['11_127_35']
assert ck['result']['status']=='complete' and ck['restored']
assert not ck['result']['arms']['H1_softlead_m24']['passed']
first=data('smoke/partial_results.json')['tasks']['11_127_35']
def records(parent):
 return {p.parent.name:m.json_at(p) for p in (here/parent/'11_127_35').glob('*/H1_softlead_m24/*/metrics.json')}
early=records('smoke')
final=records('smoke_streamed')
assert set(early)==set(final) and len(early)==6
assert all(early[k]['metrics']==final[k]['metrics'] and early[k]['sha256']==final[k]['sha256'] for k in early)
assert ck['details']==first['details']
cpu=[json.loads(line) for line in Path('rss.jsonl').read_text().splitlines()]
assert all(not x['torch'] and x['peak_rss_bytes']<=240000000 for x in cpu)
rss=dict(windows_worker_max=max(x['peak_rss_bytes'] for x in cpu),windows_detail='rss.jsonl',
 linux_py_compile=check_time('compile'),linux_build_driver=build['peak_linux_bytes'],linux_smoke_driver=smoke['peak_linux_bytes'],
 windows_smoke_host=smoke['peak_math_host_bytes'],linux_build_compiler=build['peak_children_bytes'],
 linux_smoke_compiler=smoke['compile']['peak_children_bytes'],linux_build_including_children=check_time('build'),linux_smoke_including_children=check_time('smoke'))
assert max(rss[k] for k in ('windows_worker_max','linux_py_compile','linux_build_driver','linux_smoke_driver','windows_smoke_host'))<=240000000
assert max(rss[k] for k in ('linux_build_compiler','linux_smoke_compiler'))<=400000000
pt={str(a):m.estimate(shape,46.94,m.arm_specs()['H1']) for a,shape in {
 1261:(15,79,27),1294:(14,87,29),1297:(11,111,39),1336:(20,63,22),1340:(16,79,25),1381:(15,87,27),1419:(17,79,24),1498:(18,79,23)}.items()}
for a,r in pt.items():
 assert r['A']==int(a) and bool(r['estimates'])==('v153' not in m.PRICE_SOURCES)
ccx={k:m.estimate((11,127,35),46.94,s)['projected_ccx'] for k,s in m.arm_specs().items()}
assert ccx['H1_softlead_m24']==3532 and ccx['H1_softlead_m22']==3472
assert ccx['H4full']-ccx['H4full_L13']==68
total=sum(len(v['stages']) for v in runs.values())
data_out=dict(task='TITAN 154',chemistry='dfthcsos FeMoCo76o113e',license='Apache-2.0',local_only=True,
 job=dict(script=v2.name,sha256=sha(v2),upstream_sha256=original_hash,queue_sources=m.SOURCES,run=m.RUN,arm_names=list(m.arm_specs()),price_sources=m.PRICE_SOURCES,unit_table=m.UNITS,projected_ccx_A1473=ccx,H1_reference_lambda_46_94=pt),
 certified=None,verified_score=None,projected_passing_scores=[],reference_score=reference,passes=passed,circuit_verification_triggered=False,
 nearest_chemistry=winner,bases=bases,input_hashes=replay['inputs'],worker_dlls=m.dlls,runs=runs,evaluations=total,
 resource_exception=dict(test='initial optional WSL m24 smoke before streaming',driver_peak_bytes=321581056,limit=240000000,overage=81581056,status='FAIL',record='prior/linux_smoke_time.txt',initial_windows_host_peak_bytes=None,script_sha256=sha(Path('prior')/v2.name)),
 tests=dict(py_compile='PASS',linux_build=build,windows_shape_tests=shapes,linux_end_to_end_smoke=smoke['status'],smoke_script_sha256=smoke['script_sha256'],smoke_file='smoke_results.json',streamed_stages_hash_identical=sorted(final),
    layout_file='layout.json',independent_raw_replay=audit,measured_invariants='replay.json'),rss_bytes=rss)
m.write_json(here/'results.json',data_out)
def base_row(k):
 a=bases[k]
 return f"| {k[-2:]} | {a['original_tail']:.12f} | {a['packed_tail']:.12f} | {a['reduction_pct']:.9f}% | {a['max_diff']:.1f} | {a['car5_metrics']['e1_mHa']:.9f} | {a['car5_metrics']['e2_mHa']:.9f} |"
md=Path('report154.inc').read_text(encoding='utf-8')
tokens=dict(STATUS=f"{winner.split('/')[-1]} reached {fmt(v['e1_mHa'])} / {fmt(v['e2_mHa'])} mHa. Its two-body error exceeded the limit by {v['e2_mHa']-20:.9f} mHa.",
 JOB=v2.name,HASH=sha(v2),UPSTREAM=original_hash,RAW=raw_hash,ROWS='\n'.join(rows),BASES='\n'.join(base_row(k) for k in sorted(bases)),
 PRICES=prices,STAGES=str(total),MEM='\n'.join(f'| {k.replace("_"," ")} | {v:,} |' for k,v in rss.items() if isinstance(v,int) and 'including' not in k),
 RUNHASH=smoke['script_sha256'],CPRE=str(rss['linux_build_compiler']),MISSING='yes' if 'v153' not in m.PRICE_SOURCES else 'no',
 PAIRED='\n'.join(f"| {k} | "+' | '.join(f"{r['selected_metrics']['e1_mHa']:.5f} / {r['selected_metrics']['e2_mHa']:.5f}" for r in (runs['strike/'+k],runs['paired/'+k]))+' |' for k in ['H1_L14','H1_L13','H4full_L13']))
for k,v in tokens.items():md=md.replace('{{'+k+'}}',v)
assert '{{' not in md
Path('REPORT.md').write_text(md,encoding='utf-8',newline='\n')
print('COMPLETE',len(runs),total,winner,rss)



