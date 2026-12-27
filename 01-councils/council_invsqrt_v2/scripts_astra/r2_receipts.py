"""Verify the independently replayable receipts, including external inputs."""
from common import *
names='root meter_cut meter_lane sign_cut sign_lane rank patch_cut patch_lane local roll partial dd6 fuse_cut fuse_lane width care assist ho combine35 angles refold mac native cross'.split()
r={}
paths=[]
for k in names:
    p=HERE/f'r2_{k}.json'
    d=r[k]=load(p);paths.append(p)
    for f,h in d['sha256'].items():assert fingerprint(ROOT/f)==h,(k,f)
    assert d['peak_working_set_bytes']<250_000_000
for w,count,gate in [('cut',1476.25,1560),('lane',1471.75,1556)]:
    a=r['meter_'+w]
    assert len(a['events'])==144 and a['cost']['products']==count and a['cost']['static']==gate
    assert r['rank'][w]['survivors']==0
    assert r['patch_'+w]['new']['expected']==count-.5
    b=r['fuse_'+w];assert b['bill']['products']==count-1
    for z in (r['sign_'+w],r['patch_'+w]['proof'],b['all']):
        assert z['phase']['count']==z['yielded']==N and z['dirty']==z['unpaid']==z['phase']['failures']==0
        assert z['phase']['margin']==71998893
assert r['root']['n']==r['refold']['N']==N
assert r['refold']['round_trip_CCX']==1568
assert r['care']['reachable']==r['combine35']['distinctP']==447324
assert r['combine35']['expected']==143.6328125 and r['dd6']['RT']==20.78125
assert r['local']['ccz']['rev']['expected']==13.75
assert r['roll']['9']['expected_inverse']==18.3828125
assert r['mac']['15']['round_trip']==322 and r['mac']['13']['x']==r['mac']['15']['x']==N
assert r['native']['phase']['count']==N and r['native']['phase']==r['fuse_lane']['all']['phase']
assert r['native']['counts']==r['fuse_lane']['bill']
assert r['native']['canonical_text_digest']=='aee2792cdc64af1f937f00b6785902d3a1bb2944e0a6d16b5bf0b02c6ff7b7c6'
assert r['angles']['certificate']['bound']<0
assert all(v['count']==N for doc in ('angles','care') for v in r[doc]['phase'].values())
assert r['cross']['m8']['our_test']['N407']['count']==N
paths+=list(HERE.glob('r2_*.py'))+[HERE/'r2_replay.ps1',HERE/'r2_P.bin']
paths+=list(HERE.glob('*.whl'))+[HERE/'common.py',HERE/'lift.py',HERE/'asymmetric.py',HERE/'reflection.py']
stats=dict(N=N,peak_bytes=max(d['peak_working_set_bytes'] for d in r.values()),receipts=len(r),
    python=sys.version, numpy=np.__version__,times={k:v['seconds'] for k,v in r.items()},
    SHA256={p.name:fingerprint(p) for p in sorted(paths)})
dest=HERE/'ROUND2_RECEIPTS.json';dest.write_text(json.dumps(stats,indent=2)+'\n',encoding='utf-8')
print(len(r),'receipts passed. Max peak bytes',stats['peak_bytes'],'SHA256',fingerprint(dest))
