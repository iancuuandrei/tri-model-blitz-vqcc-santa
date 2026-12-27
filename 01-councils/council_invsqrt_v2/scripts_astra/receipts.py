"""Verify references, assertions, local hashes and per-process peak."""
from common import *
names='native reflection decoder full_decoder sparse mbu care lift asymmetric pebbles inverse special factor cuts lowtag backward account'.split()
result={}
for key in names:
    p=HERE/(key+'.json'); r=load(p)
    for f,h in r['sha256'].items():assert fingerprint(ROOT/f)==h,(f,key)
    assert r['peak_working_set_bytes']<250_000_000
    result[key]=r
def go(key):return result[key]
assert go('native')['invsqrt']['phase']['count']==go('native')['lowtof']['phase']['count']==N
assert go('pebbles')['milp']['lowtof']['66'] is None
assert go('pebbles')['milp']['lowtof']['67']['products']==1149.5
assert go('pebbles')['milp']['Cut9']['36']['products']==1476.25
assert go('sparse')['repair']['gate_replay_N']==N and go('sparse')['repair']['sign_failures']==0
assert go('backward')['replay']==N and go('backward')['mismatch']==go('backward')['sign_failures']==0
assert go('cuts')['not_resolved']==[] and len(go('cuts')['small_pairs'])==14
assert go('lowtag')['rounded_assist']['tested']==3145728
assert go('asymmetric')['kg']['round_trip']==42.5
assert go('care')['phase']['two_rails']['count']==N
assert go('account')['lift_with_ghost']['kg']['CCX_eq']==83025676.5
files=[HERE/(key+'.json') for key in names]+list(HERE.glob('*.py'))+list(HERE.glob('*.whl'))+[HERE/'reproduce.ps1']
stats=dict(N=N,peak_bytes=max(t['peak_working_set_bytes'] for t in result.values()),n_receipts=len(names),
    python=sys.version, numpy=np.__version__, times={key:t['seconds'] for key,t in result.items()},
    SHA256={p.name:fingerprint(p) for p in sorted(files)})
dest=HERE/'RECEIPTS.json';dest.write_text(json.dumps(stats,indent=2)+'\n',encoding='utf-8')
print(len(names),'receipts passed. Max peak bytes',stats['peak_bytes'],'SHA256',fingerprint(dest))
