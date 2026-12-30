# SPDX-License-Identifier: Apache-2.0
"""Non-serializing gate. Compare to the archived PRE-lowering ledger."""
from archive36 import *
def budget(folder):
    assert (folder/'run.log').exists()
    def load(t):return read(folder/'stack'/(t+'.json'))
    ledger0=read(ROOT/'receipts/abi.json')
    expected=ledger0['VERIFIED']['controller']
    schedule=load('ordered36')
    assert schedule['counts']==expected['counters'] and schedule['peak_seven_mask_groups']==expected['peak_groups']
    assert len(schedule['orders'])==195
    for a,b in zip(schedule['orders'],expected['events'],strict=True):
        assert a[:4]==b[:4] and a[5]==b[5] and a[4]+6<=889
    rows=load('calls')
    b=Counter();s=Counter()
    for r in rows:
        t=r['static_T'];b[r['stage']]+=t
        if 'leaf36.py' in r['path'] and '/inplace15' in r['path']:s['new']+=t
        elif '/narrow19' in r['path']:s['old']+=t
    assert s==dict(new=166*15,old=29*19),s
    a=Counter()
    with zipfile.ZipFile(OLD/'evidence.zip') as h:
        for r in json.loads(h.read('isolated/stack/calls.json')):
            a[r['stage']]+=r['static_T']
    assert set(a)==set(b)
    change={k:a[k]-b[k] for k in a if a[k]!=b[k]}
    print('VERIFIED',a,b,change,s,flush=True)
    assert change==ledger0['VERIFIED']['local_savings'],change
    assert sum(a.values())==326113 and sum(b.values())==325449
    st=load('stages')
    assert st[-1]['exit']==840 and max(r['peak'] for r in st)==889
    assert all(r['peak']<=889 for r in st)
    log=(folder/'run.log').read_text(encoding='utf-8-sig')
    assert 'VERIFIED ledger end, no serialization 840' in log
    assert not list(folder.rglob('*.kmb')) and not list(folder.rglob('*.kmx'))
    assert sha(folder/'router36.py')==sha(ROOT/'chair/router36.py')
    assert sha(folder/'leaf36.py')==sha(ROOT/'chair/leaf36.py')
    routes=read(ROOT/'receipts/routes.json')['VERIFIED']
    assert routes['groups']['weighted']==dict(seen=102400,admitted=102400,exceptional_converter=0,unmatched=0,unmatched_shots=0)
    assert len(routes['routes'])==147 and all(r['failed_match']==0 for r in routes['routes'])
    inv=read(ROOT/'receipts/reverse.json')['VERIFIED']
    assert inv['invalid']==0 and inv['heads']==33*103004 and inv['phase_checks']==1023138732
    assert all(m['byte_identical'] for m in read(ROOT/'COUNCIL.json').values())
    # No credit for the 317 T of legacy lowering except the isolated jet
    # identities which touch different products. Discard the old 2T cache.
    old=read(OLD/'RESULTS.json')
    assert old['static_T']==325796
    raw=sum(b.values());assumed=raw-(42+273)
    assert assumed==325134
    # 32 upper guards, one norm per independent six-bit mask. The
    # scalar inverse still has its own nonzero test inside the primitive.
    margin=old['static_T']-assumed-32*15/64
    score=old['official_mean_score']*(1-margin/old['official_mean_T'])/1e9
    assert margin==654.5 and margin>500
    return dict(raw=sum(a.values()),new_raw=raw,paid=s,stages=st,after=b,change=change,peak=889,
       controller=schedule,sign_checks_147=routes['sign_checks'],sign_checks_S2=inv['phase_checks'],
       subprograms=166,unconditional_new_norms=32,ordered_sha=sha(folder/'stack/ordered36.json'),
       scratch_scope_bytes=387973120),dict(isolated_margin_after_guard_and_lost_cache=margin,
       cost_zero_mask=32*15/64,Q=889,static_after_expected_jets=assumed,B_if_no_new_failures=score,
       emission_threshold_met=True,scope='Gate for first full build only. Assumes postpass can still apply the eight independent jet edits. Official mode must use new samples. No score until qualification.')
if __name__=='__main__':
    a,b=budget(ROOT/'tmp/check01')
    save('gate',a,**b)
    print('PROJECTED',b)
