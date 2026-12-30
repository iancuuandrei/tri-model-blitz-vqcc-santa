# SPDX-License-Identifier: Apache-2.0
from receipt92 import *
from verify95 import validate,read
from ledger95 import ledger
def main():
    checkenv()
    z=read(HERE/'RESULTS.json')
    old=ledger()
    assert all(v==z[k] for k,v in old.items())
    cache={}
    for arm in z['stage2']:
        for t in arm['trials']:
            if not t['proof'] or t['proof'] in cache:continue
            q=np.load(HERE/t['table'],allow_pickle=False)['angle_words']
            cache[t['proof']]=validate(q,read(HERE/t['proof']))
            print(arm['tag'],t['proof'],cache[t['proof']]['ccx'],flush=True)
    for alt in z['alternate_B0']:
        f=HERE/alt['source']
        q=np.load(f) if f.suffix=='.npy' else np.load(f)['angle_words']
        assert validate(q,read(HERE/alt['proof']))['ccx']==alt['ccx_after']
    expected=read(HERE/z['independent_readback'])
    assert PINS==dict(FCIDUMP=digest(ref.PACKAGED_FCIDUMP),shifts=digest(ref.PACKAGED_FIXED_SHIFTS),checker=digest(dm.__file__),reference=digest(ref.__file__))
    f=HERE/expected.get('export',expected['path'])
    q=np.load(f,allow_pickle=False)['angle_words']
    v=validate(q,read(HERE/z['selected_proof']))
    result=table(f,(ref.load_reference(ref.check_fcidump()),ref.load_fixed_shifts()))
    assert result['official']==expected['official'] and result['sha256']==expected['sha256'] and result['passes']==expected['passes']
    assert v['ccx']==expected['proof_readback']['ccx']
    print('Independent chemistry and all linked traces matched',result['official'],result['process'])
if __name__=='__main__':main()
