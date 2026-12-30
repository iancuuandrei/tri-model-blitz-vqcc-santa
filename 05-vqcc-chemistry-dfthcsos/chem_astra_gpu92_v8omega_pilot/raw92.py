# SPDX-License-Identifier: Apache-2.0
"""Fresh raw-file control of every passing table and the A1 continuous endpoints."""
from receipt92 import *
def raw_all():
    checkenv()
    assert PINS==dict(FCIDUMP=digest(ref.PACKAGED_FCIDUMP),shifts=digest(ref.PACKAGED_FIXED_SHIFTS),checker=digest(dm.__file__),reference=digest(ref.__file__))
    raw=ref.load_reference(ref.check_fcidump())
    fixed=ref.load_fixed_shifts()
    s=dm.symmetric_from_lower(fixed['Hsym_lower'],76).astype(np.float64)
    beta=float(fixed['H1_I'].item())-np.trace(s)/2
    checks=[]
    files=[HERE/'control85/cpu.json']+sorted(HERE.glob('runs/*/*/table.cpu.json'))
    for src in files:
        prior=json.loads(src.read_text())
        if not prior['passes']:continue
        row=table(HERE/prior['path'],(raw,fixed))
        assert row['sha256']==prior['sha256'] and row['official']==prior['official'] and row['passes']
        row.update(metrics_equal_exactly=True,reference_reparsed=True,original_receipt_sha256=digest(src))
        checks.append(row)
        print(row['path'],row['sha256'],row['process']['peak_host_bytes'],flush=True)
    for src in sorted(HERE.glob('runs/A1*/s*/cpu.json')):
        prior=json.loads(src.read_text())
        case=src.parent/'corrected.npz'
        assert digest(case)==prior['corrected_sha256']
        with np.load(case) as z:
            v=dm.evaluate_dfthc_vectors(np.vstack([z['one'],z['u']]),z['w'],z['o'],s,beta,raw,energy_upper=ref.UPPER_ENERGY)
        assert v==prior['official']
        checks.append(dict(path=case.relative_to(HERE).as_posix(),sha256=digest(case),kind='continuous',metrics_equal_exactly=True,
                           reference_reparsed=True,official=v,process=cpu_info()))
        print(case.parent.name,v['error_2'],peak_rss(),flush=True)
    assert any('local_42' in r['path'] for r in checks)
    savejson(HERE/'raw_replays.json',dict(records=checks,raw_FCIDUMP=str(ref.PACKAGED_FCIDUMP),input_sha256=PINS,
            reference_reparsed=True,metrics_equal_exactly=True,process=cpu_info()))
if __name__=='__main__':raw_all()
