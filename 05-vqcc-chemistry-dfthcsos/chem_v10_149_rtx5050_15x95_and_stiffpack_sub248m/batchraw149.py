# SPDX-License-Identifier: Apache-2.0
"""Refresh raw FCIDUMP receipts for all distinct selected, screened, and unsuccessful endpoints."""
from receipt92 import *
from pathlib import Path
import hashlib,sys
def run():
    for f,h in json.loads((HERE/'official_pins.json').read_text()).items(): assert digest(Path(ref.__file__).parents[1]/f)==h
    inputs=ref.load_reference(ref.check_fcidump()),ref.load_fixed_shifts()
    raw,f=inputs
    s=dm.symmetric_from_lower(f['Hsym_lower'],76).astype(float)
    beta=float(f['H1_I'])-np.trace(s)/2
    for p0 in ('forge/inputs/15_95_29.npz','forge/runs/continuous/15_95_29.npz','forge/runs/continuous/15_95_29_high.npz','forge/inputs/CPU15.npz'):
        p=HERE/p0
        if not p.exists():continue
        pin=digest(p)
        with np.load(p) as z:u,w,o=z['U'],z['W'],z['H2_I']
        assert digest(p)==pin
        x=dm.reconstruct_x(u,w)
        x=np.tril(x)+np.tril(x,-1).swapaxes(-2,-1)
        h=dm.build_h1_prime(raw['h1_thc'],s,beta,raw['electrons'],o,x)
        one=np.linalg.eigh(h)[1].T
        del x
        v=dm.evaluate_dfthc_vectors(np.vstack([one,u.reshape(-1,76)]),w,o,s,beta,raw,energy_upper=ref.UPPER_ENERGY)
        savejson(HERE/'receipts'/('continuous_'+pin[:12]+'.json'),dict(file=p0,sha256=pin,metrics=v,peak_rss=peak_rss(),status='VERIFIED continuous only'))
        print('continuous',p0,v['error_2']*1e3,peak_rss(),flush=True)
    files=list(sorted(Path('exports').glob('*.npz')))
    for kind in ('screen.json','done.json'):
        for p in sorted(Path('work').glob('*/*/'+kind)):
            files.append(Path(json.loads(p.read_text())['path']))
    files+=sorted(Path('work').glob('*/*/coupled0.npz'))
    files += [Path(json.loads(p.read_text())['path']) for p in sorted(Path('extensions').glob('*/best.json'))]
    files+=sorted(Path('extensions').glob('rescue_*/step*.npz'))
    pins={json.loads(f.read_text())['sha256'] for f in Path('receipts').glob('*.raw.json')}
    for p in files:
        h=digest(p)
        if h in pins:continue
        rec=table(p.resolve(),inputs)
        name='__'.join(p.with_suffix('').parts[1:])
        rec.update(name=name,metrics=rec['official'],chemistry_pass=rec['passes'],reference_reparsed=True,peak_rss=peak_rss(),status='VERIFIED')
        assert h==rec['sha256']
        dest=HERE/'receipts'/(name+'.raw.json')
        if dest.exists():dest=dest.with_name(name+'_'+h[:10]+'.raw.json')
        savejson(dest,rec);pins.add(h)
        print(name,rec['passes'],rec['metrics']['error_1']*1000,rec['metrics']['error_2']*1000,peak_rss(),flush=True)
if __name__=='__main__':run()


