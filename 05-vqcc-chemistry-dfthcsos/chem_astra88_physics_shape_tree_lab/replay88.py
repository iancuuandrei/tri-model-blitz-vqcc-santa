# SPDX-License-Identifier: Apache-2.0
"""Re-evaluate saved integer tables on the original raw official FCIDUMP.
Run python -B replay88.py sixbit_witness.npz scaled_submission_base_11_127_37.npz
or pass a lock_tables/<chart>_<copies>_<n>_<m>_<L>.npz record.
No cached integral file is needed.
"""
from core88 import *
def load_case(p):
    if p.parent.name=='lock_tables':
        c=int(p.stem.split('_')[1]);t0,q0,w,o=from_archive(base(c))
        a=np.load(p)
        w=w.reshape(-1,c)[a['order'][N:]-N].reshape(w.shape)
        return a['t'],a['q'],w,o,7
    z=rr.load_factorization(p)
    t,q,w,o=from_archive(p)
    bits=6 if p.name=='sixbit_witness.npz' or p.name.startswith('shl_') and p.stem.split('_')[2]=='6' else 7
    assert np.max(abs(decode(q[N:],t,bits)-z['U'].reshape(-1,N)))<1.e-13
    return t,q,w,o,bits
if __name__=='__main__':
    ref=rr.load_reference(rr.check_fcidump())
    names=sys.argv[1:] or ['sixbit_witness.npz','scaled_submission_base_11_127_37.npz','scaled_submission_base_11_127_42.npz','f10_onebody_retained.npz']
    for name in names:
        p=Path(name).resolve(strict=True)
        assert p.is_relative_to(HERE)
        t,q,w,o,bits=load_case(p)
        result=metric(t,q,w,o,bits,ref)
        print(json.dumps(dict(path=p.name,sha=sha(p),bits=bits,metrics=result,peak=peak())),flush=True)
