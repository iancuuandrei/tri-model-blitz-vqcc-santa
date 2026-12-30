# SPDX-License-Identifier: Apache-2.0
from refit import optimize_fit
from common150 import *
F=next(w.parent.glob("chem_v10_147_*"))
sys.path.insert(0,str(F))
import raw_check
files=[]
for tag in ('37','35'):
    path=Path(f'chem/snap_11_127_{tag}_1.npz')
    out=Path(f'chem/deep_{tag}.npz')
    fit,info=optimize_fit(dict(np.load(path)),320,48)
    np.savez(out,**fit)
    g.safe_dump_json(f'chem/deep_{tag}.json',info)
    files.append(out)
    print(tag,info['post'],info['w_fit'],flush=True)
raw_check.run(files)

