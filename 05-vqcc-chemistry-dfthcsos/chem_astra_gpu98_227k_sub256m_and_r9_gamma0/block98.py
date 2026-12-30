# SPDX-License-Identifier: Apache-2.0
"""Independent unconstrained W-only diagnostic. Values are not table receipts."""
from receipt92 import *
from weights94 import exact_refit,tensor
checkenv()
x=Raw();x.dual()
rows=[]
for name in sys.argv[2:]:
    p=HERE/(name+'.npz')
    rc=json.loads(p.with_suffix('.cpu.json').read_text())
    assert digest(p)==rc['sha256']
    z=dict(np.load(p))
    w=z['W']
    u=decode(z['angle_words'][76:],z['tree_edges'])
    vals=[]
    for n in (1,4,10,20):
        w=exact_refit(u,w,x.M,n)
        y=tensor(u,w)
        vals.append(float(1000*np.linalg.norm(y.T@y-x.M)))
    row=dict(file=name,sha256=rc['sha256'],initial=1000*rc['official']['error_2'],unconstrained=vals,process=cpu_info())
    print(name,row['initial'],vals,flush=True)
    rows.append(row)
savejson(HERE/sys.argv[1],dict(sweeps=[1,5,15,35],probes=rows))
