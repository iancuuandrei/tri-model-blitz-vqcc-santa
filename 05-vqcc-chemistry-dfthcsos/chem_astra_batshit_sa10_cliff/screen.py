# SPDX-License-Identifier: Apache-2.0
"""Evaluate exactly the official tensor routine and reject before compilation."""
from prepare import *
import re
def sha(f):
    with open(f,'rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def screen(filename,bits,reference=None):
    if reference is None:reference=load()
    r,S,beta=reference
    z=dict(np.load(filename));W=z['W']
    o=z['H2_I']-W.sum(axis=1)
    m=math.evaluate_dfthc_angle_words(z['angle_words'],W,o,S,beta,r,brot=bits,tree_edges=z['tree_edges'],energy_upper=ref.UPPER_ENERGY)
    good=m['gap_in_domain'] and 0<m['lambda_eff']<47.5 and m['Lambda']>49 and m['E_gap']>3.914898 and max(m['error_1'],m['error_2'])<.020
    m={k:(bool(v) if k=='gap_in_domain' else float(v) if np.isfinite(v) else None) for k,v in m.items()}
    row=dict(input=Path(filename).name,sha256=sha(filename),shape=list(W.shape),bits=bits,A=76+W.shape[0]*W.shape[1],metrics=m,pass_requested_gate=bool(good))
    p=Path(filename).with_suffix('.json')
    if p.exists():
        rec=json.loads(p.read_text())
        if 'logs' in rec:
            refrow=min(rec['logs'],key=lambda t:t['loss'])['metrics']
            keys=['error_1','error_2','Lambda','E_gap','lambda_eff']
            diffs={k:abs(refrow[j]-m[k]) for j,k in enumerate(keys) if m[k] is not None}
            row.update(cuda_abs_delta=diffs,word_bound=rec['bound'],positive=refrow[5],triangle_slack=refrow[6])
            assert max(diffs.values())<2e-7,(filename,diffs)
    print(row,flush=True)
    Path(filename).with_suffix('.screen.json').write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
    return row
def run(args):
    checked=json.loads(Path('inputs.json').read_text())
    for name in ['official_tei.npy','official_small.npz']:
        assert sha(name)==checked[name]
    assert sha(OFF/'scoreinfra/dfthc_math.py')==checked['dfthc_math.py']
    r=load()
    tasks=[(p,int(re.search(r'_d([0-9]+)_joint',p.name).group(1))) for p in sorted(Path().glob('*_joint.npz')) if p.with_suffix('.json').is_file()]
    if args:tasks=[(Path(a.split(':')[0]+'.npz'),int(a.split(':')[1])) for a in args]
    for path,b in tasks:
        out=path.with_suffix('.screen.json')
        if out.exists() and json.loads(out.read_text())['sha256']==sha(path):continue
        screen(path,b,r)
if __name__=='__main__':run(sys.argv[1:])

