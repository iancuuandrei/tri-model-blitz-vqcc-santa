# SPDX-License-Identifier: Apache-2.0
"""Evaluate full arrays with unmodified Google math. This is not a loader-verifier receipt."""
from refine import correct
from raw import *
from dual import makeY
from topology import discrete,decode_on
import hashlib,json,time
def sha(f):
    with open(f,'rb') as stream:return hashlib.file_digest(stream,'sha256').hexdigest()
def measure(tag,names,trees=False):
    target=OFF/'verify.py'
    h=sha(target)
    assert h=='0775be7a528922367caebe9e4d051d6199811f1aefeaa4b793eaaa4621b8ec9d'
    raw=ref.check_fcidump()
    fixed=ref.load_fixed_shifts()
    S=math.symmetric_from_lower(fixed['Hsym_lower'],n).astype(float)
    beta=float(fixed['H1_I'].item())-.5*np.trace(S)
    source=ref.load_reference(raw)
    record=dict(verify_sha256=h,fcidump_sha256=ref.FCIDUMP_SHA256,
                fixed_sha256=ref.FIXED_SHIFTS_SHA256,math_sha256=sha(math.__file__),metrics={})
    if Path('tolerant.npz').exists():
        continuous=np.load('tolerant.npz',allow_pickle=False)
        U,W,O=continuous['V'],continuous['W'],continuous['O']
        A=source['h1_thc']-56.5*S+beta*np.eye(n)
        H=A-unpack(O.ravel()@makeY(U,W))
        vec=np.vstack([np.linalg.eigh(H)[1].T,U.reshape(-1,n)])
        exact=math.evaluate_dfthc_vectors(vec,W,O,S,beta,source,energy_upper=ref.UPPER_ENERGY)
        measured=min(json.loads(Path('tolerant.json').read_text()),key=lambda row:(row['lambda_eff']>46.9,row['error_2']))
        for key in ('error_1','error_2','E_gap','lambda_eff','Lambda'):
            assert abs(exact[key]-measured[key])<1e-8
        record['continuous_only']=exact
        print('continuous only',exact,flush=True)
    def add(name,E,q,W,o,**details):
        t=time.monotonic()
        r=math.evaluate_dfthc_angle_words(q,W,o,S,beta,source,brot=7,tree_edges=E,energy_upper=ref.UPPER_ENERGY)
        passed=bool(max(r['error_1'],r['error_2'])<=.02 and r['E_gap']>3.914898 and r['gap_in_domain'])
        row={**r,'pass_chemistry':passed,'shape':W.shape,**details}
        record['metrics'][name]=row
        print(name,round(time.monotonic()-t,2),row,flush=True)
        Path(tag+'.json').write_text(json.dumps(record,indent=2)+'\n')
    for name in names:
        path=Path(name+'-measured.npz')
        f=np.load(path,allow_pickle=False)
        W=f['W']
        E=f['tree_edges']
        q=f['angle_words']
        assert np.allclose(f['U'],decode_on(q[n:],E).reshape(f['U'].shape),rtol=0,atol=2e-14)
        add(name,E,q,W,f['H2_I']-W.sum(1),hash=sha(path))
        want=json.loads(Path(name+'-measured.json').read_text())
        for k in ('error_1','error_2','E_gap','lambda_eff','Lambda'):
            assert abs(record['metrics'][name][k]-want[k])<1e-8,(name,k)
    if trees:
        f=np.load('long45.npz')
        U,W=f['V'],f['W']
        den=pack(np.load('density.npy'))
        A=source['h1_thc']-56.5*S+beta*np.eye(n)
        G=ref.UPPER_ENERGY-source['ecore']+113*beta
        for key,row in json.loads(Path('long45-trees.json').read_text())['records'].items():
            E=np.array(row['edges'])
            q=discrete(U,E)
            Y=makeY(decode_on(q,E),W)
            o=-Y@den
            R,O,H=correct(W,o,A,Y,G)
            one=discrete(np.linalg.eigh(H)[1].T,E)
            add('direct_'+key,E,np.vstack([one,q.reshape(-1,n-1)]),R,O)
    assert sha(target)==h
if __name__=='__main__':
    measure(sys.argv[1],[a for a in sys.argv[2:] if a!='--trees'],'--trees' in sys.argv)
