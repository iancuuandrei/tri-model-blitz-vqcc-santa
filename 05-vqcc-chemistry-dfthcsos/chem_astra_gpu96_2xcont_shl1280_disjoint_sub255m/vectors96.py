# SPDX-License-Identifier: Apache-2.0
"""Re-evaluate all continuous snapshots and both lock ledgers on a new raw parse."""
from receipt92 import *
from physics import I,J,SC,pack
def main():
    checkenv()
    assert PINS==dict(FCIDUMP=digest(ref.PACKAGED_FCIDUMP),shifts=digest(ref.PACKAGED_FIXED_SHIFTS),checker=digest(dm.__file__),reference=digest(ref.__file__))
    v=ref.load_reference(ref.check_fcidump())
    fix=ref.load_fixed_shifts()
    x=Raw.__new__(Raw)
    x.S=dm.symmetric_from_lower(fix['Hsym_lower'],76).astype(float)
    x.beta=float(fix['H1_I'].item())-np.trace(x.S)/2
    x.base=v['h1_thc']-.5*v['electrons']*x.S+x.beta*np.eye(76)
    x.g0=ref.UPPER_ENERGY-v['ecore']+v['electrons']*x.beta
    x.M=v['tei'][I,J][:,I,J]*SC[:,None]*SC
    h=np.outer(pack(x.S),pack(np.eye(76)))
    x.M+=(h+h.T)*.5
    del h
    x.dual()
    receipt=[]
    def evaluate(name,stored,one,u,w,o):
        raw=dm.evaluate_dfthc_vectors(np.vstack([one,u]),w,o,x.S,x.beta,v,energy_upper=ref.UPPER_ENERGY)
        assert raw==stored,(name,raw,stored)
        receipt.append(dict(endpoint=name,official=raw))
        print(name,1000*raw['error_2'],peak_rss(),flush=True)
    for k in ('start77','depth/k92','depth/k107','depth/k122','depth/k127','depth/k137','depth/k137reset','depth/k137flat','depth/k147flat'):
        path=HERE/'runs'/k
        rc=json.loads((path/'cpu.json').read_text())
        assert digest(path/'corrected.npz')==rc['corrected_sha256']
        with np.load(path/'corrected.npz',allow_pickle=False) as z:
            evaluate(k,rc['official'],z['one'],z['u'],z['w'],z['o'])
    for k in ('SHL320_deep','SHL1280_early','probe_k137','probe_k137reset','probe_k137flat','probe_k147flat','relock2','focus'):
        path=HERE/'runs'/k
        rc=json.loads((path/'cpu.json').read_text())
        for row in rc['rows']:
            folder=path/row['state']
            assert digest(folder/'state.json')==row['sha256']
            a=states.read(folder)
            u=dm.reconstruct_u_vectors(a['theta']/np.pi,a['edges'])
            w=a['w'];y=tensor(u,w,np.arange(1397).reshape(11,127))
            assert abs(1000*np.linalg.norm(y.T@y-x.target)-row['fit_mHa'])<1e-8
            o,_=x.offsets(y,w)
            one=np.linalg.eigh(x.base-unpack(o.ravel()@y))[1].T
            evaluate(k+'/'+row['state'],row['vectors'],one,u,w,o)
    target=HERE/'raw_vectors96.json'
    if '--verify' in sys.argv:
        assert json.loads(target.read_text())['endpoints']==receipt
    else:
        savejson(target,dict(status='VERIFIED',all_metrics_identical=True,inputs=PINS,endpoints=receipt,
            checker='dfthcsos.scoreinfra.dfthc_math.evaluate_dfthc_vectors',process=cpu_info()))
    print('All',len(receipt),'vector endpoints matched the original CPU receipts exactly.')
if __name__=='__main__':main()
