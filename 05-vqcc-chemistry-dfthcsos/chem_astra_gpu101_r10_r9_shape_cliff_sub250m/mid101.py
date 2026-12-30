# Astra 101. Adapted for variable shape and physical tail banks. See NOTICE.
# SPDX-License-Identifier: Apache-2.0
"""Read only sealed SHL snapshots. Cross-check later against the completed ledger."""
from receipt92 import *
def main():
    checkenv()
    p=HERE/'runs'/sys.argv[1]
    out=HERE/('intervals_'+sys.argv[1])
    out.mkdir(exist_ok=True)
    for k in ('w240','w488','w736','w984','w1044','final'):
        if (out/(k+'.json')).exists():continue
        end=time.monotonic()+900
        while True:
            rows=(p/'events.jsonl').read_text().splitlines()
            found=[json.loads(line) for line in rows if line.endswith('}') and json.loads(line).get('state')==k]
            if found:break
            if time.monotonic()>end:raise TimeoutError(k)
            time.sleep(8)
        row=found[0]
        if 'raw' not in locals():
            raw=Raw();raw.dual()
            inputs=load()[0]
        path=p/k
        assert digest(path/'state.json')==row['sha256']
        z=states.read(path);th,w,e,mask=[z[n] for n in ('theta','w','edges','locked')]
        u=dm.reconstruct_u_vectors(th/np.pi,e)
        y=tensor(u,w,np.arange(len(u)).reshape(*w.shape[:2]))
        assert abs(1000*np.linalg.norm(y.T@y-raw.target)-row['fit_mHa'])<1e-7
        o,_=raw.offsets(y,w)
        one=np.linalg.eigh(raw.base-unpack(o.ravel()@y))[1].T
        v=dm.evaluate_dfthc_vectors(np.vstack([one,u]),w,o,raw.S,raw.beta,inputs,energy_upper=ref.UPPER_ENERGY)
        exact=1000*v['error_2']
        assert abs(exact-1000*np.linalg.norm(y.T@y-raw.M))<1e-7
        print(row['wave'],row['locked'],row['fit_mHa'],exact,flush=True)
        savejson(out/(k+'.json'),dict(row=row,official=v,e2_mHa=exact,process=cpu_info()))
if __name__=='__main__':main()
