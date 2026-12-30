# SPDX-License-Identifier: Apache-2.0
"""Independent continuous rescore of the sibling gap-corrected warm starts."""
from measure import *
from cost80 import csvwrite
def run():
    raw=rawref();rows=[];hashes={}
    for v,case in [('v5','R22'),('v5','R14'),('v6','B'),('v6','A'),('v6','D')]:
        p=HERE.parent/('chem_astra_'+v+'apex_rtx5050_allgreen')/'runs'/case/'continuous/gap_corrected'
        s=json.load(open(p/'state.json'))
        hashes[str(p/'state.json')]=sha(p/'state.json')
        z={}
        for k in ['w','u','o','tie']:
            f=p/(k+'.npy');hashes[str(f)]=sha(f)
            assert sha(f)==s[k]
            z[k]=np.load(f,allow_pickle=False)
        w,o=z['w'],z['o'];u=unit(z['u'])[z['tie']].reshape(-1,76)
        for pad in ([0,1] if case in ('R22','R14') else [0]):
            if pad:
                us=u.reshape(*w.shape[:2],76)
                u=np.concatenate([us,us[:,-1:]],1).reshape(-1,76)
                w=np.pad(w,((0,0),(0,1),(0,0)))
            v0=metrics(np.vstack([np.linalg.eigh(h1(u,w,o))[1].T,u]),None,w,o,raw,True)
            rows.append(dict(source=v+'_'+case,shape='/'.join(map(str,w.shape)),pad=pad,continuous_e2_mHa=1000*v0['error_2'],
              continuous_e1_mHa=1000*v0['error_1'],lambda_eff=v0['lambda_eff'],E_gap=v0['E_gap'],peak=check()))
            print(rows[-1],flush=True)
    save('results/warm_sources.json',hashes);csvwrite('results/warm_starts.csv',rows)
if __name__=='__main__':run()
