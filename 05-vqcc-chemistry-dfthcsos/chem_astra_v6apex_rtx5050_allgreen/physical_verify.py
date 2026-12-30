# SPDX-License-Identifier: Apache-2.0
"""Call the official equations on the physical sign-rewritten words as well."""
from readback import *
from schedule import plant_sign_gauge
from orientation import controls
from verify_tables import ranks
from physics import savejson
def main():
    raw,fixed=load()
    s=dm.symmetric_from_lower(fixed['Hsym_lower'],N).astype(float)
    beta=float(fixed['H1_I'].item())-np.trace(s)/2
    checks=[]
    files=sorted(HERE.glob('submission_*.npz'))+sorted((HERE/'variants').glob('submission_*.npz'))
    for path in files:
        rec=json.loads(path.with_suffix('.official.json').read_text())
        v=json.loads(path.with_suffix('.widths.json').read_text())
        assert digest(path)==rec['archive_sha256']==v['sha256']
        with np.load(path,allow_pickle=False) as z:
            q=z['angle_words'];tree=z['tree_edges'];w=z['W'];o=z['H2_I']-w.sum(1)
        g=controls(len(q))
        assert g==v['gauge']
        post,_=plant_sign_gauge(q,tree,5,g)
        post=post.astype('u1')
        assert hashlib.sha256(post.tobytes()).hexdigest()==v['post_sign_sha256'] and ranks(post,16)==v['post_sign_m16']
        a=dm.evaluate_dfthc_angle_words(post,w,o,s,beta,raw,brot=7,tree_edges=tree,energy_upper=ref.UPPER_ENERGY)
        delta={k:abs(a[k]-rec['official'][k]) for k in ('error_1','error_2','E_SOS','E_gap','Lambda','lambda_eff')}
        assert max(delta.values())<1.e-8 and a['gap_in_domain'] and a['Lambda']>49 and a['E_gap']>3.914898
        assert max(a['error_1'],a['error_2'])<=(.01995 if rec['gate'] else .019985) and a['lambda_eff']<=46.935
        checks.append(dict(path=path.relative_to(HERE).as_posix(),sha256=digest(path),post_sign_sha256=v['post_sign_sha256'],
              post_sign_m16=v['post_sign_m16'],official=a,absolute_deltas=delta))
        print(path.name,max(delta.values()),flush=True)
    assert 'torch' not in sys.modules and peak_rss()<500000000
    savejson(HERE/'post_sign_chemistry.json',dict(archives=checks,inputs=PINS,pid=os.getpid(),peak_rss=peak_rss(),torch_imported=False))
    print("Physical sign readbacks PASS",len(checks),flush=True)
if __name__=='__main__':main()
