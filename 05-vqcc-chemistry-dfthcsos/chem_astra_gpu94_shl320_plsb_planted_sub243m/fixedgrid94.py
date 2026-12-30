# SPDX-License-Identifier: Apache-2.0
"""A weight-only diagnostic after the main ladder. No angle changes.
Perform exact per-group PSD rank-37 updates without taxing normalization.
This is a finite search and is not a lower bound."""
from recover94 import *
def main():
    x=Raw();x.dual()
    dest=HERE/'diagnostics/weights';dest.mkdir(parents=True,exist_ok=True)
    records=[];paths=[]
    for name in ('A1C_10','A1R_12','B1_12','B2_14'):
        for stem in ('initial','table'):
            src=HERE/'runs'/name/(stem+'.npz')
            rec=json.loads(src.with_suffix('.cpu.json').read_text())
            assert rec['sha256']==digest(src)
            z=dict(np.load(src))
            q,w,x.e=z['angle_words'],z['W'],z['tree_edges']
            u=decode(q[N:],x.e)
            w=exact_refit(u,w,x.M,sweeps=20)
            y=tensor(u,w)
            o=x.offsets(y,w)[0]
            f=dest/(name+'_'+stem+'.npz')
            store(x,q,w,o,f)
            assert np.array_equal(np.load(f)['angle_words'],q)
            records.append(dict(name=name,stage=stem,source=rec['sha256'],file=f.name,sweeps=20,sha256=digest(f)))
            paths.append(str(f))
            print(name,stem,peak_rss(),flush=True)
    savejson(dest/'diagnostics.json',dict(rows=records,process=cpu_info()))
    subprocess.run([sys.executable,'-u','-B','receipt92.py',*paths],check=True)
if __name__=='__main__':main()

