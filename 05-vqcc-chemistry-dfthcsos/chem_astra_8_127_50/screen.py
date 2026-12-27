# SPDX-License-Identifier: Apache-2.0
"""Score numerical candidates using the unmodified official math before circuit selection."""
import numpy as np
from pathlib import Path
import hashlib,json
from dfthcsos import verify as official
from dfthcsos.scoreinfra.dfthc_math import evaluate_dfthc_angle_words
from chem import N,step,decode,pack,problem,exact,i,j,scale
from finish import signed,optimize_one

def screen():
    ref=official.load_inputs('guarded.npz')
    h=problem()
    # Independently validate the existing cache against this fresh official read.
    m=ref.ref['tei'][i[:,None],j[:,None],i,j]
    shift=np.outer(ref.S[i,j],i==j)
    G=(m+.5*(shift+shift.T))*scale*scale[:,None]
    cache={'G':float(np.linalg.norm(h['G']-G)),
           'h':float(np.linalg.norm(h['h']-(ref.ref['h1_thc']-56.5*ref.S+ref.beta_1*np.eye(N)))),
           'const':float(abs(h['const']-(ref.energy_upper-ref.ref['ecore']+113*ref.beta_1)))}
    assert max(cache.values())<1.e-12
    print('cache deviations',cache,flush=True)
    records=[]
    for short in ('near44','near50','near51','near48','guarded'):
        z=np.load(short+'.npz')
        if short=='guarded':
            w=z['W'];o=z['H2_I']-w.sum(1);e=z['tree_edges'];words=z['angle_words']
        else:
            t=z['t']; w=z['w']; e=z['edges']
            assert np.max(abs(t/step-np.rint(t/step)))<1.e-7
            u=decode(t,e)
            o,w1=optimize_one(u,w,e,h,iters=100)
            words=np.vstack((w1,signed(u,e).reshape(-1,N-1)))
            assert np.max(abs(pack(u.reshape(-1,N))-pack(decode(words[N:]*step,e))))<1.e-12
            np.savez(short+'_numeric.npz',W=w,U=decode(words[N:]*step,e).reshape(u.shape),
              tree_edges=e,angle_words=words,H2_I=o+w.sum(1),H1_I=np.array(0.),Hsym_lower=np.zeros(len(scale)))
        r=evaluate_dfthc_angle_words(words,w,o,ref.S,ref.beta_1,ref.ref,brot=7,tree_edges=e,energy_upper=ref.energy_upper)
        costs=official.heuristic_costs(N,*w.shape,7)
        row=dict(name=short,shape=list(w.shape),brot=7,J=5,rows=len(words),
                 numeric_gate=bool(official.passes_accuracy(r)),metrics=r,
                 packed_check=exact(decode(words[N:]*step,e).reshape(*w.shape[:2],N),w,h['G']),
                 heuristic_toffoli=costs['toffoli'],Q=costs['qubits']+35)
        assert abs(row['packed_check']-r['error_2'])<1.e-12
        print(row,flush=True)
        records.append(row)
        Path('screen.json').write_text(json.dumps(dict(cache_errors=cache,records=records),indent=2,default=float)+'\n')
if __name__=='__main__':screen()
