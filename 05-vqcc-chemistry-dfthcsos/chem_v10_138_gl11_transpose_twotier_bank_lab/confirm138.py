# SPDX-License-Identifier: Apache-2.0
"""Check all packed entries used in the relaxations against the raw integral source."""
from raw138 import start,lib,peak,save,V,np,Path,I,J,SCALE,json,score,hashlib
import raw138 as reader
from onebody_residue import decode
from lambda_floor_polish import factors
start()
M=np.load(V/'M.npy',mmap_mode='r')
tei=reader.raw['tei']
S=reader.S[I,J]
diag=(I==J).astype('f8')
mx=0.
for k in range(0,len(I),64):
    ii=slice(k,k+64)
    z=tei[I[ii,None],J[ii,None],I[None,:],J[None,:]]
    z+=.5*S[ii,None]*diag
    z+=.5*diag[ii,None]*S
    z*=SCALE[ii,None]*SCALE
    mx=max(mx,float(abs(z-M[ii]).max()))
assert mx<1.e-12
check={}
for k in json.loads(Path('dual.json').read_text()):
    d=json.loads(Path('deep',k+'.json').read_text())
    p=Path('deep',k+'.npz')
    if not p.exists():continue
    with np.load(p) as x:
        w=x['W'];u=decode(x['angle_words'][76:],x['tree_edges']).reshape(*w.shape[:2],76)
        u/=np.linalg.norm(u,axis=-1,keepdims=True)
        assert hashlib.sha256(x['angle_words'].tobytes()).hexdigest()==d['qhash']
        Y=factors(u,w)
        loss=0.
        for j in range(0,len(I),64):
            r=M[j:j+64]-Y[:,j:j+64].T@Y
            loss+=np.sum(r*r)
        assert abs(np.sqrt(loss)-d['error_2'])<1.e-10
        check[k]=dict(packed_e2=float(np.sqrt(loss)),official_e2=d['error_2'])
save('confirm.json',dict(entries=M.size,max_abs_diff=mx,matched=check,peak_bytes=peak()))
print(mx,check,peak(),flush=True)
