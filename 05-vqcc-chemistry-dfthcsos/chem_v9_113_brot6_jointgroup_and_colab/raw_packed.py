# SPDX-License-Identifier: Apache-2.0
"""Stream all raw two-electron records from the actual Colab package."""
from guard import peak
import numpy as np,json
from pathlib import Path
from common import I,J,SCALE as s,ref,dm,D,N,sha,ROOT
from lambda_floor_polish import factors
f=ref.check_fcidump()
sh=ref.load_fixed_shifts()
S=dm.symmetric_from_lower(sh['Hsym_lower'],N).astype(float)[I,J]*s
raw=np.zeros((D,D),'f4')
index=np.zeros((77,77),int)
index[I+1,J+1]=index[J+1,I+1]=np.arange(D)
count=0
with f.open('rb') as lines:
    for line in lines:
        if b'&END' in line:break
    for line in lines:
        fields=line.split()
        if len(fields)!=5 or fields[4]==b'0':continue
        val,i,j,k,l=fields
        a=index[int(i),int(j)];b=index[int(k),int(l)]
        raw[a,b]=raw[b,a]=float(val);count+=1
assert count==D*(D+1)//2
m=np.load(ROOT/'M.npy',mmap_mode='r')
diag=np.flatnonzero(I==J)
diff=0.;rows={}
for fn in [Path('assigned_'+str(r)+'.npz') for r in (36,28,24)]+list((ROOT/'checks').glob('*.npz')):
    with np.load(fn) as z:
        if 'words2' in z:
            words=z['words2'];w=z['w_b_rho_c'];bits=int(z['bits'])
        else:
            words=z['angle_words'][76:];w=z['W'];bits=int(z['brot'])
        e=z['tree_edges']
    seen={0}
    for x,y in e:
        assert x in seen and y not in seen;seen.add(y)
    assert words.max()<1<<bits and len(seen)==N
    v=dm.reconstruct_u_vectors(words/(1<<(bits-1)),e)
    v/=np.linalg.norm(v,axis=1,keepdims=True)
    Y=factors(v.reshape(*w.shape[:2],N),w)
    loss=0.
    for j in range(0,D,64):
        h=raw[j:j+64].astype(float)
        h*=s[j:j+len(h),None];h*=s[None,:]
        for k in diag:
            if j<=k<j+len(h):h[k-j]+=.5*S
            h[:,k]+=.5*S[j:j+len(h)]
        diff=max(diff,float(np.max(abs(h-m[j:j+len(h)]))))
        h-=Y[:,j:j+len(h)].T@Y;loss+=np.vdot(h,h)
    val=float(1000*np.sqrt(loss))
    if bits==6:assert abs(val-json.loads(fn.with_suffix('.json').read_text())['psd_mHa'])<1.e-7
    rows[fn.name]=dict(sha256=sha(fn),e2_mHa=val)
    print(fn.name,val,flush=True)
assert diff<1e-12
data=dict(count=count,max_abs_diff=diff,checks=rows,FCIDUMP=sha(f),M=sha(ROOT/'M.npy'),peak=peak())
Path('replay_packed.json').write_text(json.dumps(data,indent=2))

