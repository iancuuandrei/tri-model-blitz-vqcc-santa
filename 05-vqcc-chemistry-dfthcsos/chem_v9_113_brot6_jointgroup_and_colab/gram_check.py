# SPDX-License-Identifier: Apache-2.0
from refine import *
e,q,w=read('assigned_24');u=decode(e,q)
G,*_=geometry(u)
vals,V=np.linalg.eigh(G)
n=V[:,0];p=(n.reshape(w.shape[:2])**2).sum(1)
z=np.linalg.eigvalsh(np.diag(1-2*p)+np.outer(p,p))
d=min(float(1-p.max()),float(z[z>1e-10][0]))
row=json.loads(Path('assigned_24.json').read_text())
assert abs(vals[0])<1e-12 and vals[1]>1.e-6
lo=float(np.sqrt(row['signed_mHa']**2-(1000*row['normal_residual']/vals[1])**2/d))
s=dict(gram=vals[:4].tolist(),normal_factor_eigen=z[:4].tolist(),block_mass=p.tolist(),factor=d,
       signed_lower_mHa=lo,peak=peak())
print(s)
Path('gram_24.json').write_text(json.dumps(s,indent=2))

