# SPDX-License-Identifier: Apache-2.0
"""Isolated CPU checkpoints. Continuous states are diagnostic only."""
from receipt92 import *
from orientation import planted_shift
def main(name):
    checkenv()
    x=Raw();x.dual();inp=load()[0];folder=HERE/'runs'/name
    rows=[]
    for f in sorted(folder.glob('wave*.npz'),key=lambda f:int(f.stem[4:])):
        z=np.load(f);th,w,e=z['theta'],z['w'],z['e']
        u=dm.reconstruct_u_vectors(th/np.pi,e)
        y=tensor(u,w,np.arange(len(u)).reshape(w.shape[:2]))
        o=x.offsets(y,w)[0];on=np.linalg.eigh(x.base-unpack(o.ravel()@y))[1].T
        v=dm.evaluate_dfthc_vectors(np.vstack([on,u]),w,o,x.S,x.beta,inp,energy_upper=ref.UPPER_ENERGY)
        row=dict(wave=int(f.stem[4:]),sha256=digest(f),official=v,evaluator='dfthc_math.evaluate_dfthc_vectors',process=cpu_info())
        print(name,row['wave'],v['error_2']*1000,flush=True)
        rows.append(row)
    savejson(folder/'diagnostic.json',rows)
if __name__=='__main__':main(sys.argv[1])

