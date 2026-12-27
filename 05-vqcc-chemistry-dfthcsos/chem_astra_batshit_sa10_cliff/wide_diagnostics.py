# SPDX-License-Identifier: Apache-2.0
"""Direct quantized wide-basis ablations with fitted offsets."""
from solve_sos import *
from metrics import save_table
def analyze(paths):
    f=np.load('reference.npz');h=f['a'];g=float(f['g0']);G=f['v']
    for path in paths:
        z=np.load(path+'.npz');w=z['w'].astype(float);u=z['u'].astype(float)
        u/=np.linalg.norm(u,axis=-1,keepdims=True)
        for bits in (12,11,10,8,7):
            words=signed(u,bits).reshape(-1,n-1)
            uq=decode(words*(np.pi/2**(bits-1)),tree()).reshape(*w.shape[:2],n)
            X=buildX(uq,w)
            e=np.linalg.norm(X.T@X-G)
            print(path,bits,'e2',e,flush=True)
            if bits==12 or e<.02005 or bits in (7,8):
                if bits==12:
                    init=-1.43*w.sum(axis=1).ravel()
                    o=solve(X,h,g,init,maxiter=96)
                else:
                    # Restore the gap using the same continuous offset reference.
                    o=solve(X,h,g,o,maxiter=28)
                off=select(X,h,g,w,o,3.914932)
                _,q=np.linalg.eigh(h-unpack(off@X))
                table=np.vstack([signed(q.T,bits),words])
                Z=dict(ref.load_fixed_shifts());Z.update(U=uq,W=w,H2_I=off.reshape(w.shape[0],w.shape[2])+w.sum(1),tree_edges=tree(),angle_words=table)
                nm=path+'_direct'+str(bits)
                np.savez(nm+'.npz',**Z)
                data=cost(h,X,w,off.reshape(w.shape[0],w.shape[2]),g,decode(table[:n]*(np.pi/2**(bits-1)),tree()))
                data.update(error_2=e,bits=bits,shape=list(w.shape))
                print(nm,data,flush=True);write(nm+'.json',data)
if __name__=='__main__':analyze(sys.argv[1:])

