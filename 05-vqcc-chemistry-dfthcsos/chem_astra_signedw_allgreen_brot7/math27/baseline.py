# SPDX-License-Identifier: Apache-2.0
"""Record the true gap-preserving, still continuous fit and the 7-bit controls."""
from refine import *
def stage1():
    f=np.load('reference.npz')
    M=f['v'];G=float(f['g0']);A=f['a'];den=pack(np.load('density.npy'))
    out={}
    for tag in ('long45','long48'):
        z=np.load(tag+'.npz');U=z['V'];W=z['W']
        Y=makeY(U,W)
        records=[]
        for tilt in (0.,.04,.18):
            o=tilted_offset(A,Y,den,tilt) if tilt else -Y@den
            R,O,H=correct(W,o,A,Y,G)
            row=metrics(H,G,R,O,np.linalg.eigh(H)[1].T,np.linalg.norm(makeY(U,R).T@makeY(U,R)-M))
            row.update(positive_price=tilt)
            records.append(row)
        out[tag]=dict(shape=W.shape,before_gap_correction=float(z['err2']),after=records)
        print(tag,out[tag],flush=True)
        Path('continuous.json').write_text(json.dumps(out,indent=2)+'\n')
if __name__=='__main__':
    stage1()
    for name in ('full45','full48'):
        process(name,price=.09)
