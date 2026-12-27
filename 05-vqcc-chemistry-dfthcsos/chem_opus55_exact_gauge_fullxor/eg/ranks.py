import numpy as np, sys
sys.path.insert(0,'eg')
from gf2 import rank_of
def mixed_cols(delta):
    # delta: (1219,5) ints -> list of 35 python ints, mixed part over 76 full banks x 15 low cells
    x = delta[:1216].reshape(76,16,5)
    x = x ^ x[:, :1] ^ x[:1] ^ x[:1, :1]
    x = x[1:, 1:].reshape(-1, 5)   # 75*15 rows
    cols = []
    for j in range(5):
        for t in range(7):
            b = ((x[:, j] >> t) & 1).astype(np.uint8)
            cols.append(int.from_bytes(np.packbits(b, bitorder='little').tobytes(), 'little'))
    return cols
def ranks(W):
    out=[]
    for k in range(15):
        d = W[:,5*k:5*k+5] ^ (W[:,5*k-5:5*k] if k else 0)
        out.append(rank_of(mixed_cols(d)))
    return out
if __name__=='__main__':
    d=np.load('../chem_astra_fullxor_sub3200/guarded.npz'); W=d['angle_words']
    b=np.load('../chem_astra_fullxor_sub3200/best/submission.npz')['angle_words']
    r=ranks(W); print('guarded', r, sum(r))
    r=ranks(b); print('best', r, sum(r))
    # per-output detail for loader 2
    for k in [0,2]:
        dd = W[:,5*k:5*k+5] ^ (W[:,5*k-5:5*k] if k else 0)
        cols = mixed_cols(dd)
        print(k, ['%d'%(bin(c).count('1')) for c in cols])
