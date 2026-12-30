# SPDX-License-Identifier: Apache-2.0
"""Construct exact mixed-output factorizations for both address splits."""
from common import *
def split_table(words,m):
    batches=words.reshape(-1,15,5).astype(np.int64)
    packed=batches@(1<<np.arange(0,35,7,dtype=np.int64))
    ix=np.arange(len(words))
    state=np.zeros(len(words),np.int64)
    out=[]
    for j in range(15):
        delta=packed[:,j]^state
        low=delta[:m]^delta[0]
        high=delta[::m]
        mixed=delta^low[ix%m]^high[ix//m]
        basis={};piv=[];masks=[];relations=[]
        for k in range(35):
            col=(mixed>>k)&1
            vec=int.from_bytes(np.packbits(col.astype('u1'),bitorder='little').tobytes(),'little')
            mask=0
            while vec:
                i=vec.bit_length()-1
                if i not in basis:
                    bit=1<<len(piv)
                    basis[i]=(vec,mask^bit)
                    piv.append(k)
                    mask=bit
                    break
                x,q=basis[i]
                vec^=x
                mask^=q
            if not vec:
                relation=(1<<k)^sum(1<<piv[t] for t in range(len(piv)) if (mask>>t)&1)
                relations.append(relation)
            masks.append(mask)
        fan=[sum(((masks[k]>>t)&1)<<k for k in range(35)) for t in range(len(piv))]
        reconstructed=high[ix//m]^low[ix%m]
        for k,F in zip(piv,fan,strict=True):reconstructed^=((mixed>>k)&1)*F
        assert np.array_equal(reconstructed,delta)
        assert len(relations)+len(fan)==35
        state^=reconstructed
        assert np.array_equal(state,packed[:,j])
        out.append(dict(batch=j,rank=len(piv),pivots=piv,fanouts=fan,relations=relations,
            low=low.tolist(),high=high.tolist(),mixed_sha256=hashlib.sha256(mixed.astype('<u8').tobytes()).hexdigest()))
    return out
def main():
    exports={}
    raw=json.loads(Path('raw_replay.json').read_text())
    known={d['sha256']:d for d in raw['checks']}
    for f in sorted(Path('exports').glob('*.npz')):
        digest=sha(f)
        row=known[digest]
        assert row['strict_pass']
        with np.load(f) as z:words=z['angle_words']
        splits={}
        for m in (8,16):
            k=f'M{m}'
            splits[k]=split_table(words,m)
            assert [v['rank'] for v in splits[k]]==row['ranks'][k]
        exports[f.name]=dict(sha256=digest,addresses=len(words),**splits)
    save('loader_handoff.json',dict(schema_version=1,
        packing='Lane i occupies bits 7*i through 7*i+6, least significant bit first. B0 starts at zero.',
        equation='delta[a] = batch[a] XOR previous[a]. mixed[a] = delta[a] XOR high[a//M] XOR low[a%M].',
        reconstruction='delta[a] = high[a//M] XOR low[a%M] XOR all fanouts[t] whose mixed[a] bit pivots[t] is set.',
        constraints='Each 35-bit relations mask has even parity against every legal mixed row. No out-of-domain row is assumed.',
        digest_format='mixed_sha256 uses contiguous little-endian uint64 elements in legal address order.',
        verified='All 15 batches and all legal addresses reconstructed for each split. No circuit compiler or verifier run is implied.',
        exports=exports))
if __name__=='__main__':main()
