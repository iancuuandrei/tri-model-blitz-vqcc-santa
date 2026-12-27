# SPDX-License-Identifier: Apache-2.0
"""Check all C-4 variants against the numerical table. For each adjacent
delta, reuse the guard constraints and reject any live-word change."""
from tensor import *
from chem import decode,step
def evaluate(path):
    v={128:ALL,**dict(enumerate(ADDR)),**{i:0 for i in range(11,46)}}
    def val(a):return reduce(xor,(v[128 if w=='~' else int(w)] for w in a),0)
    for line in path.read_text().splitlines():
        p=line.split()
        if not p:continue
        if p[0]=='s':
            g=p.index('*');b=p.index('>') if '>' in p else len(p)
            t=val(p[3:g])&val(p[g+1:b])
            for i in [int(p[1]),*map(int,p[b+1:])]:v[i]=v.get(i,0)^t
        if p[0]=='l':v[int(p[1])]^=val(p[p.index('=')+1:])^(ALL if '~' in p else 0)
        if p[0]=='c':
            for i in p[3:]:v[int(i)]^=v[int(p[1])]
    table=np.zeros((A,5),np.int64)
    for i in range(35):
        for j in bits(v[i+11]):table[j,i//7]|=1<<(i%7)
    return table
def build():
    z=dict(np.load('inherited/guarded.npz'))
    orig=z['angle_words'].copy();w=z['angle_words']
    dm=deadmask(orig,z['tree_edges'])
    src=Path('c4seed')
    out=Path('own');out.mkdir(exist_ok=True)
    metadata=[]
    for k in CODED:
        candidates=[]
        for p in [src/f'angle_k_{k}.plan']+(sorted(src.glob('_k10_223_s*.plan')) if k==10 else []):
            value=evaluate(p)^w[:,k*5-5:k*5]
            ch=value!=orig[:,k*5:k*5+5]
            assert np.all(~ch|dm[:,k*5:k*5+5]),str(p)
            diff=value^orig[:,k*5:k*5+5]
            assert np.all((diff>>6)==((diff>>5)&1))
            candidates.append((sum(x.startswith('s ') for x in p.read_text().splitlines()),p,value,int(ch.sum())))
        ccx,p,value,delta=min(candidates)
        w[:,k*5:k*5+5]=value
        (out/f'angle_k_{k}.plan').write_bytes(p.read_bytes())
        metadata.append(dict(k=k,ccx=ccx,source=p.name,dead_changes=delta))
    print(metadata)
    u=decode(w*step,z['tree_edges']);ref=decode(orig*step,z['tree_edges'])
    diff=float(np.max(abs(u-ref)));assert diff<1e-13
    np.savez(out/'factor.npz',**z)
    record=dict(ccx=sum(t['ccx'] for t in metadata),metadata=metadata,dead=int(np.count_nonzero(w!=orig)),max_delta=diff)
    (out/'results.json').write_text(json.dumps(record,indent=2)+'\n')
    print(record['ccx'],record['dead'],diff)
if __name__=='__main__':build()
