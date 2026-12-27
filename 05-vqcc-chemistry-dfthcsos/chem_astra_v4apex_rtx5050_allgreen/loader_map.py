# SPDX-License-Identifier: Apache-2.0
"""Exact table-level XOR reconstruction. This emits no circuit."""
from readback import np, HERE, digest
from resources import analyze
from pathlib import Path
import math,json,hashlib
def column(x):
    return int.from_bytes(np.packbits(x,bitorder="little").tobytes(),"little")
def decompose(words,j):
    n=len(words)
    s=(n-1).bit_length()
    addr=np.arange(n)
    inputs=[(1<<n)-1]+[column((addr>>i)&1) for i in range(s)]
    truth=[column((x>>k)&1) for x in words.T for k in range(7)]
    mappings=[]
    for offset in range(0,len(truth),j*7):
        block=truth[offset:offset+7*j]
        basis={}
        selected=[]
        outputs=[]
        def reduce(v,mask):
            while v:
                top=v.bit_length()-1
                if top not in basis: break
                x,coeff=basis[top]
                v^=x; mask^=coeff
            return v,mask
        for i,col in enumerate(inputs):
            v,mask=reduce(col,1<<i)
            assert v
            basis[v.bit_length()-1]=(v,mask)
        # Process higher angular bits first so low-bit relations are visible.
        order=sorted(range(len(block)),key=lambda i:(-(i%7 if i%7<6 else 4.5),i))
        for idx in order:
            v,mask=reduce(block[idx],0)
            if v:
                mask^=1<<(len(inputs)+len(selected))
                basis[v.bit_length()-1]=(v,mask)
                selected.append(idx)
        sources=inputs+[block[i] for i in selected]
        for i,col in enumerate(block):
            v,mask=reduce(col,0)
            assert not v
            reconstructed=0
            for k,src in enumerate(sources):
                if (mask>>k)&1: reconstructed^=src
            assert reconstructed==col
            if i in selected:
                assert mask==1<<(len(inputs)+selected.index(i))
            else:
                outputs.append(dict(output=i,flip=bool(mask&1),address=[k for k in range(s) if (mask>>(k+1))&1],
                    from_local_outputs=[src for k,src in enumerate(selected) if (mask>>(len(inputs)+k))&1]))
        mappings.append(dict(first_word=offset//7,logical_outputs=len(block),load_local_outputs=selected,
                       recover_by_xor=outputs))
    return dict(J=j,selection_bits=s,valid_rows=n,loaded_outputs=sum(len(v["load_local_outputs"]) for v in mappings),
                loaders=mappings)
def export(path):
    with np.load(path,allow_pickle=False) as z:
        q=z["angle_words"]
    stat=analyze(q)["summary"]
    item=dict(archive=path.name,sha256=digest(path),word_sha256=hashlib.sha256(q.tobytes()).hexdigest(),
        convention="All indices start at zero. Each loader starts at first_word, local position 7*t+b denotes bit b (LSB=0) of word first_word+t. Load the indicated local outputs first. For every other output XOR flip, the listed little-endian address bits and the listed loaded local outputs. The final loader omits padding, whose words remain zero. Verified on every valid address. No gate count, cleanup or circuit simulation is implied.",
        active_mod_affine=stat["active_bits_modulo_affine"],by_J={})
    for j in range(5,11):
        data=decompose(q,j)
        assert [len(v["load_local_outputs"]) for v in data["loaders"]]==stat["active_by_loader_modulo_affine"][str(j)]
        item["by_J"][str(j)]=data
    return item

def verify_rotations(path,info):
    assert digest(path)==info["archive_sha256"]
    with np.load(path,allow_pickle=False) as z:
        q=z["angle_words"]
        r,b,c=z["W"].shape
    order=np.array(info["source_row_at_each_address"])
    assert np.array_equal(np.sort(order),np.arange(len(q)))
    assert np.all(order[:76]<76)
    assert np.array_equal((order[76:]-76)//b,np.arange(r*b)//b)
    addr=np.arange(len(q))
    checks=0
    for v in info["relations"]:
        j=v["loader_index"]
        for t,mask in enumerate(v["address_masks"]):
            s=np.zeros(len(q),int)
            for i,arr in enumerate(v["word_bit_masks"]):
                for bit,a in enumerate(arr):
                    if (a>>t)&1:
                        s^=(q[:,info["J"]*j+i]>>bit)&1
            right=np.asarray([int(x&mask).bit_count()%2 for x in addr])
            assert np.array_equal(right,s)
            checks+=1
    assert checks==info["removed"]
    assert decompose(q,info["J"])["loaded_outputs"]==450-checks
    return checks
if __name__=="__main__":
    for p in sorted(HERE.glob("submission*.npz")):
        v=export(p)
        print(p.name,v["active_mod_affine"],v["by_J"]["10"]["loaded_outputs"])
        dest=p.with_suffix(".loaders.json")
        if dest.exists():
            assert json.loads(dest.read_text())==v
        else:
            dest.write_text(json.dumps(v,indent=2)+"\n")
    for p in (HERE/"runs").glob("*/endgame*/columns.json"):
        info=json.loads(p.read_text())
        archive=next(a for a in HERE.glob("submission*.npz") if digest(a)==info["archive_sha256"])
        print(archive.name,"parities",verify_rotations(archive,info))
