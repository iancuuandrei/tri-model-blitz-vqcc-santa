# Modified #123 for both address counts and quartet checks.
# SPDX-License-Identifier: Apache-2.0
"""Independent row-wise check of the JSON delivered to the circuit builder."""
from common import *
def eliminate(rows):
    basis={}
    for x in rows:
        while x:
            k=(x&-x)
            if k not in basis:
                basis[k]=x
                break
            x^=basis[k]
    return len(basis)
def main():
    report=json.loads(Path('results.json').read_text())
    obj=json.loads(Path('loader_handoff.json').read_text())
    total=parity=0
    proofs={}
    for name,item in obj['exports'].items():
        file=Path('exports')/name
        source=report['exports'][file.stem]
        assert item['sha256']==sha(file)==source['sha256']
        with np.load(file,allow_pickle=False) as z:
            words=z['angle_words'].tolist()
            assert set(z.files)==set(('tree_edges','angle_words','brot','U','W','H1_I','H2_I','Hsym_lower'))
            assert int(z['brot'])==7
        assert len(words)==item['addresses'] in (1501,1219)
        assert all(((x>>6)^((x>>5)&1))==0 for row in words for x in row)
        for j in range(15):
            info=item['omissions'][j]
            expected=[]
            for base in range(0,len(words),16):
                rows=words[base:base+16]
                for i in [0,2,4]:
                    if i+9<len(rows):
                        for b in range(5*j,5*j+5):
                            xor=0
                            for a in (i,i+1,i+8,i+9):
                                xor^=rows[a][b]^(rows[a][b-5] if j else 0)
                            expected.append(xor)
            assert info['L12']==(not any(expected))
        for M in (16,8):
            decoded=[0]*len(words)
            for batch,entry in enumerate(item['M'+str(M)]):
                assert batch==entry['batch']
                piv,fan,rel=entry['pivots'],entry['fanouts'],entry['relations']
                assert len(rel)+len(fan)==35
                assert eliminate(rel)==len(rel) and eliminate(fan)==len(fan)
                assert all(not ((f&k).bit_count()%2) for f in fan for k in rel)
                mat=[]
                for a,row in enumerate(words):
                    z=0
                    for y in row[batch*5:batch*5+5][::-1]:z=(z<<7)+y
                    unmix=entry['high'][a//M]^entry['low'][a%M]
                    mixed=z^decoded[a]^unmix
                    mat.append(mixed)
                    assert all((mixed&k).bit_count()%2==0 for k in rel)
                    parity+=len(rel)
                    candidate=decoded[a]^unmix
                    for p,f in zip(piv,fan,strict=True):
                        if (mixed>>p)&1:candidate^=f
                    assert candidate==z
                    decoded[a]=candidate
                    total+=1
                assert eliminate(mat)==entry['rank']==len(fan)==source['ranks']['M'+str(M)][batch]
                assert hashlib.sha256(b''.join(v.to_bytes(8,'little') for v in mat)).hexdigest()==entry['mixed_sha256']
        proofs[name]=item['sha256']
    info=dict(verified=proofs,split_batch_address_checks=total,parity_checks=parity,independent_row_elimination=True,
             artifact_sha256=sha('loader_handoff.json'),peak_bytes=peak(),code=sha(__file__))
    save('handoff_check.json',info)
    print(info)
if __name__=='__main__':main()

