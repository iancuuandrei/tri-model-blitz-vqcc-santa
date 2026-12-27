# SPDX-License-Identifier: Apache-2.0
"""Re-emit matching local IR blocks with the same physical Q and conditional masks."""
import re, json,sys
import post as p
from post import K,ED,ROOT,digest,dump
from specialize import matches,bijection
M=ROOT/'jet'
def generate(path):
    assert path.is_relative_to(ROOT)
    k=K.read(str(path))
    meta=json.loads((M/'interfaces.json').read_text())
    raw=k.op_types.tobytes()
    found=[]
    macros={}
    for i,rec in meta.items():
        a,z=rec.keys()
        left,right=[K.read(str(M/(s+'.kmb'))) for s in (a,z)]
        assert left.num_qubits==right.num_qubits and left.num_bits==right.num_bits
        macros[i]=(left,right)
        code=left.op_types.tobytes()
        cand=list(matches(raw,code))
        print('opcodes',i,len(cand),flush=True)
        for start in cand:found.append((start,start+len(code),i))
    source=ED.Source(k)
    cases=[]
    for a,z,i in sorted(found):
        if a<source.pos:continue
        old,new=macros[i]
        m=bijection(old,source,a,z)
        if not m:continue
        q,b=m
        assert set(q)==set(range(old.num_qubits))
        assert set(b)==set(range(old.num_bits))
        def mapping(match):
            k,j=match.groups()
            return k+str((q if k=='q' else b)[int(j)])
        view=K.Decoder(new)
        text='; '.join(re.sub(r'([qb])(\d+)',mapping,view.text(j)) for j in range(len(new.op_types)))
        cases.append((a,z,i,text))
    print('bound',[(i,a,z) for a,z,i,_ in cases],flush=True)
    return cases

def apply(path,folder):
    cases=generate(path)
    assert sorted(int(c[2]) for c in cases)==list(range(-1,8))
    script='\n'.join(f'replace {a}:{z} => {body}' for a,z,i,body in cases)+'\n'
    dest=folder/'local/jet.kmb'
    dest.with_suffix('.qed').write_text(script)
    ED.edit_file(path,script,dest)
    before=json.loads(path.with_suffix('.resources.json').read_text())
    after=p.ledger(dest,folder)
    deltas={old['stage']:old['static_T']-new['static_T'] for old,new in zip(before['stages'],after,strict=True) if old['static_T']!=new['static_T']}
    assert deltas=={'terminal':42,'converter':312},deltas
    dump(folder/'jet.json',dict(input=before['sha256'],output=digest(dest),bindings=[(a,z,i) for a,z,i,_ in cases],savings=deltas))
    return dest
if __name__=='__main__':generate(ROOT/'fusion/full.kmb')

