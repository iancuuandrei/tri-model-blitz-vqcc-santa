# SPDX-License-Identifier: Apache-2.0
"""Eliminate costed feedback when the same sign can be paid by free
Clifford phases on crossing wires. A discovery sample only nominates a
rewrite. The independent all-branches proof is required for acceptance.
"""
from ledger_search import *
def patch(lines,row):
    b=row['m']; ops=defaultdict(list)
    assert row['sol'] and all(i>row['start'] for i,q in row['sol'])
    for i,qs in row['sol']:
        ops[i].append(' '.join([['NEG','Z','CZ'][len(qs)]]+['q%d'%q for q in qs]+['if','b%d'%b]))
    out=[]
    for j,s in enumerate(lines):
        out.extend(ops.get(j,[]))
        if s.endswith(' if b%d'%b):
            assert s.split()[0] in ('NEG','Z','CZ','CCZ')
            continue
        out.append(s)
    return out
def quick(lines):
    cmd=parse(lines)
    x=np.arange(1,26000,dtype=np.int64)
    x=np.r_[x,np.arange(30000,3133453,37)]
    one=(1<<len(x))-1
    w=[packed((x>>i)&1) for i in range(36)]
    sign=0
    for j,(op,q,b) in enumerate(cmd):
        if j>8210:break
        if b and b==[557]:
            if op=='HMR' or op=='Z':sign^=w[q[0]]
            elif op=='CZ':sign^=w[q[0]]&w[q[1]]
            elif op=='NEG':sign^=one
            else:raise ValueError((j,op))
        if b and op!='HMR':continue
        if op=='X':w[q[0]]^=one
        elif op=='CX':w[q[1]]^=w[q[0]]
        elif op=='SWAP':w[q[1]],w[q[0]]=w[q[0]],w[q[1]]
        elif op=='HMR':w[q[0]]=0
        elif op=='CCX':
            a,b0,c=q;w[c]^=w[a]&w[b0]
        elif op=='CSWAP':
            a,b0,c=q;v=w[a]&(w[b0]^w[c]);w[b0]^=v;w[c]^=v
    print('quick',len(x),sign.bit_count(),flush=True)
    return not sign
if __name__=='__main__':
    lines=BASE.read_text().splitlines()
    hit=next(h for h in json.loads((ROOT/'free_signs.json').read_text())if h['m']==557)
    new=patch(lines,hit)
    if quick(new):
        dest=ROOT/'crossed'
        dest.mkdir(exist_ok=True)
        assert not (dest/'invsqrt.kmb').exists()
        sys.path.insert(0,str(BASE.parent.parent))
        from binary import encode
        from audit_cost import count
        import hashlib
        code='\n'.join(new)+'\n'
        (dest/'invsqrt.kmx').write_bytes(code.encode())
        binary=encode(code);(dest/'invsqrt.kmb').write_bytes(binary)
        result=count(dest/'invsqrt.kmx')
        result.update(sha256=hashlib.sha256(binary).hexdigest(),expected_score=36*(result['expected']+238.884442596504))
        (dest/'ledger.json').write_text(json.dumps(result,indent=2))
        print(result['expected_score'])
