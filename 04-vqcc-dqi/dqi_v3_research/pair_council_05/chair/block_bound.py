# SPDX-License-Identifier: Apache-2.0
"""Rank witnesses for direct updates by disjoint blocks. Includes the original and weighted numerators."""
import json,hashlib
from pathlib import Path
from functools import lru_cache
base=Path(__file__).resolve().parents[1]
def rank(lo,hi):
    table={}
    for i in range(lo,hi+1):
        v=i
        while v:
            lead=v.bit_length()
            if lead in table:v^=table[lead]
            else:table[lead]=v;break
    return len(table)
def profile(width):
    p=[0]
    for j in range(1,4096):
        p.append(min(p[i-1]+rank(i,j) for i in range(max(1,j-width+1),j+1)))
    return p
def verify():
    rd=lambda f:json.loads(f.read_text(encoding="utf-8-sig"))["VERIFIED"]
    total=rd(base/'RESULTS.json')["layouts"]["numerator"]["ab"]["known_T"]
    q5=rd(base/'receipts'/'quintic.json')['layouts']['AB']
    cap=290e9/1.1912604648115832/876**2
    assert total==166618 and q5['net_added_T']==q5['total_T']-1278-1363==19792
    selected=range(9,36,2)
    proofs={}
    for width in range(1,10):
        p=profile(width)
        row={r:p[4096-r]+p[4097-r]-26 for r in selected}
        proofs[width]=dict(both=2*sum(row.values()),one_direction=row,
            profile_sha256=hashlib.sha256(b''.join(int(y).to_bytes(2,'little') for y in p)).hexdigest())
    # Arbitrary disjoint public blocks, not necessarily intervals.
    assert all(5*n.bit_length()>=3*n for n in range(1,6))
    any5=2*sum((3*(8193-2*r)+4)//5-26 for r in selected)
    assert any5==136186
    assert proofs[1]['both']==227444
    assert proofs[6]['both']==151376 and proofs[7]['both']==141818
    assert proofs[6]['both']>cap-total>proofs[7]['both']
    assert any5>cap-total-q5['net_added_T']
    result=dict(VERIFIED=dict(scope="Lower bounds for 28 direct AB target updates only. Assumes fixed disjoint blocks and no nonlinear side input. Intervals use exact rank DP.",
        consecutive=proofs,arbitrary_blocks_up_to_five=any5),
        PROJECTED=dict(cap_at_876=cap,remaining_with_N_AB=cap-total,remaining_with_N_AB_and_Neon5=cap-total-q5['net_added_T'],
            excess_before_H_and_F7_F5=proofs[6]['both']+total-cap,excess_before_H_and_F7_with_Neon5=any5+total+q5['net_added_T']-cap))
    (base/'receipts'/'block_bound.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    print("VERIFIED",any5,{w:v['both'] for w,v in proofs.items()})
if __name__=="__main__":verify()
