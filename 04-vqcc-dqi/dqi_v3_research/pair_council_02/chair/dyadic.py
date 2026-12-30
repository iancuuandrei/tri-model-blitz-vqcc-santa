# SPDX-License-Identifier: Apache-2.0
"""A dyadic rank policy through r=4 rejoins the same E3 boundary by static addressing.
The unimplemented E4..E35 and inverses still use the table, as in chain.py."""
from collections import Counter
import json,sys,time,math,psutil
from tree import fixture,check_physical
from fused import Fused
from pack16 import Online16,markers16
from check import root,old

def permutation():
    left=list(range(35))
    order=[]
    for r in range(35,0,-1):
        D=1<<(r.bit_length()-1)
        if r>=4:
            assert all(math.comb(b,D-1)%2==int(b==D-1) for b in range(r))
            j=r-D
        else:j=0
        order.append(left.pop(j))
    assert order==list(range(3,-1,-1))+list(range(19,3,-1))+list(range(27,19,-1))+list(range(31,27,-1))+[32,33,34]
    # All support sizes. A selected zero when k<D corresponds to a real empty slot.
    for k in range(36):
        live=list(range(1,k+1))
        padded=[0]*(35-k)+live
        for i,j in enumerate(order):
            r=35-i;D=1<<(r.bit_length()-1)
            want=(0 if len(live)<D else live[-D]) if r>=4 else (live[0] if len(live)==r else 0)
            assert padded[j]==want
            if want:live.remove(want)
            assert len(live)<r
        assert not live
    return order
def run(quick=False):
    begin=time.monotonic()
    order=permutation()
    at=[order.index(j) for j in range(35)]
    known=json.loads((root/'receipts'/'fusion_group16.json').read_text(encoding="utf-8"))['VERIFIED']
    n,X,G,S,top,sha=fixture(quick,order)
    if not quick:assert sha==known['pair_sha256']
    check_physical()
    print("VERIFIED padded ranks and cohort",n,flush=True)
    F=Fused(n,"dyadic");B=Fused(n,"dyadic")
    R=[w[:] for w in S]
    c=Online16(n)
    intervals={20:(0,20),28:(20,28),32:(28,32)}
    def word_index(j):return 2*(34-at[j])
    def push(i):
        start,end=intervals[i]
        assert set(order[:i])==set(range(i))
        for j in range(start,end):c.push(R[word_index(j)])
        assert c.live==855-3*i and c.live==sum(map(len,R))+len(c.marker)
    def pop(i):
        start,end=intervals[i]
        for j in reversed(range(start,end)):c.pop(R[word_index(j)])
        assert c.live==sum(map(len,R))+len(c.marker)
    for i in range(32):
        if i in intervals:push(i)
        j=2*(34-i)
        assert R[j:j+2]==top[j:j+2]
        R[j:j+2]=[X[i][:],G[i][:]] # Explicit placeholder for E_r
        F.run(R,R[j],R[j+1],35-i)
    push(32)
    assert c.live==759
    expected=[X[t] for t in at]
    partial=[0]*47;ones=(1<<n)-1
    for j in range(32):
        assert R[word_index(j)]==expected[j][:8] and R[word_index(j)+1]==G[at[j]]
        for k in range(16):
            val=ones
            for b in range(4):val&=expected[j][8+b] if k>>b&1 else ones^expected[j][8+b]
            assert not partial[j+k]&val
            partial[j+k]^=val
    assert partial==c.marker
    # Compare all six active moments independently to the sum over the remaining three
    # slots. These nodes are precisely the last three canonical slots of the same input.
    from tree import maps
    for j in range(6):
        w=[0]*12
        for i in (32,33,34):
            v=G[i][:]
            for _ in range(j):
                z=[0]*12
                for bit,pairs in enumerate(maps(0)[1]):
                    for a,b in pairs:z[bit]^=X[i][a]&v[b]
                v=z
            for t in range(12):w[t]^=v[t]
        assert R[j]==w
    intro=dict(c.ops);c.ops.clear()
    pop(32)
    for i in reversed(range(32)):
        j=2*(34-i)
        B.run(R,R[j],R[j+1],35-i)
        assert R[j:j+2]==[X[i],G[i]]
        R[j:j+2]=[w[:] for w in top[j:j+2]]
        if i in intervals:pop(i)
    assert c.live==840 and not c.marker and c.peak==867 and R==S
    assert intro==dict(c.ops) and F.ops==B.ops and F.log==list(reversed(B.log))
    assert F.peak==B.peak==876
    suffix=sum(s['ops']['CCX'] for s in json.loads((root/'receipts'/'fusion_group16.json').read_text(encoding="utf-8"))['fusion']['levels'] if s['r']<4)
    assert F.ops['CCX']+suffix==40956
    combined=known['proven_components_T']+2*(F.ops['CCX']+suffix-known['cost_by_stage']['prefix_updates'])
    assert combined==113989
    v=dict(scope="Alternative order for E35..E4. No gate cost assigned to those selectors or their inverses. Exact rejoin to canonical six-word E3 plus packed prefix.",
        sorted_index_order=order,all_weight_patterns=36,weighted_n=0 if quick else 102400,shared_directed=0 if quick else 40,
        first_packed_count=20,milestones=[20,28,32],prefix_state_Q_at_E3=759,
        known_Q=max(c.peak,F.peak),per_direction_prefix_ops=dict(F.ops),per_direction_pack_first_32=intro,
        rejoin_mismatches=0,value_reset_errors=0,local_unpaid_HMR=0,conditional_components_T=combined,
        more_T_than_canonical=combined-known['proven_components_T'],peak_RSS_bytes=psutil.Process().memory_info().peak_wset,seconds=round(time.monotonic()-begin,3))
    print("VERIFIED",v)
    if not quick:(root/'receipts'/'dyadic.json').write_text(json.dumps({"VERIFIED":v,"PROJECTED":{"selector_T":None,"total_score":None,"build":False}},indent=2)+'\n',encoding="utf-8")
if __name__=="__main__":run('--quick' in sys.argv)
