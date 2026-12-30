# SPDX-License-Identifier: Apache-2.0
"""Consolidate verified circuit receipts, check implementation and schedule identities."""
from guard import *
import kmb77
def read(p):return json.loads(Path(p).read_text(encoding='utf8'))
def consolidate():
    baseline=read('baseline.json')
    assert np.array_equal(np.load('angles.npy',allow_pickle=False),words())
    assert baseline['zip_sha256']==sha(zpath.read_bytes())
    receipts=[]
    for f in sorted(Path('artifacts').glob('*.kmb')):
        b=f.read_bytes();r=read(f.with_suffix('.json'))
        assert r['sha256']==sha(b) and r['name']==f.stem
        assert r['shots_per_address']==64 and r['shots_each_direction']==64*r['A']
        assert r['official_cost_both']==2*(r['official_prefix_ccx']+r['ccx']) and r['official_prefix_ccx']==278
        assert all(t==0 for t in r['errors'].values()) and r['z_pow']==0 and r['nq']<=128
        assert len(r['native_faults'])==r['native_faults_rejected']==13
        assert len(r['deletions'])==r['symbolic_deletions_rejected']==12
        nq,nb,ops=kmb77.decode_kmb(b,11,7,5)
        assert kmb77.encode_kmb(ops)==b and r['ccx']==sum(t[0]=='CCX' for t in ops)
        x,y=endpoints(1,r['A'])
        for a,z in [(x,y),(y,x)]:kmb77.simulate_symbolic_bitsliced(ops,nq,nb,len(a),11,7,5,a,z)
        try:
            kmb77.simulate_symbolic_bitsliced(ops,nq,nb,r['A'],11,7,5,np.zeros_like(x),x^y)
            r['standalone_zero_XOR_test']='pass'
        except AssertionError as e:r['standalone_zero_XOR_test']=str(e)
        r['receipt']=f.with_suffix('.json').as_posix()
        r['circuit']=f.as_posix()
        receipts.append(r)
        print(f.stem,r['ccx'],r['nq'],r['standalone_zero_XOR_test'],flush=True)
    assert len(receipts)==len(list(Path('artifacts').glob('*.json')))==14
    assert min(r['ccx'] for r in receipts if r['A']==1473)==270
    assert min(r['ccx'] for r in receipts if r['A']==1408)==262
    assert not Path('best.zip').exists()
    audit=read('audit.json');cuts=read('cuts.json');dist=read('distance.json')
    proofs={}
    for A in ['1473','1408']:
        four=dist['four'][A];m=audit[A]['data']['1']['grouped']
        assert four['ruled_out']==four['four_masks']==1365
        r3=min(map(int,m['rank_over_coordinate_subsets']['3']))
        costs=[0,r3-60,(r3-30+1)//2,(r3+1)//2,four['threshold']+2]
        dp=[0]
        for j in range(1,16):dp.append(min(dp[j-i]+costs[i] for i in range(1,min(4,j)+1)))
        proofs[A]=dict(minimum_writes_by_group_size=costs,partition_dp=dp,all_disjoint_ANF_groups_le4_floor=dp[-1]+m['high_decode']+m['low_decode'])
        assert sum(sum(x['rank_histogram'].values()) for x in cuts[A]['shears'].values())==13440
    print(proofs,flush=True)
    p=prev/'legacy134'
    hashes={str(f.relative_to(prev)):sha(f.read_bytes()) for f in [*(p/n for n in ('leader.dll','planes89.dll','leader.py','council96.py','columns93.py','gates77.py','follower93.py','cache89.py')),src/'build.py',src/'kmb77.py']}
    mem=[json.loads(line) for line in Path('rss.jsonl').read_text().splitlines()]
    result=dict(status='REVISE',verdicts={'local_Karatsuba':'KILL within 78 paired writes on B1','trilinear':'KILL per-output and unshared 236 CP. REVISE arbitrary shared','four_seven':'KILL disjoint ANF groups <=4. REVISE unrestricted','nonseparable':'REVISE. Tie on cubic shear. Shallow address pools excluded'},scope='A=1408 uses a prefix of #148. Endpoint/gauge semantics for general car5 circuits. No new chemistry qualification.',source=str(zpath),replay=read('replay.json'),baseline=baseline,receipts=receipts,rank_audit=audit,multi_partition=cuts,local_codes=dist,generalized_support=read('weights.json'),proofs=proofs,external_apache_source_hashes=hashes,peak_RSS_bytes=max([peak()]+[r['peak_RSS_bytes'] for r in mem]),requested_hard_cap=cap,per_worker_log='rss.jsonl',new_release=False)
    result['prototype_summary']=dict(count=len(receipts),native_faults=sum(r['native_faults_rejected'] for r in receipts),symbolic_deletions=sum(r['symbolic_deletions_rejected'] for r in receipts),B1_executions_per_direction=sum(r['shots_each_direction'] for r in receipts))
    save('results.json',result)
    print(result['prototype_summary'])
if __name__=='__main__':consolidate()
