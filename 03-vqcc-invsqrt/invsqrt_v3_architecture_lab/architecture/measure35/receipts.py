"""Audit hashes, exact expected costs and actual measured local scores."""
import json, hashlib, math, sys
from pathlib import Path
here=Path(__file__).resolve().parent
arch=here.parent
N=3133452
def sha(f):
    with open(f,'rb')as a:return hashlib.file_digest(a,'sha256').hexdigest()
def get(f):return json.loads(Path(f).read_bytes())
def review(full=True):
    runs={}
    for folder in ('out','fast','arithmetic','compact','rolling','fused','reuse'):
        d=here/folder
        table=folder in ('out','fast')
        b=d/('paired35.kmb' if table else 'invsqrt.kmb')
        c=get(d/'cost.json')
        key=c['kmb_sha256']if table else c['sha']
        if full or b.is_file():
            assert sha(b)==key
            with open(b,'rb')as f:
                head=f.read(40)
                assert int.from_bytes(head[20:24],'little')==c['qubits']
                assert int.from_bytes(head[32:40],'little')==c['num_ops'if table else'ops']
        if table:
            w=get(d/'wings_test_3133452.json')
            assert w['count']==N and w['angle_errors']==w['dirty']==0 and w['margin']==259568636
            assert not w['sample']
            count=c['expected_products']
            core=c['nonpair']
            pairs=c['pair_round_trip']
            if full:assert sha(here/'out/pair.ops')==c['pair_sha256']
            assert core['expected']+pairs==count
            assert c['verified_serialization']
            assert sum(get(d/'wings.json')['costs'].values())==core['expected']
        else:
            core=c
            count=c['expected']
            pairs=c['pair_cost_both']
            assert count==sum(c['stages'].values())
            assert pairs==2*sum(c['stages'][f'pair_{j}']for j in range(10))
        phase=33/4*(.56*math.log2(2**64*33/(math.pi*259568636))+5.3)+.25
        assert abs(phase-c['phase_cost'])<1e-8 and core['phases']['direct_t']==1 and core['phases']['arbitrary']==33
        assert abs(c['expected_score']-c['qubits']*(count+phase))<1e-5
        rec=get(d/('vqk_sample.json'if folder=='fast'else 'vqk_full.json'if table else'verify.json'))
        assert rec['circuit_sha256']==key
        assert rec['status']=='PASS' and rec['failed_shots']==0 and rec['num_qubits']==c['qubits']
        assert rec['verified_shots']==(16384 if folder=='fast'else N)
        assert rec['min_margin_units']==259568636 and rec['rotation_count']==33 and rec['t_count']==1
        assert abs(rec['score']/c['qubits']-rec['toffoli_count']-phase)<1e-6
        row=dict(hash=key,qubits=c['qubits'],pairs=pairs,products=count,other=count-pairs,phase_charge=phase,expected_score=c['expected_score'],
                 ops=rec['num_ops'],vqk=rec['score'],vqk_rows=rec['verified_shots'])
        if folder in ('fused','reuse'):
            boost=get(d/'google1.json')
            assert boost['circuit_sha256']==key and boost['status']=='PASS' and boost['verified_shots']==N
            assert abs(boost['toffoli_count']-count)<.01 and boost['num_qubits']==c['qubits']
            assert (d/'google1.sha').read_text().split()[0]=='ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a'
            row.update(google_one_shot=boost['score'],google_rows=boost['verified_shots'])
        if folder=='fast':
            audit=get(d/'bcheck.json')
            assert audit['passed']==N and audit['ops']==rec['num_ops'] and audit['min_margin']==259568636
            assert abs(audit['mean_products']-count)<.01
            row.update(local_gate_replay=audit['sampled_score'],budget_lt=58000/35-row['other']-phase)
        runs[folder]=row
    raw=[l.split()for l in (here/'out/pair.map').read_text().splitlines()if l.startswith('E ')]
    cost=[int(s[-2])for s in raw]
    assert len(cost)==10 and sum(cost)*2==runs['fast']['pairs']==runs['out']['pairs']
    forward=json.loads((here/'out/complete.log').read_text().strip().splitlines()[-1])
    assert forward['passed']==N and forward['step']==1 and forward['bad_inverse']==forward['bad_boundaries']==0
    assert forward['CCX_one_way']==sum(cost)
    for folder in ['out','fast']:
        assert 2*forward['ops_forward']+len((here/folder/'wings.kmx').read_text().splitlines())-23==runs[folder]['ops']
    baseline=get(arch/'chair/fusion_results.json')
    summary=dict(controls=dict(key13=baseline['means']['key13'],fusion36=baseline['means']['fusion']),runs=runs,
        lookup_CCX_forward=cost,final_two_share=sum(cost[-2:])/sum(cost),
        budget35=58000/35-1042-phase,minimum_reduction_factor_for_fused_pairs=runs['fused']['pairs']/runs['fast']['budget_lt'])
    print(json.dumps({k:[v['qubits'],v['pairs'],v['expected_score']]for k,v in runs.items()}))
    print(summary['final_two_share'],summary['budget35'],summary['minimum_reduction_factor_for_fused_pairs'])
    return summary
if __name__=='__main__':
    data=review('--portable' not in sys.argv)
    if '--portable' in sys.argv:assert data==get(here/'results.json')
    else:(here/'results.json').write_text(json.dumps(data,indent=2)+'\n')

