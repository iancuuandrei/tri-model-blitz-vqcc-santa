"""Verify the frozen implementation receipts, exact primitive costs, and certificate."""
from pathlib import Path
import math,sys,hashlib,json,struct
root=Path(__file__).resolve().parent
sys.path.insert(0,str(root.parent/'chair/fusion36'))
from binary import encode
from audit_cost import count
def read(p):return json.loads(Path(p).read_bytes())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def one(key):
    p=root/key
    spec=read(p/'cost.json')
    v,g=read(p/'vqk.log'),read(p/'google1.json')
    raw=(p/'invsqrt.kmb').read_bytes()
    rt=read(root/'roundtrip.json')[key]
    assert encode((p/'invsqrt.kmx').read_text())==raw
    assert count(p/'invsqrt.kmx')==spec['audit']
    digest=sha(p/'invsqrt.kmb')
    q=struct.unpack_from('<I',raw,20)[0]
    assert spec['sha256']==rt['sha256']==digest and q==spec['q']==spec['peak']
    for head in [v,g]:
        assert head['status']=='PASS' and head['circuit_sha256']==digest
        assert head['num_qubits']==q and head['verified_shots']==3133452
        assert head['num_ops']==rt['ops']==spec['operations']
        assert head['rotation_count']==33 and head['t_count']==1
        assert abs(head['score']-head['toffoli_equivalent']*q)<1e-6
    m=v['min_margin_units']
    assert m==spec['margin']==read(root/'numeric.json')['min_slack']==25992321
    price=33/4*(.56*math.log2(2**64*33/(math.pi*m))+5.3)+.25
    A=spec['audit']['expected']
    assert abs(price-spec['phase'])<1e-9 and abs((A+price)*q-spec['expected_score'])<1e-7
    assert sum(a+b for _,_,_,a,b in spec['stages'])==A
    assert spec['outside']==987 and spec['nonlinear_division']==A-987
    return dict(width=q,prefix_and_tail=A-987,other=987,charge=price,products=A,expected=(A+price)*q,
                google_one_shot_per_x=g['score'],vqk_one_shot_per_x=v['score'],sha256=digest)
if __name__=='__main__':
    data=[one(n)for n in ('lean','combined43')]
    cert=read(root/'certificate.json')
    assert abs(58000/36-987-data[0]['charge']-cert['strict_limit'])<1e-7
    for name in ['raw','plus_frozen_slope','plus_pre_cube','split','mixed']:
        case=cert[name]
        assert case['lower']==2*case['union_rank']-cert['pre']-cert['end']
    for name in ['codes.json','codes_with_slope.json']:
        for row in read(root/name):
            assert row['extra']==sum(q[-1] for q in row['witness'])
            assert row['both']==2*row['with_codes']-cert['pre']-cert['end']
    assert read(root/'column_domain.json')=={'inputs':3133452,'widths':[1,3,6],'D_mismatches':0}
    assert read(root/'adaptive_domain.json')=={'inputs':3133452,'widths':[3,4,5,6],'mismatches':0}
    rev=read(root/'return_domain.json')
    assert rev['inputs']==3133452 and rev['states_checked_per_x']==19
    assert rev['handoffs_checked_per_x']==15
    assert all(rev[key]==0 for key in ('quotient_errors','restoration_errors','state_disagreements','carry_disagreements'))
    alt=read(root/'recovery.json')
    extra=read(root/'operand_bound.json')
    assert alt['inputs']==3133452 and alt['final_residual_disagreements']==0
    assert alt['raw_rank']==extra['raw_rank']==216
    assert alt['reverse_with_seven_features_lower']==extra['with_features']==378
    assert extra['with_explicit_operands']==401 and alt['serial_lower']==413
    report=dict(circuits=data,strict_budget_36=cert['strict_limit'],verifier_sha256='ddef520dec6b68d1cf0a6f328ddd36d79eb84570b9192cf3f7acaf073f06733a')
    (root/'results.json').write_text(json.dumps(report,indent=2)+'\n')
    print('KMB, pricing, validator receipts and numeric checkpoints match.')

