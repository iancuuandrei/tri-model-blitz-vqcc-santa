# SPDX-License-Identifier: Apache-2.0
"""Only historical logs and summaries supply reference scores. No historical submission is loaded."""
from working_set import limit_rss
limit_rss(1038)
import hashlib,json
from pathlib import Path
D=Path(__file__).parent
C=D.parent/'chem_v4_council/council_03'
P83=D.parent/'chem_astra_v7apex_rtx5050_allgreen/runs/D'
P89=D.parent/'chem_astra89_certify_v7apex_267m_allgreen/verify_logs'
hashes={}
def read(path):
    b=path.read_bytes()
    hashes[str(path)]=hashlib.sha256(b).hexdigest()
    return b.decode('utf-8-sig')
def data(path):return json.loads(read(path))
cert=[]
for f in ['verify_default.json','verify_allgreen89-A.json','verify_allgreen89-B.json']:
    a=data(P89/f)
    assert a['status']=='PASS' and a['score']==267477822.73494348
    cert.append({k:a[k] for k in ('status','score','lambda_eff','num_qubits','toffoli_count','num_circuits','brot','batch_size','verified_shots','submission_sha256','metrics')})
assert all(a['submission_sha256']==cert[0]['submission_sha256'] for a in cert)
ledger=[{k:v[k] for k in ('wave','locked','steps','fit_mHa')} for v in map(json.loads,read(P83/'lockR/events.jsonl').splitlines()) if v.get('phase')=='SHL320' and v.get('locked') in (332,1072,3462,11182,25008,104775)]
assert len(ledger)==6
rounds=data(P83/'lockR/report.json')['passes']
focused=data(P83/'focusR/report.json')['passes']
final=data(P83/'endgame/report.json')['best']['official']
assert abs(final['error_2']*1000-18.773781)<1e-6
mapping=data(C/'c3_quant_physics_fable/receipt.json')['F']['check_placement_map_refined_tree']
read(C/'c3_quant_physics_fable/REPORT.md');read(C/'c3_compiler_gap_astra/REPORT.md')
out=dict(input_logs=hashes,reference89=dict(status='CERTIFIED',origin='external incumbent logs',records=cert,pass_ccx=3817),
        reference83=dict(status='VERIFIED',origin='historical CPU and trainer logs',lock_ledger=ledger,rounds=rounds,focused=focused,endgame=final),
        council=dict(predicted_e_c_mHa=[11.41,11.65,11.99],goal_124k=12.,goal_fit_11182=17.6,predicted_e2=[16.6,17.8],
        predicted_reduction_mHa2=[20,47],price_share_by_depth=mapping['price_share_by_depth'],edge_prices=mapping['per_edge_price_share']))
(D/'references96.json').write_text(json.dumps(out,indent=2)+'\n')
print('reference checks',rounds,final['error_2'],len(cert))

