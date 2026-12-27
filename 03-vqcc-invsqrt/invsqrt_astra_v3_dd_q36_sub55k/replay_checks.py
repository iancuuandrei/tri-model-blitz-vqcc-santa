from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
child=root/'search_replay'
def digest(p):return hashlib.sha256(p.read_bytes()).hexdigest()
original=root/'rebuild_trial_04'
checks={}
for name in ['legal_p.bin','refit_32.json','choice_5_6_6_0_2_mid_0_32.json','split_g2_h6_r32_m1.json','generate_inputs.py']:
    checks[name]=digest(child/name)==digest(original/name)
for name in ['m7_progs','netsF4','nets36']:
    files=[f for f in (original/name).glob('*.json') if (name!='m7_progs' or f.name in ['y3_pre16.prog.json','y3_xor_y4_pre15.prog.json','y4_xor_y5_pre14.prog.json','y5_post14.prog.json','y4_end.prog.json','ret_v4.prog.json','y6_v6_0.prog.json','y6_v6_1.prog.json','v5_xor_y5.prog.json'])]
    for p in files:
        q=child/name/p.name
        checks[name+'/'+p.name]=json.loads(p.read_text())==json.loads(q.read_text())
r=dict(source_sha256=digest(root/'source.zip'),checks=checks,replay_matches_all=all(checks.values()))
print('optional-search differences',[k for k,v in checks.items() if not v])
(root/'evidence'/'replay_checks.json').write_text(json.dumps(r,indent=2))
assert all(v for k,v in checks.items() if k.startswith('nets36/') or '/' not in k)
