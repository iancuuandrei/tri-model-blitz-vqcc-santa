# SPDX-License-Identifier: Apache-2.0
from working_set import limit_rss,peak_rss
limit_rss(1040)
import hashlib,json,sys
from pathlib import Path
D=Path(__file__).parent.resolve()
S=D.parent;A=S/'chem_astra_v7apex_rtx5050_allgreen';C=S/'chem_astra89_certify_v7apex_267m_allgreen';F=S.parent/'data/official/verifiers/dfthcsos'
def sha(f):
    with open(f,'rb') as z:return hashlib.file_digest(z,'sha256').hexdigest()
def read(f):return json.loads(Path(f).read_text())
def main():
    cold=A/'runs/D/continuous';probe=A/'runs/D/probe'
    lineage=next(json.loads(x) for x in (probe/'events.jsonl').read_text().splitlines() if json.loads(x)['tag']=='cold_state')
    assert sha(cold/'phase5/state.json')==lineage['parent_sha256']==read(cold/'report.json')['sha256']
    assert lineage['steps']==62000
    events=[json.loads(t) for t in (cold/'events.jsonl').read_text().splitlines()]
    assert next(t for t in events if t['tag']=='initial')['seed']==42
    hashes=next(t for t in events if t['tag']=='inputs')['hashes']
    assert hashes==read('cold.json')['reference']['input_sha256']
    pin=next(v for v in read(probe/'report.json')['trials'] if v['method']=='refined')['sha256']
    assert pin==sha(probe/'refined/state.json')==read('cold.json')['probe/refined']['sha256']
    for path in (cold/'phase5',cold/'gap_corrected',probe/'refined'):
        for k,v in read(path/'state.json').items():assert sha(path/(k+'.npy'))==v
    files=[cold/'report.json',cold/'phase5/state.json',cold/'events.jsonl',cold/'gap_corrected/state.json',probe/'events.jsonl',probe/'report.json',probe/'refined/state.json',
           F/'FeMoCo76o113e.fcidump',F/'FeMoCo76o113e.fixed_shifts.npz',F/'scoreinfra/dfthc_math.py',F/'scoreinfra/reference.py',F/'scoreinfra/costs_prepare.py',
           S/'chem_v4_council/council_01/chair/femoco_ref_cache.npz',C/'release/submission.npz',C/'verify_logs/summary.json',C/'src/schedules.json',
           S/'chem_v4_council/DISCOVERY_ARCHIVE/SCHEMA.json']
    records={str(f.resolve()):sha(f) for f in files}
    history=read(C/'verify_logs/summary.json')
    assert history['ccx_per_pass']==3817 and history['official_passes']==3 and history['verified_shots_total']==282816
    j=dict(inputs=records,cold_seed=42,cold_steps=62000,continuous=sha(cold/'phase5/state.json'),refined=pin,certified_reference=dict(score=float(history['score']),passes=3,shots=282816,ccx=3817),peak_host_bytes=peak_rss())
    path=D/'inputs94.json'
    if path.exists():assert read(path)['inputs']==records
    else:path.write_text(json.dumps(j,indent=2)+'\n')
    print('input pins match',len(records))
if __name__=='__main__':main()

