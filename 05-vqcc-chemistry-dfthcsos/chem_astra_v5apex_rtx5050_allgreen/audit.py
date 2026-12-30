# SPDX-License-Identifier: Apache-2.0
"""Fresh audit in a CPU-only process with all GPU training code absent."""
import sys
from working_set import limit_rss,peak_rss
limit_rss(540)
from readback import os,np,json,HERE,load,check,encode,digest,PINS
from scoreboard import analyze,csv_file,screen
import states

def main():
    data=load()
    rows=[]
    diffs=[]
    receipts=[]
    for path in sorted(HERE.rglob('*.npz'),key=lambda p:(p.parent!=HERE,str(p))):
        receipt=check(data,path)
        public=path.name.startswith('submission_')
        if public:
            assert path.parent==HERE and receipt['gate'] and receipt['canonical']
            logged=path.with_suffix('.json')
        else:
            assert path.name=='candidate.npz'
            logged=path.parent/'dfthc_math.json'
        original=json.loads(logged.read_text())
        assert original['archive_sha256']==receipt['archive_sha256']
        assert original['input_sha256']==receipt['input_sha256']==PINS
        assert original['process']['torch_imported']==receipt['process']['torch_imported']==False
        assert original['gate']==receipt['gate']
        assert original['official']['gap_in_domain']==receipt['official']['gap_in_domain']
        diffs.extend(abs(float(v)-float(original['official'][k])) for k,v in receipt['official'].items())
        receipts.append(dict(receipt,archive=path.relative_to(HERE).as_posix()))
        v=receipt['official']
        rows.append(dict(file=path.relative_to(HERE).as_posix(),shape='/'.join(map(str,receipt['shape'])),
            e1_mHa=1000*v['error_1'],e2_mHa=1000*v['error_2'],gap=v['E_gap'],gap_in_domain=v['gap_in_domain'],
            lambda_eff=v['lambda_eff'],Lambda=v['Lambda'],chemistry=receipt['passes_chemistry'],
            strict=receipt['gate'],canonical=receipt['canonical'],public=public,sha256=receipt['archive_sha256']))
        schedule=path.with_suffix('.schedule.json')
        if public or schedule.exists():
            if public: assert schedule.exists()
            analyze(path,receipt,json.loads(schedule.read_text()) if schedule.exists() else None)
            previous=path.with_suffix('.official.json')
            if previous.exists():
                prev=json.loads(previous.read_text())
                for key in ('archive_sha256','input_sha256','gate','official','canonical'):
                    assert prev[key]==receipt[key], (path,key)
            else:
                with previous.open('x') as f: f.write(encode(receipt)+'\n')
        # Persist an independent process receipt for each completed read.
        with (HERE/f'audit_trace_{os.getpid()}.jsonl').open('a') as f:
            print(encode(receipts[-1]),file=f)
        print(rows[-1]['file'],receipt['gate'],round(rows[-1]['e2_mHa'],7),flush=True)
    assert max(diffs,default=0.)<2e-10
    for p in (HERE/'runs').rglob('state.json'): states.read(p.parent)
    assert 'torch' not in sys.modules and os.environ['CUDA_VISIBLE_DEVICES']==''
    csv_file(HERE/'candidates.csv',rows)
    if not (HERE/'shapes.csv').exists(): screen()
    result=dict(pid=os.getpid(),torch_imported=False,peak_host_bytes=peak_rss(),max_difference=max(diffs,default=0.),
        count=len(rows),public=sum(r['public'] for r in rows),strict=sum(r['strict'] for r in rows),receipts=receipts)
    (HERE/'readback.json').write_text(encode(result)+'\n')
    print({k:v for k,v in result.items() if k!='receipts'})
if __name__=='__main__':main()
