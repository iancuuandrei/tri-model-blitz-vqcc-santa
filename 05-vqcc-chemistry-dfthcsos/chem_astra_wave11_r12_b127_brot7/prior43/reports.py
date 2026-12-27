# SPDX-License-Identifier: Apache-2.0
"""Consolidate independent WSL readbacks without turning surrogate losses into scores."""
from pathlib import Path
import json,csv,math,hashlib
def read(name):return json.loads(Path(name+'.json').read_text())
def digest(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def gather():
    rows=[];verified={};peaks=[]
    files={}
    for path in sorted(Path('.').glob('wsl-*.json')):
        data=json.loads(path.read_text())
        assert data['affinity']==[0,1] and data['vm_limit_bytes']<=4*1024**3 and not data['scores']
        if not verified:verified=data['official']
        assert data['official']==verified
        peaks.append(data['peak_RSS_KiB'])
        files.update(data['files'])
    files=dict(sorted(files.items(),key=lambda x:x[1]['error_2']))
    assert files and all(digest(Path(k+'.npz'))==d['sha256'] for k,d in files.items())
    for name,d in files.items():
        shape=d['shape']
        e=1000*d['error_2']
        row=dict(name=name,R=shape[0],B=shape[1],C=shape[2],brot=7,e1_mHa=1000*d['error_1'],e2_mHa=e,e2_minus_20_mHa=e-20,
            gap_Ha=d['E_gap'],Lambda=d['Lambda'],lambda_eff=d['lambda_eff'],chemistry_pass=d['chemistry_pass'],
            target_shape=d['in_scope'],eligible_to_compile=d['eligible_to_compile'],sha256=d['sha256'])
        rows.append(row)
    with open('results.csv','w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader();writer.writerows(rows)
    target=[row for row in rows if row['target_shape'] and row['e1_mHa']<20 and row['gap_Ha']>3.914898 and row['Lambda']>49]
    result=dict(best_joint=target[0],closest_normalization=min(target,key=lambda r:abs(r['lambda_eff']-46.9)),
            eligible=[r['name'] for r in target if r['eligible_to_compile']],rows=len(rows),rss_max_KiB=max(peaks),official=verified)
    Path('summary.json').write_text(json.dumps(result,indent=2))
    print('best',target[0],flush=True)
    print('closest lambda',result['closest_normalization'],flush=True)
    return rows
if __name__=='__main__':gather()
