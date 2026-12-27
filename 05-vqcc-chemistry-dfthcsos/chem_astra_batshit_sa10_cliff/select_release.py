# SPDX-License-Identifier: Apache-2.0
"""Package the lowest independently admitted chemistry family without changing earlier evidence."""
import shutil,json,sys,zipfile,hashlib
from pathlib import Path
from check_release import load,check,sha
from summary import results,save
from make_method import render
def choose():
    rows=[]
    for name,p in [('best','tangent12.npz'),('clean11run','clean11.npz'),('tenrun','clean10.npz')]:
        if not Path(name+'.receipt.json').exists():continue
        if name=='best' and Path('initial12.zip').exists():
            assert sha('initial12.zip')==load('best.receipt.json')['sha256']
        else:check(name,p)
        receipt=load(name+'.receipt.json')
        proof=load(name+'.proof.json')
        rows.append((receipt['score'],name,p,proof['brot'],proof['words']))
    score,name,p,bits,J=min(rows)
    selection=dict(folder=name,npz=p,bits=bits,J=J,archive='best.zip')
    save('selection.json',selection)
    summary=results(name,p)
    summary['other_admissions']=[dict(score=t,folder=f,source=a,bits=b,J=j,receipt=load(f+'.receipt.json')) for t,f,a,b,j in rows if f!=name]
    if name!='best':
        if Path('best.receipt.json').is_file() and not Path('initial12.zip').exists():
            assert sha('best.zip')==load('best.receipt.json')['sha256']
            shutil.copyfile('best.zip','initial12.zip')
        shutil.copyfile(name+'.zip','best.zip')
    summary['official']['receiver']='best.zip'
    summary['official']['receipt_file']=name+'.receipt.json'
    assert sha('best.zip')==summary['official']['sha256']
    save('RESULTS.json',summary)
    render()
    from add_evidence import augment
    augment()
    return selection
if __name__=='__main__':print(choose())



