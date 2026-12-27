"""Read-only public audit boundary. Only numeric lengths and digests leave this process."""
from pathlib import Path
import csv,json,hashlib
here=Path(__file__).resolve().parent
root=here.parents[2]/'00-alphaevolve-arena/research/sota_repos'
files={'zikuanqi':root/'zikuanqi-santa/submission.csv',
       'yeshenyue':root/'yeshenyue-santa/data/best_verified.csv',
       'yeshenyue_merged':root/'yeshenyue-santa/data/merged_best_v1.csv'}
def audit_only(file,allow_length):
    out={}
    with file.open('r',encoding='utf-8-sig',newline='') as stream:
        for record in csv.DictReader(stream):
            p=json.loads(record['program'])
            canonical=json.dumps(p,separators=(',',':'),ensure_ascii=False).encode('utf-8')
            key=record['id']
            if key in out: raise ValueError('duplicate audit id')
            out[key]={'sha256':hashlib.sha256(canonical).hexdigest()}
            if allow_length:out[key]['length']=len(p)
    assert len(out)==1000
    return out
if __name__=='__main__':
    data={name:audit_only(path,name=='zikuanqi') for name,path in files.items()}
    assert sum(v['length'] for v in data['zikuanqi'].values())==123788
    (here/'audit_reference.json').write_text(json.dumps(data,sort_keys=True))
    print('Reference only. 123788 instructions, audit row counts', {k:len(v) for k,v in data.items()})
