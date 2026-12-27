# SPDX-License-Identifier: Apache-2.0
from compose import *
def buildpoints(series='deep',dest='pointplans'):
    report=[]
    for k in CODED:
        choices=[Path(series)/f'choice{k}.json']+[Path(series)/f'choice{k}v{i}.json' for i in range(1,11)]
        for p in choices:
            if not p.exists():continue
            rec=json.loads(p.read_text())
            if rec['cost']>17:continue
            try:row=materialize(k,rec,dest)
            except ValueError as e:
                if 'point projection unavailable' in str(e):continue
                raise
            report.append(dict(row,input=p.name))
            break
        else:raise RuntimeError(('no solution',k))
    Path(dest,'stats.json').write_text(json.dumps(report,indent=2)+'\n')
if __name__=='__main__':buildpoints(*sys.argv[1:])
