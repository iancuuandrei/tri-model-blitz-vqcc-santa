# SPDX-License-Identifier: Apache-2.0
from schedule import *
def read(path):return json.loads(Path(path).read_text())
def select(tab,metric,sh,sub='dp',restrict=''):
    keys=[k for k in tab if sub in k and k.endswith('_'+sh) and restrict in k and 'compatible' not in k]
    k=min(keys,key=lambda k:tab[k][metric])
    return dict(tag=k,ratio=tab[k][metric])
def summarise():
    data={}
    for file in sorted(Path('runs').glob('*.json')):
        z=read(file);out=data[file.stem]=dict(B7=z['B7'],actual7=z['actual7'],orders=z['orders'],layouts={},file=str(file),sha=g.sha256_file(file))
        for title,tab in z['layouts'].items():
            rec=out['layouts'][title]={}
            for met,sh in [('fixed','I'),('fixed','S'),('hybrid','I'),('hybrid','S')]:
                ref=tab.get('measured_uniform_'+sh,tab['schur_uniform_'+sh])[met]
                ctrl=tab['schur_uniform_'+sh][met]
                row=rec[met+'_'+sh]=dict(reference=ref,schur=ctrl)
                for k,sub,restrict in [('best','dp',''),('extreme','profile0',''),('profiles','profile',''),('interleaved','dp','water'),('mild','dp','mild')]:
                    row[k]=select(tab,met,sh,sub,restrict)
                row['gain']=ref/row['best']['ratio']
                row['same_order_gain']=ctrl/row['best']['ratio']
        leaf=z['orders']['schur']['total_leaf_splits']
        print(file.stem,leaf,round(z['B7'],1),round(z['actual7'],2))
        for t in ['P7','P9','P11']:
            print(t,*[(k,*[round(d[x],4) for x in ('reference','schur')],*[round(d[x]['ratio'],4) for x in ('best','extreme','profiles','interleaved','mild')],round(d['gain'],3)) for k,d in out['layouts'][t].items()])
    g.safe_dump_json('waterfill_analysis.json',data)
if __name__=='__main__':summarise()

