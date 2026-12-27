"""Consistency checks and price of the best complete symbolically checked schedule. No binary output."""
from codebook import *
import re,ast
def load(s):return json.loads((HERE/('r2_'+s+'.json')).read_text())
m=load('ne6');r=load('ne6_retry');a=m['data'];b=r['data']
assert m['dll_sha']==r['dll_sha']
best={};nq=cnt=hmr=0
for i in range(15):
    options=[(rec['stats']['ccx'],kind,rec) for kind,ledger in [('default',a),('relaxed',b)]
             if (rec:=ledger.get(str(i))) and rec['status']=='checked']
    ccx,method,data=min(options)
    assert data['stats']['nq']<=128
    best[i]=dict(method=method,**data['stats']);nq=max(nq,data['stats']['nq']);cnt+=ccx;hmr+=data['stats']['hmr']
p=price(9,45,5,cnt)
assert p['Q']==405 and p['H']==6422
head=[0,1,5,7,11];control=load('fresh')['tables']['20']
assert sha(HERE/'r2_words76_20.npz')==control['sha']
assert len(load('checked')['data'])==35
for k in ['main','long','check','extra','stride']:
    for row in load(k)['trials']:
        key=row['tag']
        if row['kind']!='native':
            assert row['base']['total_cpu']<row['requested']+.2
        for suff,mode in [('', 'base'),('_pair','polish')]:
            if mode not in row:continue
            f=HERE/('r2_'+key+suff+'.npz')
            assert sha(f)==row[mode]['sha']
            z=np.load(f);assert np.all(z['q']%z['st']==z['off'])
for pct in ('0','10','17','25','30','20'):
    x=load('price')['data'][pct]
    assert len(x['pre']['prep_failed'])==(0 if pct=='20' else 10)
    assert x['47_fixed']['changed']==0 and x['55_fixed']['changed']==0
    assert sha(HERE/f'r2_words76_{pct}.npz')==load('fresh')['tables'][pct]['sha']
qseed=load('q10seed')
for k,digest in enumerate(qseed['inputs']):
    assert sha(HERE/f'r2_q10start{k}.npz')==digest
qprice=load('q10_price')
for pct,row in load('q10')['fixtures'].items():
    assert sha(HERE/f'r2_shear_{pct}.npz')==row['sha']
    grid=qprice['data'][pct]
    assert grid['fixed']['bit_changes']==0
    for spec in grid.values():
        assert spec['width']<=128 and sum(spec['contradictions'])==405
        assert spec['CCX']==sum(spec['paid'])+15*54
aug=load('augmented')
assert len(aug['data'])==33 and aug['max_error']<1.e-7
assert aug['sha']==load('opus')['data']['r11-soft']['sha']
for name in HERE.glob('r2_*.py'):ast.parse(name.read_text(encoding='utf-8'))
# Original files immutable.
for link in (HERE/'SHA256SUMS.txt').read_text().splitlines():
    digest,file=link.split('  ',1);assert sha(HERE/file)==digest,file
raw=dict(physical_table_sha=control['sha'],selected=best,max_width=nq,total_phase_events=hmr,
         leaders=sum(best[i]['ccx'] for i in head),followers=sum(best[i]['ccx'] for i in range(15) if i not in head),
         **p,dll_sha=m['dll_sha'],peak=peak())
save('r2_selection.json',raw)
print({k:v for k,v in raw.items() if k!='selected'})
for key in ('main','long','stride','check','extra'):
    print([(a['tag'],a['evals'] if 'evals' in a else None,round(a['base']['e'],5), round(a.get('polish',{}).get('e',0.),5)) for a in load(key)['trials']])
print('All checks passed')
