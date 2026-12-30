# SPDX-License-Identifier: Apache-2.0
"""Audit on disk independently of the optimizer using physical full rows."""
import guard140
from common import np,ROOT,Path,json,sha,save,hashlib
import math142
from table import audit
from shared_residue import parity
def read(p):return json.loads(Path(p).read_text())
def receipt(tag):return read(ROOT/'receipts'/(tag+'.raw.json'))
def mask(layout):return np.repeat(np.isin(np.arange(15),[b for j in layout for b in (int(j)-1,int(j))]),5)
def auditall():
    rows=[];missing=[]
    car=parity(np.load('inputs/H135.npz')['angle_words'])
    assert np.array_equal(car,np.tile(car[:,:5],(1,15))) and np.array_equal(car,car[np.arange(1473)//16*16])
    for src in [*sorted(Path('inputs').glob('*.npz')),*sorted(Path('exports').glob('*.npz'))]:
        tag=src.stem
        if not Path('receipts',tag+'.raw.json').exists():
            missing.append(tag);continue
        r=receipt(tag)
        assert r['sha256']==sha(src)
        z=np.load(src);q=z['angle_words'];rc=r['shape'][-1]
        assert list(z['W'].shape)==r['shape']
        out=dict(tag=tag,path=src.as_posix(),shape=r['shape'],sha256=r['sha256'],raw='receipts/'+tag+'.raw.json',
            e1_mHa=r['e1_mHa'],e2_mHa=r['e2_mHa'],lambda_eff=r['metrics']['lambda_eff'],E_gap=r['metrics']['E_gap'],Lambda=r['metrics']['Lambda'],passed=r['chemistry_pass'],ranks=r['ranks'],peak_rss=r['rss_peak'])
        assert out['passed']==bool(max(out['e1_mHa'],out['e2_mHa'])<=20 and out['E_gap']>3.914898 and out['Lambda']>49 and r['metrics']['gap_in_domain'])
        if not tag.startswith('base'):assert np.array_equal(parity(q),car)
        wave=Path('receipts',tag+'.wave.json')
        if src.parent.name=='inputs':out['method']='seed'
        elif tag.startswith('order'):out['method']='reorder'
        elif wave.exists():
            rec=read(wave);mode=rec['trial']['mode']
            assert rec['sha256']==r['sha256'] and rec['best']['passed']==r['chemistry_pass']
            for k in ('e1_mHa','e2_mHa','lambda_eff'):assert abs(rec['best']['metrics'][k]-out[k])<1e-7
            prev=Path(rec['source'])
            if not prev.exists():prev=Path('inputs',prev.stem+'.npz')
            assert sha(prev)==rec['source_sha']
            old=np.load(prev)['angle_words']
            layout=rec['layout']
            idx=min(map(int,layout))
            frozen=mask(layout)
            if 'locked_sha' in rec:assert hashlib.sha256(q[:,frozen].tobytes()).hexdigest()==rec['locked_sha']
            if mode=='prev_only' or tag.startswith('cpualt'):
                assert np.array_equal(old[:,idx*5:],q[:,idx*5:])
            else:assert np.array_equal(old[:,frozen],q[:,frozen])
            assert rec['rank']==r['ranks']
            measured={}
            for a,spec in layout.items():
                j=int(a);m,L=spec[1:]
                rank=r['ranks'][j]
                actual=len(math142.contract_general(q[:,j*5-5:j*5]^q[:,j*5:j*5+5])[4])
                assert rank<=m and actual<=L
                measured[a]=[rank,actual]
            out.update(method=mode,source=prev.resolve().relative_to(ROOT).as_posix(),followers=len(layout),layout=measured,locked_columns=int(frozen.sum()),free_batches=np.where(~frozen[::5])[0].tolist(),receipt=wave.as_posix())
        elif tag.startswith('regrow'):
            key=tag[6:].split('_')[0]
            prev=Path('inputs',key+'.npz');orig=np.load(prev)['angle_words']
            first=15 if key.startswith('H1') else 10
            assert np.array_equal(orig[:,first:],q[:,first:])
            assert r['ranks'][first//5+1:]==receipt(key)['ranks'][first//5+1:]
            out.update(method='regrow',source=prev.as_posix(),locked_columns=75-first)
        else:
            key='H2B335' if tag.startswith('h2_') else 'H4full35' if tag.startswith('h4_') else 'H135'
            prev=Path('inputs',key+'.npz');orig=np.load(prev)
            assert all(np.array_equal(z[k],orig[k]) for k in ('tree_edges','angle_words','U'))
            out.update(method='fixed',source=prev.as_posix())
        rows.append(out)
    print('count',len(rows),'missing',missing,'rss',guard140.peak_rss_bytes(),flush=True)
    save('receipts/audit147.json',dict(rows=rows,missing=missing,peak_rss=guard140.peak_rss_bytes()))
if __name__=='__main__':auditall()
