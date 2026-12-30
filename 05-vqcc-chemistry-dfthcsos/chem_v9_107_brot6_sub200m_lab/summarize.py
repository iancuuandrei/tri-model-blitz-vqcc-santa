# SPDX-License-Identifier: Apache-2.0
from lab import *
from atlas_brot6 import row
import csv
def read(n):return json.loads(Path(str(n)+'.json').read_text())
DS=[400,800,1143,1425,1512,1764,1920]
def curve(v):
    x=np.log(np.array(DS)/1000);y=np.log(v)
    def fit(ix):
        m,c=np.polyfit(x[ix],y[ix],1);yp=m*x[ix]+c
        return dict(a_mHa=float(np.exp(c)),b=float(-m),R2_log=float(1-np.sum((yp-y[ix])**2)/np.sum((y[ix]-y[ix].mean())**2)),
                    max_percent_deviation=float(100*max(abs(np.exp(yp-y[ix])-1))))
    return dict(all=fit(slice(None)),tail=fit(slice(2,None)),local_b=(-np.diff(y)/np.diff(x)).tolist())
def build():
    disp=read('atlas');g=[read(f.stem) for f in ROOT.glob('g[0-9]*.json')]
    g.sort(key=lambda t:(t['D'],t['psd_mHa']))
    spans={f.stem[:-5]:read(f.stem) for f in ROOT.glob('*_span.json')}
    for a in list(spans.values())+g:
        assert sha(a['name']+'.npz')==a['sha256']
    def floor(n,d):return spans[n]['span_and_one_sided_mHa'][str(d)][0]
    best=[min((floor(n,d),n) for n,a in spans.items() if a['bits']==6 and str(d) in a['span_and_one_sided_mHa']) for d in DS]
    assert best[-1][1]=='swap'
    curves={n:[floor(n,d) for d in DS] for n in ('omp','power','joint','h850','h850_7')}
    curves['best']=[v for v,n in best]
    bd={f.stem[6:]:read(f.stem) for f in ROOT.glob('lower_*.json')}
    for n,r in bd.items():
        if n not in spans:n=read(n)['source']
        assert r['two_supergroups_signed_floor_mHa']+1e-5>=floor(n,r['R']*r['B'])
    peaks={f.name:t['peak_bytes'] for f in ROOT.glob('*.json') if f.name!='results.json' and 'peak_bytes' in (t:=read(f.stem))}
    with open('atlas.csv') as f:raw=list(csv.DictReader(f))
    assert len(raw)==disp['count']
    assert all(int(a['A'])==76+int(a['D']) for a in raw)
    stress={str(t):sum(1 for a in raw if a['J']=='5' and int(a['score_projected'])+47*int(a['Q'])*2*15*36<t*10**6) for t in (175,180,190,200)}
    winner=read('swap_psd');rr=read('swap_psd_raw')
    assert sha('swap_psd.npz')==winner['sha256']
    assert abs(rr['e2_raw_mHa']-winner['e2_mHa'])<1e-7
    assert 14<best[-1][0]<22
    r1=row(1,1920,640,5)
    results=dict(spdx='Apache-2.0',verdict='HOLD: neither GO nor KILL. No demonstrated sub-200M chemistry.',
        inputs=read('inputs'),D=DS,best_names=[n for v,n in best],unrestricted_mHa=curves,
        empirical_laws={k:curve(curves[k]) for k in ('best','omp','joint')},
        group_fits=g,two_supergroup_bounds=bd,trees=read('trees')['loss'],
        all_span_measurements=spans,atlas=disp,loader_stress_plus36_J5=stress,calibration=read('calibration'),
        unrestricted_PSD=winner,raw_replay=rr,single_group_cost=r1,
        peak_bytes=max(peaks.values()),peak_source=max(peaks,key=peaks.get),
        assumptions=['best observed only','lambda_eff scenario 47','no one-body or normalization fit','no circuit emitted','no official score'])
    save('results.json',results)
    log('BEST',best,results['empirical_laws'],results['peak_bytes'],r1,stress)
    return results
if __name__=='__main__':build()


