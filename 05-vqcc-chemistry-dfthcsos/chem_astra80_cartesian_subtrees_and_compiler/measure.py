# SPDX-License-Identifier: Apache-2.0
"""Only unmodified official math supplies the chemistry columns."""
from cartesian import *
from one80 import one_grid, density, unpack
from synth import high_label
import csv

def rawref():
    for k,v in json.load(open('cache/hashes.json')).items(): assert sha('cache/'+k)==v
    raw=dict(np.load('cache/meta.npz'))
    for k in ['electrons','ecore','orbitals']:raw[k]=raw[k].item()
    raw['tei']=np.load('cache/tei.npy',mmap_mode='r')
    return raw
def metrics(q,e,w,o,raw,continuous=False):
    s,b=shifts()
    fn=dm.evaluate_dfthc_vectors if continuous else dm.evaluate_dfthc_angle_words
    v=fn(q,w,o,s,b,raw,energy_upper=ref.UPPER_ENERGY,**({} if continuous else dict(brot=7,tree_edges=e)))
    return {k:bool(x) if k=='gap_in_domain' else float(x) for k,x in v.items()}
def passed(v):
    return bool(v['gap_in_domain'] and v['E_gap']>3.914898 and v['Lambda']>49 and max(v['error_1'],v['error_2'])<=.020 and v['lambda_eff']<=46.94)
def strict():
    z=dict(np.load('inputs/strict.npz'));m=json.load(open('inputs/strict.widths.json'))
    q=z['angle_words'];e=z['tree_edges'];w=z['W'];o=z['H2_I']-w.sum(1)
    g=np.array([[(v>>(a//8))&1 for v in m['gauge']] for a in range(len(q))],'u1')
    y=plant(q,e,g)
    assert hashlib.sha256(y.tobytes()).hexdigest()==m['post_sign_sha256']
    return z,m,q,e,w,o,y
def controls(raw):
    z,m,q,e,w,o,y=strict()
    assert np.max(abs(decode(q[76:],e)-z['U'].reshape(-1,76)))<1.e-12
    a=metrics(q,e,w,o,raw);b=metrics(y,e,w,o,raw);print(a,b,check(),flush=True)
    assert passed(a) and passed(b) and abs(a['lambda_eff']-b['lambda_eff'])<1.e-8
    save('results/strict_chem.json',dict(input=a,post=b,peak=check(),post_sign_sha256=m['post_sign_sha256']))
    for case in ['R11B','B28']:
        u,w,o,e=source(case)
        h=h1(u,w,o);q=np.vstack([np.linalg.eigh(h)[1].T,u])
        v=metrics(q,e,w,o,raw,True)
        z=np.load('inputs/'+case+'.npz')
        assert abs(np.linalg.norm(tensor(unit(z['u']),z['w'])-tensor(u,w)))<1e-10
        save('results/'+case+'_free.json',dict(continuous=v,peak=check()))
        print(case,v,flush=True)
def score(f,raw,dual):
    r=json.load(open(f));case=r['case'];tag=r['tag'];stage=r['stage']
    assert sha(r['file'])==r['sha']
    z=dict(np.load(r['file']));e=z['tree'];w=z['w'];q=z['q']
    m=np.load('cache/M.npy',mmap_mode='r')
    out=dict(**r)
    for name in ['continuous','quantized']:
        u=forward(z['t'],e)[0] if name=='continuous' else decode(q,e)
        W=exact_refit(u,w,m,3)
        y=tensor(u,W)
        # Reproject offsets using a common reference dual and a few local iterations.
        d=density(base_h(),lambda v:(y@v)@y,dual,steps=60)
        o=-(y@d).reshape(W.shape[0],-1)
        h=base_h()-unpack(o.ravel()@y)
        if name=='continuous':
            x=np.vstack([np.linalg.eigh(h)[1].T,u])
        else:
            one=one_grid(h,e,share=.23,inner=9)
            x=np.vstack([one,q])
            # For canonical two-body words the #79 tree preserves all payloads.
            new=plant(x,e,high_label((len(x)+15)//16,5)[np.arange(len(x))//16])
            assert not np.any((x[76:]^new[76:])&63)
            x=new
        del y
        v=metrics(x,e,W,o,raw,name=='continuous')
        if name=='quantized':
            np.savez('chem/'+f.stem+'_locked.npz',angle_words=x,tree_edges=e,W=W,H2_I=o+W.sum(1))
        out[name]=v
        print(case,tag,stage,name,round(v['error_1']*1000,4),round(v['error_2']*1000,4),round(v['lambda_eff'],4),time.strftime('%H:%M:%S'),check(),flush=True)
    out['peak_eval']=check();save('results/'+f.stem+'.json',out)
def collect():
    records=[]
    for f in sorted(Path('results').glob('[RB]*_T*.json',case_sensitive=True)):
        r=json.load(open(f));c=r['continuous'];q=r['quantized']
        records.append(dict(case=r['case'],shape={'B28':'28/64/24','R11B':'11/127/37'}[r['case']],topology=r['tag'],stage=r['stage'],nit=r['nit'],nfev=r['nfev'],parameters=r['params'],
            ec_mHa=1000*c['error_2'],ec1_mHa=1000*c['error_1'],continuous_lambda=c['lambda_eff'],continuous_gap=c['E_gap'],continuous_cut=c['error_2']<=.0135,
            e1_7bit_mHa=1000*q['error_1'],e2_7bit_mHa=1000*q['error_2'],lambda_eff_7bit=q['lambda_eff'],gap_7bit=q['E_gap'],pass_7bit=passed(q),
            peak_bytes=max(r['peak'],r['peak_eval']),locked='chem/'+f.stem+'_locked.npz',sha256=sha('chem/'+f.stem+'_locked.npz')))
    if records:
        with open('chem_expressivity_76o.csv','w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    return records
if __name__=='__main__':
    raw=rawref()
    if not Path('results/B28_free.json').exists():controls(raw)
    M=np.load('cache/M.npy',mmap_mode='r')
    dual=density(base_h(),lambda x:M@x)
    start=time.monotonic()
    while True:
        job=None
        for f in sorted(Path('chem').glob('*_T*.json'),key=lambda f:f.stat().st_mtime):
            if f.stem.endswith('_1') and ('T4_' not in f.stem or 'T5_' in f.stem):continue
            if not (Path('results')/f.name).exists() and time.time()-f.stat().st_mtime>.5:
                job=f;break
        if job is None:
            if len(sys.argv)<2 or time.monotonic()-start>int(sys.argv[1]) or Path('results/fit.done').exists():break
            time.sleep(2);continue
        score(job,raw,dual);collect()
    print('done',len(collect()),check(),flush=True)


