"""Numerical, placement, provenance and resource cross-checks for #79."""
from common import *
import v7_tools as v7
from summary import rows
from costing import pricing
import ast,re,platform
def main():
    report={}
    for f in Path('.').glob('*.py'):ast.parse(f.read_text(encoding='utf8'))
    pins=json.load(open('source_hashes.json'))
    for f,s in pins.items():assert sha(f)==s,f
    report['source_pins']=len(pins)
    for doc in ['RUN.md','V7_BLUEPRINT.md','MATH.md']:
        for f in re.findall(r'\]\(([^)]+)\)',Path(doc).read_text(encoding='utf8')):assert f=='results/audit.json' or Path(f).exists(),(doc,f)
    assert not list(Path('.').rglob('*.kmb'))
    assert sha('trellis.cpp')==sha(HERE.parent/'chem_astra_v5apex_rtx5050_allgreen/trellis.cpp')
    for f in ('tree_min_q.npy','tree_max_followers.npy'):
        assert sha(f)==sha('trees/R11B_'+f)
        e=np.load(f)
        assert e.dtype==np.dtype('<i8') and e.shape==(75,2)
        assert v7.sign_certificate(e).all()==('max_followers' in f)
    c=rows('chemistry.csv');assert len(c)==37
    for a in c:
        assert sha(a['path'])==a['sha256']
        d=np.load(a['path'])
        v7.sign_certificate(d['tree_edges'])
        if a['chem_pass']=='True':assert a['tag'].startswith('released_')
        if a['tag']=='tree_max_followers':
            r=int(a['r']);assert int(a['changes'])==0 and int(a['safe_transitions'])==14
            if r:assert int(a['count'+str(r)])==13
    report['chemistry_records']=len(c)
    for f in ['expectations.json','expectations_stochastic.json']:
        data=json.load(open(f));assert len(data)==10
        for k,r in data.items():
            total=sum(r[v] for v in ['mean_residual_Ha2','one_row_Ha2','two_row_Ha2'])
            assert abs(total-r['expected_e2_sq_Ha2'])<1.e-12
            assert abs(r['rms_e2_mHa']-1000*math.sqrt(total))<1.e-10
    for f in ['moment_test','stochastic_test']:
        assert json.load(open('results/'+f+'.json'))['absolute_gap']<1.e-10
    front=rows('ccx_frontier.csv')
    assert {(int(r['A']),int(r['J']),int(r['active_bits'])) for r in front}==set((n,j,m) for n in (1219,1346,1473,1840) for j in (5,6) for m in range(14,31,2))
    generic=rows('results/constructive.csv')
    assert len(generic)==144 and all(r['evict']=='0' for r in generic if r['M']=='32')
    for f in ['constructive','quad','packed','chain_detail','chain_alt','released_loaders','full_trellis','shared_order']:
        for r in rows('results/'+f+'.csv'):
            assert int(r['ccx'])==sum(int(r[x]) for x in ('low','high','writes'))
            assert int(r['checked'])==int(r['A'])*2 and int(r['nq'])<=128
    p=rows('pass_comparison.csv')
    assert len(p)==20 and sum(float(r['delta6_minus_5_M'])<0 for r in p)==18
    replay=json.load(open('results/prototype_replay.json'))
    assert replay['traces']==len(list(Path('circuits').glob('*.json.gz')))==35 and replay['mutations']==140
    ghash={r['gate_sha'] for r in rows('results/prototype_replay.csv')}
    assert all(r['gate_sha256'] in ghash for r in front if r['gate_sha256'])
    for r in rows('conditional_passes.csv'):
        assert r['chem_pass']=='False'
        q=pricing(tuple(map(int,r['shape'].split('/'))),int(r['J']),int(r['ccx']))
        assert abs(float(r['model_M'])-q['model_M'])<1.e-8
        data=np.load('tests/'+r['tag']+'.npz')
        modes=v7.modes(data['angle_words'],32,int(r['J']))[1:]
        if int(r['J'])==6:modes=modes[:-1]
        assert np.all(modes[:,0]==int(r['mixed'])) and np.max(modes[:,1])<=int(r['low_rank'])
    for r in rows('prototype_chem.csv'):assert r['chemistry']=='False' and float(r['e2_mHa'])>20
    rssvals=[int(z['peak_rss']) for z in c]
    for f in Path('results').glob('*.json'):
        q=json.load(open(f));rssvals.append(int(q.get('peak_rss',0)))
    for f in ['expectations.json','expectations_stochastic.json']:
        rssvals+= [a['peak_rss'] for a in json.load(open(f)).values()]
    import scipy
    report.update(status='PASS',python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,gates=replay,
        max_recorded_worker_rss_bytes=max(rssvals),peak_rss=check(),files={p:sha(p) for p in ['tree_max_followers.npy','tree_min_q.npy','ccx_frontier.csv','chemistry.csv','V7_BLUEPRINT.md','MATH.md']})
    assert report['max_recorded_worker_rss_bytes']<500000000
    save('results/audit.json',report);print(report)
if __name__=='__main__':main()
