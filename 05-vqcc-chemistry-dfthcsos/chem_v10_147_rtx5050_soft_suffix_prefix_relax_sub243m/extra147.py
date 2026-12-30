# SPDX-License-Identifier: Apache-2.0
from strike147 import *
def run(p,name):
    v=name[-2:]
    if v=='37':
        src=Path('exports/deepR37b9m22L15one.npz')
        j=8
    else:
        src=Path('exports/R35b10m20L15.npz')
        j=9
    while j>=4:
        rec=json.loads(Path('receipts/'+src.stem+'.wave.json').read_text())
        assert rec['sha256']==sha(src) and rec['best']['passed']
        layout={int(k):tuple(z) for k,z in rec['layout'].items()}
        tag='extra'+v+'b'+str(j)
        specs=[('trellis',22,15),('trellis',20,15),('trellis',18,15)]
        if not (j==9 and v=='35'):
            specs+=[('trellis',16,15)]+[('coset',16,L) for L in (12,13,14)]
        opts=scan(p,src,layout,j,specs,seed=19227)
        opts+=scan(p,src,layout,j,specs[:2],seed=64982)
        def risk(pair):
            m=pair[1]['metrics']
            return m['e2_mHa']**2+.065*m['e1_mHa']**2
        opts.sort(key=risk);save('receipts/'+tag+'.screen.json',[i for x,i in opts])
        passed=[]
        for q,info in opts[:2]:
            spec=tuple(info['spec'])
            label=tag+'m'+str(spec[1])+'s'+str(info['seed'])
            assert np.array_equal(q[:,j*5:],load(src)[0][:,j*5:])
            candidate,r=refit(p,label,src,q,{**layout,j:spec},info,steps=24,iters=175)
            if r['best']['passed']:
                passed.append((candidate,r))
                break
        if not passed:break
        src=passed[0][0]
        j-=1
