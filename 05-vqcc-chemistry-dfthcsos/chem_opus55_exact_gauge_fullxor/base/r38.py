# SPDX-License-Identifier: Apache-2.0
"""Re-plan 3|8 loaders on the original table with a larger engine38 cut budget."""
from pipe import *
def run(k,budget,early,anchors='3',peel='1',seeds=None):
    pack=dict(np.load('guarded.npz'));w=pack['angle_words'].copy()
    E38_ENV.update(VQ_E38_BUDGET=str(budget),VQ_E38_ANCHORS=str(anchors),VQ_E38_PEEL=str(peel))
    out=Path(f'../runs/r38/k{k}_b{budget}_e{early}_a{anchors}_p{peel}_s{seeds}')
    t=time.time()
    w2,plan,info=e38(k,w,np.zeros_like(w),out,early,seeds)
    assert np.array_equal(w2,w)
    b=window_best(k,plan,w,out,seeds=(0,1,2))
    res=dict(k=k,budget=budget,early=early,anchors=anchors,peel=peel,seeds=seeds,e38=info['toffoli'],
             window=b[0] if b else None,creations=b[1]['creations'] if b else None,planes=b[1]['planes'] if b else None,
             seconds=round(time.time()-t,1),plan=str(out/f'angle_k_{k}.plan'))
    print(json.dumps(res),flush=True)
    with open('../runs/r38/results.jsonl','a') as f:f.write(json.dumps(res)+'\n')
if __name__=='__main__':
    ks=[int(x) for x in sys.argv[1].split(',')];budget=sys.argv[2];early=sys.argv[3]
    for k in ks:run(k,budget,early,*sys.argv[4:])
