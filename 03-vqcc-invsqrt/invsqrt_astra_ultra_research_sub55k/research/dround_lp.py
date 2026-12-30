# SPDX-License-Identifier: Apache-2.0
"""Counterexample-guided screening via verifier constraints, followed by full separation."""
from dround import *
def actions(n,b):
    v=np.arange(1<<n)
    L=np.array([(int(i)&b).bit_count()&1 for i in v])^(b>>n)
    return L^oldgate(v)
def run(j):
    w=get();t=archive(j)
    meta=json.loads((BASE/f'receipts/upround{j}.json').read_text())
    n=meta['n']
    prior=json.loads((BASE/'receipts/phase_stream_candidates.json').read_text())['full_checks']['y0^k0^k1']
    idx=np.array(meta['idx'],I);sc=np.array(meta['worst'],I)
    learn=np.unique(np.r_[np.arange(255),[x-1 for x,s,m in prior['dual']],idx[0,np.argsort(sc[0])[:64]]-1,idx[1,np.argsort(sc[1])[:130]]-1]).astype(I)
    assert learn.min()>=0 and learn.max()<N
    A,B,K,C,D,T=columns(w,t,learn)
    results=[];fitted=[];goal=0
    for ind,(inv,v,m,b) in enumerate(meta['ranked']):
        if inv:continue
        choice=actions(n,b);c=choice[K].astype(bool)
        W=np.where(c,B,A);e=np.where(c,D,C)
        try:q=solve_lp(W,e,T,33)
        except Exception as ex:
            results.append([None,b]);continue
        ub=q['upper'];results.append([ub,b])
        if ub<=goal:continue
        W=np.where(choice[t['key']],t['W1'],t['W0'])
        e=((W<<28)+(w['oct'].astype(U)<<61)-refs()[:,0]).view(I)
        try:ft=full_fit(W,e,refs()[:,1].view(I),33,learn)
        except Exception as ex:
            print('fail',j,b,ex,flush=True)
            del W,e;continue
        del W,e
        print('full',j,b,ub,ft['min_margin'],flush=True)
        fitted.append([b,ft])
        goal=max(goal,ft['min_margin'])
        learn=np.unique(np.r_[learn,[o[0]-1 for o in ft['dual']]])
        A,B,K,C,D,T=columns(w,t,learn)
    ok=[u for u in results if u[0] is not None]
    print('j',j,'total',len(results),'solved',len(ok),'best',sorted(ok,reverse=True)[:4],len(learn),flush=True)
    write(f'upround_fit{j}',dict(digit=j,total=len(results),solved=len(ok),best=sorted(ok,reverse=True)[:24],full=fitted,learn=learn.tolist()))
if __name__=='__main__':
    for j in map(int,sys.argv[1:]):run(j)
