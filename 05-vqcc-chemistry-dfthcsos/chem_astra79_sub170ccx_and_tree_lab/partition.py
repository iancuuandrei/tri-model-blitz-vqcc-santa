"""Exact fixed-lane prefix optimization for a selected binary split tree."""
from common import *
from polish import graph
from full_colors import test
from chem import official_raw,official,gauge_check
from grid import csvsave
import functools
def best_prefix(e,h,leader_count=2):
    # The physical lane k mod 5 and the binary split tree stay fixed. Only
    # commuting edges may move. The prefix DP upper bound is exact when
    # the greedy extension below supplies its own feasible witness.
    t=graph(e);need=[0]*75
    for parent,(i,j) in enumerate(t):
        for v in [i,j]:
            if v<75:need[v]=1<<parent
    def ready(used):
        return [i for i in range(used.bit_count()%5,75,5) if not used>>i&1 and not (need[i]&~used)]
    @functools.lru_cache(None)
    def opt(s):
        if s.bit_count()==5*leader_count:return 0.,()
        best=(-float('inf'),())
        for j in ready(s):
            z,p=opt(s|(1<<j))
            if z+h[j]>best[0]:best=z+h[j],(j,)+p
        return best
    val,pre=opt(0);used=sum(1<<j for j in pre);order=list(pre)
    def complete(s):
        if s.bit_count()==75:return ()
        for j in ready(s):
            p=complete(s|(1<<j))
            if p is not None:return (j,)+p
        return None
    tail=complete(used)
    assert tail is not None
    order=np.array(pre+tail)
    assert np.array_equal(order%5,np.arange(75)%5)
    assert np.array_equal(support(e)[order],support(e[order]))
    assert test(e[order]).all()
    return order,val,opt.cache_info().currsize
def run():
    rows=[];raw=official_raw()
    for c in ['R11B','B28','R11','R14']:
        u,w,o,*_=loadcase(c);e=np.load('trees/'+c+'_tree_max_followers.npy')
        mass=stiffness(u,w)@((u*u)@support(e).T)
        for k in [1,2,3]:
            order,val,n=best_prefix(e,mass,k)
            p=mass[:5*k].sum();ratio=lambda a:(a/k)/((mass.sum()-a)/(15-k))
            t=e[order]
            np.save(f'trees/{c}_prefix{k}.npy',t)
            d=np.load('tests/'+c+'_tree_max_followers_r0.npz')
            q=d['angle_words'][:,order]
            assert np.max(abs(decode(q,t)-decode(d['angle_words'],e)))==0
            rec=dict(case=c,leaders=k,safe_followers=14,targets=15-k,prefix_states=n,before=p,after=val,total=mass.sum(),before_ratio=ratio(p),best_ratio=ratio(val),moved=int(np.count_nonzero(order!=np.arange(75))))
            rows.append(rec);print(rec,flush=True)
            if k==2 and c in ['R11B','B28']:
                assert gauge_check(q,t)['payload_changes']==0
                met=official(q,t,w,o,raw)
                v=json.load(open(f'results/{c}_tree_max_followers_r0.json'))['official']
                assert abs(v['error_2']-met['error_2'])<1.e-13 and abs(v['error_1']-met['error_1'])<1.e-13
                save(f'results/{c}_prefix{k}.json',dict(order=order.tolist(),official=met,summary=rec))
    csvsave('partition.csv',rows)
    check()
if __name__=='__main__':run()
