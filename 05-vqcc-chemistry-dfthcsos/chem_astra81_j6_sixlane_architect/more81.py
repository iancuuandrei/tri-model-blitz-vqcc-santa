"""Additional CPU metrics for the exact compiled tables. No retraining."""
from chemistry81 import *
from passes81 import control,SHAPES,table
def run():
    raw=official_raw()
    rows=[]
    for n in (1473,1840,1219,1346):
        case='B28' if n==1840 else 'R11B'
        for B in (['control'] if n in [1473,1840] else BUDGETS):
            for j in (5,6):
                if B=='control':
                    z=np.load('inputs/'+case+'_ref.npz')
                    w=z['W'];o=z['H2_I']-w.sum(1);e=z['tree_edges']
                    q,g,widths=control(n,j)
                    kind='unlocked gauge, released factors'
                else:
                    _,w,o,*_=loadcase(case)
                    r,b,c=SHAPES[n]
                    w=np.pad(w[:r],((0,0),(0,0),(0,c-w.shape[-1])))
                    o=np.pad(o[:r],((0,0),(0,c-o.shape[-1])))
                    assert w.shape==(r,b,c) and o.shape==(r,c)
                    e=np.load('trees/'+case+('_j5.npy' if j==5 else '_tree_max_followers_j6.npy'))
                    q,g,widths=table(n,j,B)
                    kind='truncated R11B and zero-extended C'
                u=q.reshape(n,-1)[:,:75]
                met=official(u,e,w,o,raw)
                err=e2(decode(u[76:],e),w)
                assert abs(err-met['error_2']*1e3)<2.e-8
                passed=bool(max(met['error_1'],met['error_2'])<=.020 and met['gap_in_domain'] and met['Lambda']>49 and met['E_gap']>3.914898)
                assert passed==(B=='control')
                rows.append(dict(A=n,J=j,B=B,kind=kind,e1=1000*met['error_1'],e2=1000*met['error_2'],passes=passed,**met))
                csvsave('results/other_metrics.csv',rows)
                print(n,B,j,round(err,6),round(met['lambda_eff'],6),passed,rss(),flush=True)
    save('receipts/other_metrics.json',dict(peak_rss=check(),n=len(rows)))
if __name__=='__main__':run()
