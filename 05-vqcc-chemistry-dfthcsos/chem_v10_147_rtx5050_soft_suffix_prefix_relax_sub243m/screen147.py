# SPDX-License-Identifier: Apache-2.0
"""Screen the remaining follower specifications on the exact frozen parent."""
from continuation147 import *
def screen(tag,j):
    src=ROOT/'exports'/(tag+'.npz'); z=dict(np.load(src));old=z['angle_words'];e=z['tree_edges'];w=z['W'];o=z['H2_I']-w.sum(1)
    raw=re.rawmodel(e);M=raw.M+raw.tilt*np.outer(raw.d,raw.d)
    parent=read(ROOT/'receipts'/(tag+'.wave.json'))
    assert sha(src)==parent['sha256'] and parent['best']['passed'] and min(map(int,parent['layout']))==j+1
    g,h=init(old,e,w,o,raw,M);car=parity(old)[:,:5]
    rows=[];seed=19227
    for m,L in [(16,12),(16,13),(16,14),(22,15),(20,15),(18,15),(16,15)]:
        timer=clock()
        if L==15:
            x=alg.project_trellis_r2l(old,g,h,car,j,m,'prev_only',seed)
        else:
            x=old.copy();left=np.arange(j*5-5,j*5)
            heavy=h[:,left].sum(0).argmax()
            for lane,k in enumerate(left):
                x[:,k],x[:,k+5]=alg.project_balanced_lane_r2l(old[:,k],g[:,k],h[:,k],old[:,k+5],g[:,k+5],h[:,k+5],2 if lane==heavy else 3,L,'prev_only')
        assert np.array_equal(old[:,j*5:],x[:,j*5:]) and np.array_equal(old[:,:(j-1)*5],x[:,:(j-1)*5]) and np.array_equal(parity(x),parity(old))
        ranks=audit(x)['M16']
        assert ranks[j]<=m and ranks[j+1:]==parent['rank'][j+1:] and len(alg.contract_general(x[:,j*5-5:j*5]^x[:,j*5:j*5+5])[4])<=L
        metrics=re.screen(raw,x,e,w,o)
        row=dict(src=tag,nb=j,spec=['trellis' if L==15 else 'coset',m,L],mode='prev_only',seed=seed,metrics=metrics,seconds=clock()-timer,m16=ranks[j],peak=guard140.peak_rss_bytes())
        rows.append(row);print('project',row,flush=True)
    save('receipts/final'+str(w.shape[-1])+'b'+str(j)+'.screen.json',rows)
if __name__=='__main__':screen(sys.argv[1],int(sys.argv[2]))
