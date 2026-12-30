"""Charge the chosen within-group permutation on every transition in its family."""
from recheck81 import *
def run():
    rows=[];receipts=[]
    for r in readcsv('results/permutation.csv'):
        if r['mode']!='56':continue
        n,B,M=[int(r[k]) for k in ('A','B','order_M')]
        z=np.load(r['order']);assert sha(r['order'])==r['order_sha']
        q,G,width=table(n,6,B)
        raw=q.reshape(n,-1)[:,:75]
        e=np.load('trees/'+('B28' if n==1840 else 'R11B')+'_tree_max_followers_j6.npy')
        perm=plant(raw[z],e,G[np.arange(n)//32])
        x=np.pad(perm,((0,0),(0,3))).reshape(n,-1,6)
        member=[];cc=0
        for k in range(13):
            p=x[:,k-1] if k else np.zeros_like(x[:,0]);b=x[:,k]
            best=10**9
            for mode in ('38','47','56','flat'):
                rec,ops=build(p,b,G,mode)
                rec.update(B=B,k=k,order_M=M,selected=0,trace='')
                assert rec['m_xor']==width[k]+18*(k==12)
                encoded=kmb77.encode_kmb(ops,11,7,6)
                rec.update(inspect_raw(encoded,p,b,rec))
                if rec['ccx']<best:best=rec['ccx'];winning=rec;winraw=encoded
                rows.append(rec)
            winning['selected']=1;cc+=best
            f=Path(f'traces/permutation/{n}_{B}_{M}/angle_k_{k}.kmb')
            f.parent.mkdir(exist_ok=True,parents=True);f.write_bytes(winraw)
            winning['trace']=f.as_posix()
            member.append(FamilyMember(f))
        words,layout,tof=cir.recover_words_from_circuits(member,num_vectors=n,num_angles=75,shots_per_address=1,seed=81)
        assert np.array_equal(words,perm) and tof==2*cc
        x={}
        for j in (5,6):
            x[f'J{j}_ccx']=sum(int(t['ccx']) for t in readcsv(f'results/pass_{n}_{j}_{B}.csv') if t['selected']=='1')
        x['J5_score_at_46_93']=pricing(SHAPES[n],5,x['J5_ccx'])['model_M']*1e6
        delta=pricing(SHAPES[n],6,cc)['model_M']-float(x['J5_score_at_46_93'])/1e6
        rec=dict(A=n,B=B,order_M=M,J5=int(x['J5_ccx']),J6=int(x['J6_ccx']),reordered=cc,score_delta_M=delta,order_sha=r['order_sha'],e1_mHa=r['e1_mHa'],e2_mHa=r['e2_mHa'])
        print(rec,rss(),flush=True)
        receipts.append(rec)
        csvsave('results/permuted_loader_options.csv',rows)
        csvsave('results/permuted_passes.csv',receipts)
    save('receipts/order_pass.json',dict(peak_rss=check(),n=len(rows)))
if __name__=='__main__':run()

