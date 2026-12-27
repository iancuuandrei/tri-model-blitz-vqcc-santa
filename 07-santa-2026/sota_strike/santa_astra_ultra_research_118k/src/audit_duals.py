from strong import *
def verify_all():
    P=load();A=programs();B=programs(SCRATCH);pr=rows(PRIORITY)
    out=[]
    for i in IDS:
        W=variants(i,Graph(P[i],A[i]),Graph(P[i],B[i]))['AB2']
        dl=[]
        for tag in [1,2]:
            path=ROOT/f'evidence/{i}_AB2{tag}_integer.json'
            q=json.loads(path.read_text())
            assert set(q['universe'])==W and q['id']==i
            b=check_cert(path,P[i])
            dl.append(dict(conditional=tag,numerator=q['dual_numerator'],scale=q['scale'],LB=b,
                    sha256=digest(path),cuts=len(q['cuts']),multipliers=len(q['weights'])))
        best=max(q['LB'] for q in dl)
        assert best<=len(A[i])
        lb=int(pr[i]['LB48']) if i in pr else None
        row=dict(id=i,family=P[i].family,W=len(W),LB=best,frontier=len(A[i]),goal=lb*29//20 if lb else None,certs=dl)
        out.append(row);save('evidence/dual_audit.json',out)
        print(i,best,len(A[i]),row['goal'],flush=True)
    print(sum(z['LB']for z in out),sum(z['LB']for z in out if z['goal']))
if __name__=='__main__':verify_all()
