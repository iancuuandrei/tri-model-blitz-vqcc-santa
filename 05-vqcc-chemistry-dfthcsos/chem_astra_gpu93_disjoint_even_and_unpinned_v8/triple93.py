# SPDX-License-Identifier: Apache-2.0
"""A hybrid extension reorders only still-free, commuting prefix coordinates."""
from hybrid93 import *
from scipy.optimize import milp,LinearConstraint,Bounds
import itertools
def reorder(e,H):
    nodes=list(range(55))
    def available():
        return [i for i in nodes if not np.isin(e[i],e[[j for j in nodes if j>i]]).any()]
    def cost(a,b):
        # Shared RMS movement for an approximate continuous difference constraint.
        return np.sum((a*b/(a+b+1.e-30))**.72)
    candidates=available()
    c=np.array([[cost(H[:,i],H[:,55+j]+H[:,60+j]) for i in candidates] for j in range(5)])
    b10=[candidates[i] for i in linear_sum_assignment(c)[1]]
    for i in b10:nodes.remove(i)
    tail=b10+list(range(55,75))
    for k in (9,7):
        a=available()
        if len(a)>=10:
            pairs=list(itertools.combinations(a,2))
            loss=np.array([cost(H[:,i],H[:,j]) for i,j in pairs])
            mat=np.array([[float(i in pair) for pair in pairs] for i in a])
            rec=milp(loss/loss.mean(),integrality=np.ones(len(loss)),bounds=Bounds(0,1),
                constraints=[LinearConstraint(mat,0,1),LinearConstraint(np.ones((1,len(loss))),5,5)],
                options={'threads':1})
            assert rec.success
            chosen=[pairs[i] for i in np.flatnonzero(rec.x>.5)]
            for i,j in chosen:nodes.remove(i);nodes.remove(j)
            tail=list(itertools.chain(*zip(*chosen)))+tail
        else:
            right=[];left=[]
            for j in range(5):
                i=min(available(),key=lambda i:H[:,i].sum())
                nodes.remove(i);right.append(i)
            for i in right:
                j=min(available(),key=lambda j:cost(H[:,i],H[:,j]))
                nodes.remove(j);left.append(j)
            tail=left[::-1]+right[::-1]+tail
    v=np.array(nodes+tail)
    inv=v.argsort()
    for i,j in itertools.combinations(range(75),2):
        if set(e[i])&set(e[j]):assert inv[i]<inv[j]
    return v
def go(c):
    name=f'A_omega_{c}_2_2c'
    path,x,q,w,o=read(f'runs/{name}/main-'+('2' if c==37 else '1')+'/table.npz')
    receipt=json.loads(path.with_suffix('.raw.json').read_text())
    assert receipt['passes'] and receipt['sha256']==digest(path)
    meta=json.loads((HERE/'prep'/name/'meta.json').read_text())
    root=HERE/'hybrids'/('multi'+str(c))
    root.mkdir()
    g,H=gradient(x,q,w,o,.043)
    old=decode(q,x.e)
    order=reorder(x.e,H)
    x.e=x.e[order]
    q2=om.replant(q[:,order],x.e,gauge(len(q)))
    assert np.array_equal(q[:,55:],q2[:,55:])
    assert np.max(1-abs((decode(q2,x.e)*old).sum(1)))<1.e-12
    H=H[:,order]
    groups=components(meta['locks'])
    store(x,q2,w,o,root/'reorder.npz')
    options={}
    for k in [9,7,11]:
        for label,z in project(q2,H,k,groups,[22,20],[87,89,93,193,194,195]):
            print(c,label,flush=True)
            options[k,label['m']]=label,z
    receipts=[str(root/'reorder.npz')]
    savejson(root/'search.json',dict(order=order,source=receipt['path'],source_sha256=digest(path),options=[t[0] for t in options.values()],process=cpu_info()))
    for suffix,picks in [('trio',[(9,22),(7,22),(11,20)]),('pair',[(9,22),(7,22)]),('single',[(9,22)]),('triolight',[(9,20),(7,20),(11,20)])]:
        dest=root/suffix;dest.mkdir()
        t=q2.copy();labels=[]
        for k,r in picks:
            label,z=options[k,r]
            move=z^q2
            assert not np.any((t!=q2)&(move!=0))
            t^=move;labels.append(label)
        for k in meta['locks']:assert np.array_equal(np.bitwise_xor(*col.ends(q,k)),np.bitwise_xor(*col.ends(t,k)))
        f=dest/'table.npz';store(x,t,w,o,f)
        savejson(dest/'hybrid.json',dict(source=receipt['path'],base=meta,labels=labels,source_sha256=digest(path),table_sha256=digest(f),order=order))
        receipts.append(str(f))
    subprocess.run([sys.executable,'-u','-B',str(HERE/'receipt92.py'),*receipts],check=True)
    rep=json.loads((root/'reorder.cpu.json').read_text())
    assert max(abs(rep['official'][k]-v) for k,v in receipt['official'].items())<1.e-8
if __name__=='__main__':go(int(sys.argv[1]))
