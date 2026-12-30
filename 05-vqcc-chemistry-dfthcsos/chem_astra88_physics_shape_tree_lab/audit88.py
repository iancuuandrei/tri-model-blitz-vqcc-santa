# SPDX-License-Identifier: Apache-2.0
"""Independent end-of-run checks of the inputs, shape enumeration, binary
product codes, normalization bounds and numerical receipts."""
from lock88 import *
from dual88 import F,G,h0,unpack
from atlas88 import resources,names
import hashlib,zipfile,math,ast
def provenance():
    deps=read(SRC/'DEPENDENCIES.json')
    assert deps['external_trained_arrays']==[]
    files=dict(FCIDUMP=rr.check_fcidump(),shifts=rr.PACKAGED_FIXED_SHIFTS,checker=Path(dm.__file__),reference=Path(rr.__file__),cost_model=V/'scoreinfra/costs_prepare.py',verifier=V/'verify.py')
    assert {k:sha(p) for k,p in files.items()}==deps['official']
    with zipfile.ZipFile(OMEGA/'omega_cotrain85.zip') as zip:
        for name in ['bank_solver82.py','bank_solver82_v2.dll','omega_cotrain85.py','omega_perm85.dll']:
            assert sha(OMEGA/name)==hashlib.sha256(zip.read(name)).hexdigest()
    paths=[*files.values(),V/'scoreinfra/circuits.py',TREE,base(37),base(42),f10(),f10().with_suffix('.constraints.json'),SRC/'DEPENDENCIES.json',SRC/'codes.py',SRC/'orientation.py',SRC/'trellis.dll',OMEGA/'omega_cotrain85.zip',OMEGA/'OMEGA_COTRAIN_REPORT.md']
    for tag in 'ABCD':
        root=SRC/'runs'/tag/'continuous/gap_corrected';paths.append(root/'state.json')
        for k,d in read(root/'state.json').items():
            f=root/(k+'.npy');assert sha(f)==d;paths.append(f)
    for k,item in read('baseline.json').items():
        assert item['sha']==sha(SRC/k)
        g=read((SRC/k).with_suffix('.official.json'))['official']
        assert all(abs(float(item['metrics'][key])-v)<1e-10 for key,v in g.items())
    dump('input_manifest.json',{str(p):sha(p) for p in paths})
    return deps['official']
def shapes():
    source=Path('shape_pareto_atlas.csv'); tmp=Path('atlas_checked.csv')
    goals=[243730000,220000000,200000000,190000000]
    count=0;ok=0;possible=0;p1=0;p2=0;upper=0
    best={};named={};rng=np.random.default_rng(8859);spot=0
    with source.open() as f,tmp.open('w',newline='') as g:
        inp=csv.reader(f);head=next(inp)
        stop=head.index('anchor')+1
        out=csv.writer(g)
        out.writerow(head[:stop]+['mixed16','mixed32','full16','full32','tail16','tail32'])
        for b in range(33,192):
            for r in range(1,1724//b+1):
                for c in range(1,512//r+1):
                    line=next(inp);count+=1
                    assert list(map(int,line[:3]))==[r,b,c]
                    A,rb,rc,h,k,q,nl=map(int,line[3:10])
                    assert (A,rb,rc,h,k)==(76+r*b,r*b*b,r*c,(76+r*b+15)//16,(76+r*b+31)//32)
                    assert int(line[22])==min(b,c)*r
                    lo=max(float(line[23]),float(line[24]));hi=float(line[29])
                    assert lo-1e-6<=hi and int(line[25])==(lo<20)
                    possible+=int(line[25]);upper+=hi<=20
                    p1+=int(line[26]);p2+=int(line[28])
                    for j,t in enumerate(goals):
                        limit=int(line[14+j])
                        assert 46935*q*(nl+2*limit)<1000*t<=46935*q*(nl+2*limit+2)
                    if count%2048==1 or (r,b,c) in names:
                        qq,x,y,z,qmin=resources(r,b,c)
                        assert (qq,x+y+z,qmin)==(q,nl,int(line[13]));spot+=1
                    if hi<=20:
                        candidate=(int(line[14]),-A,r,b,c,hi)
                        if h not in best or candidate>best[h]:best[h]=candidate
                    if (r,b,c) in names or (r,b,c)==(11,127,35):named[f'{r}/{b}/{c}']=dict(zip(head[:stop],line[:stop]))
                    out.writerow(line[:stop]+[h-1,k-1,A//16,A//32,A%16,A%32])
        assert next(inp,None) is None
    assert (count,possible,upper,p1,p2)==(276821,63878,1525,68,52360)
    frontier=[];score=-1
    for h,(budget,negA,r,b,c,hi) in sorted(best.items()):
        if budget>score:
            frontier.append(dict(shape=[r,b,c],H16=h,ccx=budget,A=-negA,upper=hi))
            score=budget
    tmp.replace(source)
    result=dict(count=count,possible=possible,upper=upper,pareto=p1,rb2_pareto=p2,rechecked=spot,frontier=frontier,named=named)
    dump('shape_checks.json',result)
    print('validated atlas',count,frontier,flush=True)
    return {k:v for k,v in result.items() if k!='named'}
def dualcheck():
    H=h0();result={};Z=np.load('dual_certificates.npz')
    for p,d in read('dual_bounds.json').items():
        t,q,w,o=from_archive(SRC/p)
        y=tensor(decode(q[N:],t),w)
        res={}
        for tag,item in d.items():
            a=item['multiplier'];z=Z[Path(p).stem+'_'+tag]
            mat=unpack(z);ev=np.linalg.eigvalsh(mat)
            assert ev.min()>=-2 and ev.max()<=2/a
            v=y@z
            if tag=='gram':subtotal=-.5*np.vdot(v,v)
            else:
                s=w.sum(1).ravel();L=abs(w).sum(1).ravel()
                pos=np.maximum(-s,v-(s+L)/a)
                neg=np.minimum(-s,v-(s-L)/a)
                def point(x):
                    return .5*x*x-v*x+.5*((L+abs(s+x))**2-x*x)/a
                subtotal=np.minimum(point(pos),point(neg)).sum()
            gain=a*(-F-G+np.vdot(mat,H)+subtotal)
            assert abs(gain-item['dual_gain'])<1e-8
            res[tag]=dict(gain=gain,min_eig=ev.min(),max_eig=ev.max(),lower=item['lower'],room=item['room'])
        result[p]=res
    return result
def signcheck():
    out={}
    for name,c in [('stiffness',42),('lowquant',37)]:
        path='optimal_'+name+'_tree.npy';a=read('sign_'+name+'_'+str(c)+'.json')
        t=np.load(path)
        assert a['tree']==sha(path) and check(t)[0] and a['max_vec_err']<=1e-14
        assert [x['mask'] for x in a['records']]==list(range(32))
        dif={k:max(x['drift'][k] for x in a['records']) for k in a['records'][0]['drift']}
        assert max(dif.values())<=3e-10
        out[name]=dict(source_C=c,hash=a['tree'],mask_count=32,root_mask=a['root_mask'],max_vec_err=a['max_vec_err'],max_metric_drift=dif)
    return out
def rank2(M):
    return M.shape[1]-len(bank.null(M))
def locks():
    data=list(csv.DictReader(open('tree_lock_showdown.csv')));logs=[]
    assert len(data)==8+2*2*7+2*(3+1+3) and len({r['path'] for r in data})==len(data)
    cert={(r['chart'],int(r['C']),int(r['locks'])):float(r['e2_lower_mHa']) for r in csv.DictReader(open('prefix_bounds.csv'))}
    for r in data:
        file=Path(r['path']);assert sha(file)==r['sha']
        n=int(r['locks']);k=int(r['C'])
        a=np.load(file);q,t,P,order=(a[key] for key in ['q','t','P','order'])
        assert np.array_equal(np.sort(order),np.arange(len(q)))
        groups=np.maximum(-1,(np.arange(len(q))-76)//127)
        assert np.array_equal(groups,groups[order])
        assert np.array_equal((q>>6)^((q>>5)&1),gauge(len(q))[:,np.arange(75)%5])
        if n==0:continue
        h=5*(14-n)
        if r['chart']!='terminal':
            assert float(r['e2_mHa'])+1e-7>=cert[(r['chart'],k,n)]
        delta=(q[:,h+5:]^q[:,h:-5])
        assert hashlib.sha256(delta.tobytes()).hexdigest()==r['delta_sha']
        om.validate_chain(q[:,h:].reshape(len(q),n+1,5),P,int(r['L']))
        for j in range(n):
            x=delta[:1472,5*j:5*j+5].reshape(92,16,5)
            z=x^x[:1]^x[:,:1]^x[0,0]
            m=((z[:,:,:,None]>>np.arange(6))&1).reshape(92,16,30)
            hi=rank2(m.reshape(-1,30));lo=rank2(m.transpose(0,2,1).reshape(-1,16))
            assert hi<=int(r['m']) and lo<=int(r['L'])
            logs.append(dict(file=file.name,transition=15-n+j,output_rank=hi,low_rank=lo,target_m=r['m'],target_L=r['L']))
    rows('lock_rank_checks.csv',logs)
    return dict(records=len(data),locked=sum(int(r['locks'])>0 for r in data),passes=sum(r['passes']=='True' and int(r['locks'])>0 for r in data),rank_checks=len(logs),exact_widths=sum(int(x['target_m'])==x['output_rank'] and int(x['target_L'])==x['low_rank'] for x in logs))
def main():
    for path in Path('.').glob('*.py'):ast.parse(path.read_text(encoding='utf8'))
    witness=rr.load_factorization('sixbit_witness.npz')
    assert witness['W'].shape==(1,2926,336)
    key='FeMoCo76o113e'
    q=read('witness.json')
    assert q['archive_sha256']==sha('sixbit_witness.npz') and q['metrics']['chemistry_pass']
    rows_all=list(csv.DictReader(open('gradient_checks.csv')))
    gr=dict(max_scalar=max(abs(float(d['scalar'])-float(d['scalar_fd'])) for d in rows_all),max_tensor=max(abs(float(d['analytic'])-float(d['numeric'])) for d in rows_all),count=len(rows_all))
    assert gr['max_scalar']<1e-8 and gr['max_tensor']<1e-8 and len(rows_all)==30
    summary=dict(official=provenance(),gradients=gr,masks=signcheck(),dual=dualcheck(),shape=shapes(),locks=locks(),peak=peak())
    dump('independent_checks.json',summary)
    print('audit passed',summary['locks'],peak(),flush=True)
if __name__=='__main__':main()
