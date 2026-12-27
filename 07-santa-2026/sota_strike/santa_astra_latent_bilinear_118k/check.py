"""Independent checks for the retained experiment and both verifier sidecars."""
import hashlib, re, struct
from campaign import *
from certify import load_plan,hash_file
def check():
    log={}
    results=json.loads(Path('audit.json').read_text())
    rows={r['id']:r for r in csv.DictReader(open('provenance.csv'))}
    plans=load_plan()
    s=read('submission_latent_bilinear_cleanroom.csv')
    f=read('from_scratch_latent.csv')
    assert set(s)==set(f)==set(rows)==set(plans)==set(P)
    for name,prog in [('submission_latent_bilinear_cleanroom',s),('from_scratch_latent',f)]:
        out=Path(name+'.verify.log').read_text()
        assert 'VERIFIED puzzles=1000 score='+str(total(prog))+' ' in out
        assert 'submission_sha256='+hash_file(name+'.csv') in out
        assert 'input_sha256='+hash_file(inputs) in out
    assert total(s)<138692
    assert min(len(p)for p in s.values())>0
    assert all(v['any_id']==0 for v in results['final_overlap'].values())
    assert all(v['any_id']==0 for v in results['fresh_overlap'].values())
    records_={wave.name:wave,steiner.name:steiner}
    for path in set(r['source'] for r in rows.values()):
        data=read(records_.get(path,path))
        for k,r in rows.items():
            if r['source']==path:assert data[k]==s[k]
    routes=Counter()
    for k,(starts,t,L,n) in P.items():
        replay(P[k],s[k]);replay(P[k],f[k])
        a=rows[k]
        assert digest(s[k])==a['selected_sha256'] and digest(f[k])==a['scratch_sha256']
        assert len(s[k])==int(a['selected'])<=int(a['initial_min'])
        if int(a['selected_fresh']):
            assert f[k]==s[k] and int(a['scratch_under_half'])
        for j,r in enumerate(plans[k]):
            kind=r[0];routes[kind]+=1
            if kind=='R':continue
            u,v,w,par,shift,delta,q=map(int,r[1:])
            if kind=='D':
                assert u%v==0 and u//v==t[j] and 0<u<=L
                continue
            if kind=='C':
                assert 0<=par<j
                b=t[par]
            else:
                assert kind in ('M','H') and 0<u*v<=L
                b=u*v*(w or 1)
            assert 0<b<=L and q>0 and 0<(b+shift)*q<=L and (b+shift)*q+delta==t[j]
    log['routes']=dict(routes)
    log['initial_hits']=sum(len(set(s)&set(t)) for s,t,L,n in P.values())
    log['missing_targets']=sum(len(set(t)-set(s)) for s,t,L,n in P.values())
    assert log['missing_targets']==26898 and log['initial_hits']==4
    for stage in ['fr1','fr2','base1','base2']:
        found=set()
        for lane in range(2):
            content=Path(stage+'_'+str(lane)+'.log').read_text()
            found.update(re.findall(r'scored_[0-9]{4}',content))
            assert not any(w in content.lower() for w in ['skipped','too big','closure fail','closure-fail','invalid input'])
        assert found==set(P), (stage,len(found))
        log[stage+'_ids']=len(found)
    done={}
    for path in ['fresha.status','freshb.status']:
        for line in Path(path).read_text().splitlines():
            k,rc,*_=line.split()
            assert k not in done;done[k]=int(rc)
    assert set(done)==set(P)
    log['gcg_exit_status']=dict(Counter(done.values()))
    bounded={r['id'] for r in csv.DictReader(open('frcool.stats'))}
    assert bounded==set(P)
    log['gcg_bounded_ids']=len(bounded)
    log['timed_out_then_bounded']=sum(rc==124 and k in bounded for k,rc in done.items())
    # Check each block length and sample edge witnesses at deterministic positions.
    edgefile=Path('all.edges')
    if edgefile.exists():
        edge=struct.Struct('<IIIhH')
        count=sampled=0
        with open(edgefile,'rb') as binary:
            for a in csv.DictReader(open('all.stats.csv')):
                k=a['id'];starts,ts,L,_=P[k]
                n,=struct.unpack('<Q',binary.read(8));count+=n
                assert n==int(a['pair_edges'])+int(a['triple_edges'])
                offset=binary.tell()
                if n:
                    for idx in set((0,n//3,n//2,n-1)):
                        binary.seek(offset+idx*edge.size)
                        u,v,w,d,j=edge.unpack(binary.read(edge.size));sampled+=1
                        assert 2048<=u<=v<2**26 and (w==0 or v<=w<2**26)
                        assert ts[j]-d==u*v*(w or 1)<=L and abs(d)<=4096
                binary.seek(offset+n*edge.size)
            assert not binary.read(1)
        log.update(edges=count,edge_samples=sampled)
        all_edges=json.loads(Path('edge_verification.json').read_text())
        assert all_edges['witnesses']==count and all_edges['errors']==0 and all_edges['puzzles']==len(P)
        log['edge_verification']=all_edges
    strict=any_q=exact=0
    for s,t,L,n in P.values():
        for j,x in enumerate(t):
            best=10**30
            for y in t[:j]:
                if y<1000:continue
                q=(x+y//2)//y
                if not 2<=q<=65536:continue
                b=(x+q//2)//q
                if abs(b-y)<=4096 and b*q<=L:best=min(best,abs(x-q*b))
            any_q+=best<=4096;strict+=best<=32;exact+=best==0
    log.update(perturbed_q_ge_2=any_q,perturbed_q_ge_2_r32=strict,perturbed_q_ge_2_exact=exact)
    print(log)
    Path('checks.json').write_text(json.dumps(log,indent=2))
if __name__=='__main__':check()

