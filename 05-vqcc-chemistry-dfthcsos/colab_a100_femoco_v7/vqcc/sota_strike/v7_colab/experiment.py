# Modified 2026 by V7-APEX contributors.
# SPDX-License-Identifier: Apache-2.0
"""Serial GPU stages. Read only the authenticated local cold-fit lineage."""
import os,sys,json
from working_set import limit_rss
limit_rss(2020)
import apex
from apex import (np,t,Log,Native,Raw,HERE,STEP,clock,digest,layout,mem,savejson,
                  MIB,angles,Engine,dm,splitmass)
from cold import flush,score
from train import slot,SHAPES
from shapes_colab import seed_of
from tables import hierarchy,Checks
from geometry import skew_tree,stats
from flat import Tangent
from relock import Guided,measure,relock,pair_polish
from focus import focus
import states

def cold_state(log,raw,name):
    prev=log.path.parent/'continuous'
    report=json.loads((prev/'report.json').read_text())
    path=prev/report['state']
    events=list(map(json.loads,(prev/'events.jsonl').read_text().splitlines()))
    assert next(e for e in events if e['tag']=='inputs')['hashes']==raw.hashes
    assert next(e for e in events if e['tag']=='initial')['seed']==seed_of(name)
    assert digest(path/'state.json')==report['sha256']
    z=states.read(path)
    u,w,tie=z['u'],z['w'],z['tie']
    assert w.shape==SHAPES[name] and np.array_equal(tie,layout(len(w))[0])
    ec=score(raw,u,w,tie)
    assert abs(ec-report['e_c_mHa'])<1e-7
    if name=='R22' and ec>13.0: raise ValueError('R22 is screen only above 13 mHa')
    log('cold_state',parent_sha256=report['sha256'],steps=report['accepted'],e_c_mHa=ec)
    return u,w,tie,ec

def trial(raw,native,log,name,configs):
    u,w,tie,ec=cold_state(log,raw,name)
    assert set(configs)<=set(['cluster','skew','flat','both','strong','huffman','mild','native','refined','protected'])
    huff,cluster=hierarchy(u,w,tie)
    skew=skew_tree(u,w,cluster)
    for n,e in [('balanced',cluster),('skew',skew),('Huffman',huff)]:
        log('geometry',name=n,**stats(u,w,e))
    prev=log.path.parent/'continuous'
    onset=states.read(prev/json.loads((prev/'report.json').read_text())['state'])['edges']
    from orientation import protected_tree,sign_certificate
    extra={'native':onset,'protected':protected_tree()}
    if 'refined' in configs:
        from trees import improved
        refined,meta=improved(u,w,[onset,skew,cluster])
        extra['refined']=refined
        log('refined_tree',**stats(u,w,refined),**meta)
    rows=[]
    with Checks(log) as checks:
        for label in configs:
            edges={'skew':skew,'both':skew,'huffman':huff,**extra}.get(label,cluster)
            if label in ('flat','both','strong','mild','native','refined','protected'):
                eng=Tangent(raw,tie,edges,w.shape[-1],native,log)
                eta={'strong':6.e-5,'mild':1.2e-5,'refined':4.5e-5}.get(label,3.e-5)
                U,W=eng.fit(u,w,blocks=8,steps=250,eta=eta)
            else:
                eng=Engine(raw,tie,edges,w.shape[-1],native,log)
                U,W,n=eng.solve(u,w,2000,'tree_polish',gamma=4.e-7)
                assert n==2000
            del eng
            flush()
            err=score(raw,U,W,tie)
            state=states.save(log.path/label,u=U,w=W,tie=tie,edges=edges)
            log('prelock',stage=True,method=label,e_c_mHa=err,sha256=state,**stats(U,W,edges))
            eng=Guided(raw,tie,edges,w.shape[-1],native,log)
            eng.checks=checks
            eng.replay_radius2=.0009
            th=angles(U,edges)
            assert abs(measure(raw,tie,th,W,edges)-err)<1e-7
            q,ww,info=relock(eng,(th,W),1,short=label)
            e=info['e2_mHa']
            safe=sign_certificate(edges).reshape(15,5).all(1)
            row=dict(method=label,safe_pairs=int((safe[:-1]&safe[1:]).sum()),sha256=state,e_c_mHa=err,e2_mHa=e,
                     extra_mHa=np.sqrt(max(0.,e**2-err**2)),cold_extra_mHa=np.sqrt(max(0.,e**2-ec**2)))
            log('paired_probe',stage=True,**row)
            rows.append(row)
            del eng
            flush()
    return dict(status='probed',trials=rows,best=min(rows,key=lambda x:x['e2_mHa'])['method'],e_c_mHa=ec)

def lock(raw,native,log,name,probe='probe',method='best',passes='2'):
    _,_,_,ec=cold_state(log,raw,name)
    prev=log.path.parent/probe
    report=json.loads((prev/'report.json').read_text())
    assert report['status']=='probed'
    if method=='best': method=report['best']
    row=next(x for x in report['trials'] if x['method']==method)
    path=prev/method
    assert digest(path/'state.json')==row['sha256']
    z=states.read(path)
    u,w,tie,edges=z['u'],z['w'],z['tie'],z['edges']
    assert w.shape==SHAPES[name] and np.array_equal(tie,layout(len(w))[0])
    assert abs(score(raw,u,w,tie)-row['e_c_mHa'])<1e-7
    np.save(log.path/'tree_edges.npy',edges)
    log('entry',stage=True,method=method,parent_sha256=row['sha256'],e_c_mHa=row['e_c_mHa'])
    with Checks(log) as checks:
        eng=Guided(raw,tie,edges,w.shape[-1],native,log)
        eng.checks=checks
        eng.replay_radius2=.0009
        th=angles(u,edges)
        scores={}
        ranking=lambda item: item[2]['e2_mHa']
        best=None
        assert int(passes) in (1,2,3)
        for turn in range(1,1+int(passes)):
            if turn>1: th,w=best[0].astype(float)*STEP,best[1]
            current=relock(eng,(th,w),turn)
            tag='SHL320' if turn==1 else f'relock{turn}'
            scores[tag]=ranking(current)
            best=min((current,best),key=ranking) if best is not None else current
            log('retain',stage=True,turn=turn,e2_mHa=ranking(current),best_e2_mHa=ranking(best))
        pairs=pair_polish(eng,best)
        scores['pairs']=ranking(pairs)
        key=min(scores,key=scores.get)
        cfile=log.path/'candidates'/key/'candidate.npz'
        assert digest(cfile)==json.loads((cfile.parent/'dfthc_math.json').read_text())['archive_sha256']
        result=dict(status='locked',best=key,tree=method,passes=scores,parent_sha256=row['sha256'],
            candidate_sha256=digest(cfile),accepted=eng.accepted,evals=eng.calls,
            max_anchor_drift_mHa=eng.drift,fp64_trials=eng.direct_trials,
            e2_mHa=scores[key],provisional_one_body=True,
            extra_quant_mHa=np.sqrt(max(0.,scores[key]**2-ec**2)))
        del eng
    return result

def main(name,stage,*args):
    assert name in SHAPES and stage.isalnum() and all(v.isalnum() for v in args)
    handle=slot(name)
    shape=SHAPES[name]
    apex.B=shape[1]
    assert 76+shape[0]*shape[1]<=1473
    before=mem()
    shared_gpu = (os.name != 'nt') or (os.environ.get('V7_COLAB_SHARED_GPU', '0') == '1')
    if not shared_gpu and before!=0: raise RuntimeError(f"Device busy {before}")
    log=Log(HERE/'runs'/name/stage)
    t.backends.cuda.matmul.allow_tf32=False
    t.backends.cudnn.allow_tf32=False
    t.set_num_threads(2)
    t.cuda.init()
    if os.name == 'nt' and not shared_gpu:
        assert '5050' in t.cuda.get_device_name(0)
        t.cuda.set_per_process_memory_fraction(2688*MIB/t.cuda.get_device_properties(0).total_memory)
    t.empty(1,device='cuda')
    try:
        log('start',stage=True,argv=sys.argv[1:],pid=os.getpid(),shape=shape,preflight_MiB=before,
            sources={f.name:digest(f) for f in HERE.glob('*.py')})
        native=Native()
        raw=Raw()
        del raw.raw
        raw.dual()
        log('inputs',stage=True,hashes=raw.hashes,gap=raw.gap,tilt=raw.tilt)
        if stage.startswith('probe'): result=trial(raw,native,log,name,args or ('cluster','skew','flat','both'))
        elif stage.startswith('lock'): result=lock(raw,native,log,name,*args)
        elif stage.startswith('focus'): result=focus(name,raw,native,log,*args)
        elif stage.startswith('batch'):
            from recover83 import group
            result=group(raw,native,log,name,*args)
        elif stage.startswith('recover'):
            from recover83 import recover
            result=recover(raw,native,log,name,*args)
        elif stage.startswith('joint'):
            from joint import joint
            result=joint(raw,native,log,name,*args)
        elif stage.startswith('follow'):
            from follow import train_follow
            result=train_follow(raw,native,log,name,*args)
        else: raise ValueError(stage)
        log('done',stage=True,**result)
        result.update(wall_s=clock()-log.t0,sampled_peak_MiB=log.peak,
            allocator_peak_MiB=t.cuda.max_memory_reserved()/MIB,shape=shape)
        savejson(log.path/'report.json',result)
    finally:
        flush()
        log('cache_clear',stage=True,reserved_MiB=t.cuda.memory_reserved()/MIB)
if __name__=='__main__': main(*sys.argv[1:])



