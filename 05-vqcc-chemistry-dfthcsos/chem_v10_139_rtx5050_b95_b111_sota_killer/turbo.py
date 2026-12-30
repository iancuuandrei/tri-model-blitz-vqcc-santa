# Modified for #113 portable execution. SPDX-License-Identifier: Apache-2.0
# SPDX-License-Identifier: Apache-2.0
"""FeMoCo V9-TITAN Linux runner. Quantized output is a research candidate."""
import os
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'
import argparse,sys,json,hashlib
from pathlib import Path
import numpy as np
from common import ROOT,sha,save,log,fixed
from lambda_floor_polish import context,hprime,read,polish,metrics,factors,decode
from joint_tree_1body import banks,layout,choose,solve_one
from shared_residue import check,plan,validate
from fine4 import lock,write_state
from lm_engine import Problem,LM,start,finish
from seeds import initialize

def parse(argv=None):
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--shapes',nargs='+',default=['15_95_29','24_63_24'])
    cli.add_argument('--seeds',type=int,nargs='+',default=[110,111])
    cli.add_argument('--input',type=Path,help='one local continuous or angle-table NPZ')
    cli.add_argument('--edges',type=Path,help='optional 75x2 NPY or NPZ containing edges/tree_edges')
    cli.add_argument('--mode',choices=['lock','continuous','both'],default='lock')
    cli.add_argument('--cold',action='store_true',help='pivoted-Cholesky start, requires continuous LM')
    cli.add_argument('--bits',type=int,choices=[6,7,8],default=7)
    cli.add_argument('--relations',type=int,default=20)
    cli.add_argument('--mixed',action='store_true')
    cli.add_argument('--levels',type=int,nargs='+',help='explicit suffix transition depths')
    cli.add_argument('--stages',type=int,default=240)
    cli.add_argument('--iters',type=int,default=4000)
    cli.add_argument('--cg',type=int,default=16)
    cli.add_argument('--lm-steps',type=int,default=1)
    cli.add_argument('--graphs',action='store_true')
    cli.add_argument('--deep',type=int,default=200)
    cli.add_argument('--deep-cg',type=int,default=96)
    cli.add_argument('--beta',type=float,default=5.e-7)
    cli.add_argument('--rounds',type=int,default=195)
    cli.add_argument('--out',type=Path,default=ROOT/'runs')
    cli.add_argument('--self-test',action='store_true',help='check CUDA LM derivatives on first shape')
    a=cli.parse_args(argv)
    if a.cold and (a.mode=='lock' or a.input):cli.error('--cold needs continuous LM and no input')
    if min(a.seeds)<0 or min(a.stages,a.deep,a.deep_cg,a.cg)<1 or min(a.iters,a.rounds,a.lm_steps)<0:
        cli.error('invalid counts')
    if a.bits==6 and not a.input:cli.error('experimental six-bit hook requires --input')
    a.out=a.out.resolve()
    return a
def tree(path):
    if path.suffix=='.npy':return validate(np.load(path))
    with np.load(path) as z:return validate(z['edges'] if 'edges' in z else z['tree_edges'])
def load_seed(path,chem=None):
    with np.load(path,allow_pickle=False) as z:
        legacy='u' in z and 'w' in z and 'angle_words' not in z
        if legacy:
            data=dict(z)
            w=z['w'].astype(float)
            u=z['u'].reshape(*w.shape[:2],76).astype(float)
            u=u/np.linalg.norm(u,axis=2,keepdims=True)
            if 'o' in z:o=z['o'].astype(float)
            elif chem is not None:
                chem.prev=None
                w,o,_=chem.correct(u,w)
            else:raise ValueError('need native o or chemistry for uncorrected seed')
    if not legacy:data,u,w,o,_=read(path)
    if u.shape!=(*w.shape[:2],76) or o.shape!=(len(w),w.shape[2]) or not all(np.isfinite(x).all() for x in (u,w,o)):
        raise ValueError('bad U, W or offsets')
    f,_,_=fixed()
    for k in f:
        if k in data and not np.array_equal(f[k].ravel(),data[k].ravel()):raise ValueError('fixed shift mismatch '+k)
    return u,w,o
def execute(p,a,name,seed,test):
    if a.cold:
        shape=tuple(map(int,name.split('_')))
        u,w=initialize(p,*shape,seed=seed)
        source='cold'
    else:
        path=a.input or ROOT/'checkpoints'/(name+'.npz')
        u,w,o=load_seed(path,p.chem)
        shape=w.shape
        source=sha(path)
    levels=layout(a.relations,a.mixed) if not a.levels else plan(sum(a.levels)*5,levels=a.levels)
    args={k:str(v) for k,v in vars(a).items() if k not in ('out','seeds','shapes','self_test')}
    args.update(tf32=os.getenv('TITAN_TF32','0'),source=source,edges_digest=sha(a.edges) if a.edges else '',shape=shape,seed=seed,
                code={f.name:sha(f) for f in [*ROOT.glob('*.py'),*ROOT.glob('*.cpp')]})
    tag=hashlib.sha256(json.dumps(args,sort_keys=True).encode()).hexdigest()
    prefix=a.out/('_'.join(map(str,shape))+f'_s{seed}_{tag[:12]}')
    prefix.mkdir(exist_ok=True,parents=True)
    save(prefix/'config.json',args)
    if (prefix/'metrics.json').exists() and (prefix/('continuous.npz' if a.mode=='continuous' else 'candidate.npz')).exists():
        log('already_done',path=str(prefix));return prefix
    if test:LM(p,u,w,cg=a.deep_cg).test()
    f=p.chem.fixed
    p.chem.prev=None
    if a.mode!='lock':
        progress=prefix/'continuous_state.npz'
        done=0;mu=1e-4
        if progress.exists():
            with np.load(progress) as z:
                assert str(z['tag'])==tag
                done=int(z['done']);mu=float(z['mu']);u=z['u'];w=z['w']
        elif not a.cold:
            # small, seed-dependent, normalized tangent perturbation
            rng=np.random.default_rng(seed)
            u=u+1e-5*rng.standard_normal(u.shape)
            u=u/np.linalg.norm(u,axis=2,keepdims=True)
        lm=LM(p,u,w,mu=mu,beta=a.beta,cg=a.deep_cg)
        for j in range(done,a.deep):
            lm.step()
            if (j+1)%10==0 or j+1==a.deep:
                u,w=lm.state()
                write_state(progress,tag=tag,done=j+1,mu=lm.mu,u=u,w=w)
                log('continuous',name=name,seed=seed,step=j+1,fit=lm.err)
        u,w=lm.state()
        del lm
        p.chem.prev=None
        w,o,details=p.chem.correct(u,w)
        w,o,_=polish(u,w,o,n=80)
        write_state(prefix/'continuous.npz',U=u,W=w,H2_I=o,**f)
        if a.mode=='continuous':
            base,g0=context()
            from lm_engine import gpu
            info=metrics(hprime(factors(u,w),o,base),w,o,g0)
            info['e2_mHa']=p.error(gpu(u),gpu(w))
            save(prefix/'metrics.json',info);log('continuous_end',**info)
            return prefix
    base,g0=context()
    H=hprime(factors(u,w),o,base)
    car=banks(76+np.prod(w.shape[:2]))
    if (prefix/'tree.npy').exists():e=tree(prefix/'tree.npy')
    elif a.edges:e=tree(a.edges)
    else:_,_,e=choose(H,u,w,levels,car,seed=seed,bits=a.bits)
    cached=prefix/'tree.npy'
    if cached.exists():
        e=tree(cached)
    else:
        tmp=prefix/'tree.partial.npy'
        np.save(tmp,e);tmp.replace(cached)
    # #105's rank-one tilt is used for training only. Final e2 uses unmodified M.
    words,v,g,hist=lock(p.target,u,w,e,car[76:],levels,a.bits,seed,a.stages,a.iters,a.cg,a.lm_steps,
                        a.graphs,prefix/'state.npz',tag,lambda **row:log('lock',name=name,seed=seed,**row))
    v=decode(words,e,a.bits).reshape(v.shape)
    p.chem.prev=None
    g,offset,_=p.chem.correct(v,g)
    g,offset,_=polish(v,g,offset,n=120)
    Y=factors(v,g)
    H=hprime(Y,offset,base)
    one,offset,info=solve_one(H,e,car[:76],levels,g,offset,Y,g0,bits=a.bits,
                               seed=seed,rounds=a.rounds,limit=46.99998)
    code=np.vstack((one,words)).astype('uint8')
    info['audit']=check(code,levels,car,a.bits)
    from lm_engine import gpu
    info['e2_mHa']=p.error(gpu(v),gpu(g))
    info['screen']=bool(info['e1_mHa']<=19.5 and info['e2_mHa']<=20 and info['lambda_eff']<47
                        and info['E_gap']>3.914898 and info['Lambda']>49)
    dest=prefix/'candidate.npz'
    write_state(dest,U=v,W=g,H2_I=offset+g.sum(1),tree_edges=e,angle_words=code,brot=a.bits,**f)
    info.update(path=str(dest),sha256=sha(dest),profile=levels.tolist(),bits=a.bits)
    save(prefix/'metrics.json',info);log('candidate',**info)
    return prefix
def main():
    a=parse()
    os.environ['TITAN_OUTPUT']=str(a.out)
    start()
    try:
        p=Problem()
        first=a.self_test
        for seed in a.seeds:
            for name in ([a.input.stem] if a.input else a.shapes):
                execute(p,a,name,seed,first)
                first=False
    finally:finish()
if __name__=='__main__':main()
