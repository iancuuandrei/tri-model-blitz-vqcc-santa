from synth_v3 import *
def split_quadratic(X,y,depth=0):
    """Try every linear selector. Use two quadratic functions on its two affine hyperplanes."""
    n=X.shape[1];pr=quadratic(X,y,20)
    if pr is not None:return pr
    best=None
    for b in sorted(range(1,1<<n),key=int.bit_count):
        line=list(support(b))
        tog=X[:,line].sum(axis=1)&1
        arms=[quadratic(X[tog==v],y[tog==v],8) for v in range(2)]
        if any(a is None for a in arms):continue
        gs=[];out=[]
        for i,p in enumerate(arms):
            offset=len(gs)
            gs+=p['gates']
            if p['outputs'][0]:
                gs.append({'left':[j+offset if j>=n else j for j in p['outputs'][0]],'right':line+([] if i else [-1])})
                out.append(n+len(gs)-1)
        p=dict(gates=gs,outputs=[out])
        assert verify_xag(p,X,y)==0
        score=len(gs),len(str(gs))
        if best is None or score<best[0]:best=score,p
    return None if best is None else best[1]
def all_small(F,tab,outpath):
    outpath.mkdir(parents=True,exist_ok=True)
    classifiers(F,tab,outpath)
    for nm,ins,X,y in make_specs(F,tab):
        if nm=='y6_all':continue
        p=split_quadratic(X,y)
        options=[(gatecost(p,len(ins)),p)] if p else []
        for src in (ROOT/'netsF4'/f'{nm}.json',ROOT/'m7_progs'/f'{nm}.prog.json'):
            if src.exists():
                pr=json.loads(src.read_text())
                if not verify_xag(pr,X,y):
                    options.append((gatecost(pr,len(ins)),pr))
        if not options:options.append((999,syn(X,y,nm)))
        best,pr=min(options,key=lambda x:x[0])
        pr['inputs']=ins
        print(nm,len(X),'cost',best,'ands',len(pr['gates']),flush=True)
        (outpath/(nm+'.json')).write_text(json.dumps(pr))
def packed_tab(cfg):
    from round_pack import features
    g=cfg['g'];hi=cfg['hi']
    T,M,B,free=features(g,hi)
    for key,v in cfg['coef'].items():B+=v*free[key]
    B+=np.array(cfg['vals'])[(T+4096)>>(13-hi)]
    for tag,diff in cfg.get('exc',[]):B[((T+4096)>>(13-len(tag)))==int(tag,2)]+=diff
    tab=2*(B>>g)+((T&1)^cfg['spec']['parity'])
    return np.repeat(tab.astype('i4'),64)
if __name__=='__main__':
    args=sys.argv
    cfg=json.loads(Path(args[1]).read_text())
    if 'coef' in cfg:tab=packed_tab(cfg)
    else:
        from bias_v3 import fasttab
        tab=np.repeat(fasttab(5,6,cfg['h'],cfg['parity'],cfg['off'],'mid'),64)
    all_small(5,tab,ROOT/args[2])
