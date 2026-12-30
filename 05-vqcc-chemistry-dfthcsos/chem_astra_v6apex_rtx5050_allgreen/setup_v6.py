from pathlib import Path
def edit(file,old,new):
    p=Path(file+'.py')
    s=p.read_text()
    assert s.count(old)==1,old
    p.write_text(s.replace(old,new))
edit('working_set','    k=ct.WinDLL','    import sys,os\n    if os.path.basename(sys.argv[0]) not in ("train.py","experiment.py","accelerate.py"): mib=min(mib,330)\n    k=ct.WinDLL')
edit('train','SHAPES=dict(R14=(14,95,31),R11=(11,111,37),R13=(13,95,32),R22=(22,63,24),R11B=(11,127,37))','SHAPES=dict(A=(11,127,42),B=(10,127,47),C=(9,127,53),D=(11,127,37),E=(11,127,39),F=(12,111,44))')
edit('train','    eng=Engine(raw,tie,edges,c,native,log)','''    use_skew=name in ('B','C','D','F')
    if use_skew:
        from tables import hierarchy
        from geometry import skew_tree,stats
        from flat import Tangent
        edges=skew_tree(u,w,hierarchy(u,w,tie)[1],discount=.15)
        log("tangent_tree",stage=True,**stats(u,w,edges))
        eng=Tangent(raw,tie,edges,c,native,log)
    else:
        eng=Engine(raw,tie,edges,c,native,log)
    if name=='D': path[-1]=(16500,0.)''')
edit('train','        u,w,k=eng.solve(u,w,count,f"extend{j}",gamma=g,check=j==1)','''        if use_skew:
            k=0
            for batch in range(0,count,2500):
                n=min(2500,count-batch)
                u,w=eng.fit(u,w,blocks=1,steps=n,eta=[.00012,.00009,.00005,.00002,0.][j-1],base=g)
                k+=n
        else:
            u,w,k=eng.solve(u,w,count,f"extend{j}",gamma=g,check=j==1)''')
edit('flat','        self.depthcost=t.empty_like(self.u0)','        if not hasattr(self,"depthcost"): self.depthcost=t.empty_like(self.u0)')
edit('flat','check=block==0)','check=self.accepted==0)\n            assert n==steps')
edit('train','        raw=Raw()\n        raw.dual()','        raw=Raw()\n        del raw.raw\n        raw.dual()')
edit('readback','(r,b,c) in ((14,95,31),(11,111,37),(13,95,32),(22,63,24),(11,127,37))','N+r*b<=1473 and 9<=r<=12 and 37<=c<=62')
